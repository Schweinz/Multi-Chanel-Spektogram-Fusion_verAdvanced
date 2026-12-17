"""
Training ulang Paper 2 (B4). Dijalankan oleh app.py sebagai proses terpisah.

Semua output ditulis ke --run-dir (folder baru). File model pretrained TIDAK pernah disentuh:
script ini tidak punya jalur tulis ke md.PRETRAINED_WEIGHTS, dan ada pengecekan eksplisit di bawah.

Protokol mengikuti paper: split 70/15/15 stratifikasi seed 42, tahap 1 backbone beku (30 epoch, lr 5e-4),
tahap 2 100 layer terakhir dibuka (maks. 100 epoch, lr 5e-5), batch 8, Adam, label smoothing 0,1,
early stopping patience 20, lr dibagi 2 setelah 10 epoch tanpa kemajuan.
"""
import argparse
import glob
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split

import model_def as md

SEED = 42
BATCH = 8


def parse_label(path):
    code = os.path.basename(path).split('-')[2]
    return md.RAVDESS_CODE_TO_IDX[code]


def write_status(run_dir, **kw):
    kw['updated'] = datetime.now(timezone.utc).isoformat(timespec='seconds')
    with open(os.path.join(run_dir, 'status.json'), 'w', encoding='utf-8') as f:
        json.dump(kw, f)


def build_dataset(data_dir, run_dir):
    files = sorted(glob.glob(os.path.join(data_dir, '**', '*.wav'), recursive=True))
    if not files:
        raise SystemExit('Tidak ada file WAV di dataset')
    X = np.zeros((len(files), 224, 224, 4), dtype=np.uint8)
    y = np.zeros(len(files), dtype=np.int64)
    for i, p in enumerate(files):
        y[i] = parse_label(p)
        channels, _ = md.four_channels(md.load_audio(p))
        X[i] = np.stack(channels, axis=-1)
        if i % 50 == 0:
            write_status(run_dir, state='running', stage='preprocessing', done=i, total=len(files))
    return X, y


def augment(x, rng):
    """Flip waktu, crop 85-100%, SpecAugment (2 pita frekuensi 0-19 baris, 2 pita waktu 0-24 kolom). Masker sama untuk semua kanal."""
    x = x.astype(np.float32) / 255.0
    if rng.random() < 0.5:
        x = x[:, ::-1, :]
    s = rng.uniform(0.85, 1.0)
    h = int(224 * s)
    top, left = rng.integers(0, 224 - h + 1), rng.integers(0, 224 - h + 1)
    x = tf.image.resize(x[top:top + h, left:left + h], (224, 224)).numpy()
    for _ in range(2):
        f0 = rng.integers(0, 224); fw = rng.integers(0, 20); x[f0:f0 + fw, :, :] = 0
        t0 = rng.integers(0, 224); tw = rng.integers(0, 25); x[:, t0:t0 + tw, :] = 0
    return x


def make_ds(X, y, shuffle, augment_on):
    def gen():
        rng = np.random.default_rng(SEED)
        idx = np.arange(len(X))
        if shuffle:
            rng.shuffle(idx)
        for i in idx:
            x = augment(X[i], rng) if augment_on else X[i].astype(np.float32) / 255.0
            yield x, tf.one_hot(y[i], len(md.EMOTIONS))
    ds = tf.data.Dataset.from_generator(gen, output_signature=(
        tf.TensorSpec((224, 224, 4), tf.float32), tf.TensorSpec((len(md.EMOTIONS),), tf.float32)))
    return ds.batch(BATCH).prefetch(tf.data.AUTOTUNE)


class StatusCallback(tf.keras.callbacks.Callback):
    def __init__(self, run_dir, stage, total):
        super().__init__(); self.run_dir, self.stage, self.total = run_dir, stage, total

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        write_status(self.run_dir, state='running', stage=self.stage, epoch=epoch + 1,
                     total_epochs=self.total, val_accuracy=float(logs.get('val_accuracy', 0)))


def compile_model(model, lr):
    model.compile(optimizer=tf.keras.optimizers.Adam(lr),
                  loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
                  metrics=['accuracy'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-dir', required=True)
    ap.add_argument('--data-dir', required=True)
    ap.add_argument('--epochs1', type=int, default=30)
    ap.add_argument('--epochs2', type=int, default=100)
    args = ap.parse_args()

    # Pengaman: jangan pernah menulis ke file pretrained
    if os.path.abspath(args.run_dir).startswith(os.path.abspath(os.path.dirname(md.PRETRAINED_WEIGHTS))):
        raise SystemExit('run-dir tidak boleh berada di folder model pretrained')
    run_dir = args.run_dir
    tf.keras.utils.set_random_seed(SEED)

    X, y = build_dataset(args.data_dir, run_dir)
    idx = np.arange(len(X))
    i_tr, i_tmp = train_test_split(idx, test_size=0.30, stratify=y, random_state=SEED)
    i_va, i_te = train_test_split(i_tmp, test_size=0.50, stratify=y[i_tmp], random_state=SEED)
    ds_tr = make_ds(X[i_tr], y[i_tr], shuffle=True, augment_on=True)
    ds_va = make_ds(X[i_va], y[i_va], shuffle=False, augment_on=False)

    model, base = md.build_model(n_classes=len(md.EMOTIONS), imagenet=True)  # ImageNet hanya untuk inisialisasi training

    def cb_common():  # objek callback baru untuk setiap tahap
        return [
            tf.keras.callbacks.EarlyStopping(monitor='val_accuracy', patience=20, restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(monitor='val_accuracy', factor=0.5, patience=10, mode='max'),
        ]

    # Tahap 1: backbone beku
    base.trainable = False
    compile_model(model, 5e-4)
    model.fit(ds_tr, validation_data=ds_va, epochs=args.epochs1,
              callbacks=cb_common() + [StatusCallback(run_dir, 'stage1', args.epochs1)], verbose=2)

    # Tahap 2: 100 layer terakhir ResNet50V2 dibuka; BatchNorm tetap beku
    base.trainable = True
    for layer in base.layers[:-100]:
        layer.trainable = False
    for layer in base.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
    compile_model(model, 5e-5)
    model.fit(ds_tr, validation_data=ds_va, epochs=args.epochs2,
              callbacks=cb_common() + [StatusCallback(run_dir, 'stage2', args.epochs2)], verbose=2)

    # Evaluasi pada 216 klip uji
    ds_te = make_ds(X[i_te], y[i_te], shuffle=False, augment_on=False)
    _, test_acc = model.evaluate(ds_te, verbose=0)

    weights_path = os.path.join(run_dir, 'weights.weights.h5')
    model.save_weights(weights_path)
    with open(os.path.join(run_dir, 'meta.json'), encoding='utf-8') as f:
        meta = json.load(f)
    meta.update({'state': 'done', 'test_accuracy': float(test_acc),
                 'n_train': int(len(i_tr)), 'n_val': int(len(i_va)), 'n_test': int(len(i_te))})
    with open(os.path.join(run_dir, 'meta.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f)
    write_status(run_dir, state='done', stage='done', test_accuracy=float(test_acc))


if __name__ == '__main__':
    try:
        main()
    except Exception as e:  # catat kegagalan ke status agar UI bisa menampilkannya
        rd = sys.argv[sys.argv.index('--run-dir') + 1] if '--run-dir' in sys.argv else None
        if rd:
            write_status(rd, state='error', message=str(e))
            meta_p = os.path.join(rd, 'meta.json')
            if os.path.isfile(meta_p):
                with open(meta_p, encoding='utf-8') as f:
                    m = json.load(f)
                m['state'] = 'error'
                with open(meta_p, 'w', encoding='utf-8') as f:
                    json.dump(m, f)
        raise
