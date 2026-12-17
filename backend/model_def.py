"""
Definisi model dan preprocessing Paper 2 (ResNet50V2 + SE + BiGRU, 4 kanal spektrogram).
Konstanta sama dengan config.py di root repo.
"""
import os
import numpy as np
import cv2
import librosa
import tensorflow as tf

SR = 22050
DURATION = 3.0
N_FFT = 2048
HOP = 512
N_MELS = 128
N_MFCC = 40
N_CQT_BINS = 84
BINS_PER_OCTAVE = 12
IMG = (224, 224)
CLAHE_CLIP = 2.0
CLAHE_GRID = (8, 8)
UM_SIGMA = 1.0
UM_STRENGTH = 1.5
SE_RATIO = 16
L2_REG = 1e-4
DROPOUT = 0.5

# Urutan label sama dengan kode training dan front-end
EMOTIONS = ['neutral', 'calm', 'happy', 'sad', 'angry', 'fearful', 'disgust', 'surprised']
# Kode emosi di nama file RAVDESS (bagian ketiga)
RAVDESS_CODE_TO_IDX = {'01': 0, '02': 1, '03': 2, '04': 3, '05': 4, '06': 5, '07': 6, '08': 7}

BASE_DIR = os.environ.get('SER_BASE_DIR', os.path.dirname(os.path.abspath(__file__)))
# File model terlatih yang dipakai untuk prediksi. Hanya dibaca, tidak pernah ditulis.
PRETRAINED_WEIGHTS = os.environ.get(
    'SER_PRETRAINED_WEIGHTS',
    os.path.join(BASE_DIR, 'models', 'pretrained', 'ser_b4_pretrained.weights.h5'))
# Hasil training ulang disimpan di sini, satu folder per run. Tidak pernah menimpa file pretrained.
RUNS_DIR = os.environ.get('SER_RUNS_DIR', os.path.join(BASE_DIR, 'models', 'runs'))


def load_audio(path):
    """Mono, 22.050 Hz, 3 detik. Klip panjang dipotong dari tengah, klip pendek dipad refleksi."""
    y, _ = librosa.load(path, sr=SR, mono=True)
    target = int(SR * DURATION)
    if len(y) > target:
        start = (len(y) - target) // 2
        y = y[start:start + target]
    elif len(y) < target:
        y = np.pad(y, (0, target - len(y)), mode='reflect') if len(y) > 1 else np.zeros(target, dtype=np.float32)
    return y.astype(np.float32)


def _to_uint8_image(spec):
    lo, hi = float(spec.min()), float(spec.max())
    norm = (spec - lo) / (hi - lo) * 255 if hi > lo else np.zeros_like(spec)
    return cv2.resize(norm.astype(np.uint8), IMG, interpolation=cv2.INTER_AREA)


def _enhance(img):
    """CLAHE lalu unsharp masking, sama dengan step3_dip_enhancement.py."""
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=CLAHE_GRID)
    img = clahe.apply(img)
    blur = cv2.GaussianBlur(img, (0, 0), sigmaX=UM_SIGMA, sigmaY=UM_SIGMA)
    return cv2.addWeighted(img, 1 + UM_STRENGTH, blur, -UM_STRENGTH, 0)


def four_channels(y):
    """Mengembalikan (channels uint8 list [mel, mfcc, cqt, chroma] yang sudah ditingkatkan, tensor 224x224x4 float32)."""
    mel = librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=SR, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS))
    mfcc = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=N_MFCC, n_fft=N_FFT, hop_length=HOP)
    cqt = librosa.amplitude_to_db(np.abs(librosa.cqt(y, sr=SR, hop_length=HOP,
                                                    n_bins=N_CQT_BINS, bins_per_octave=BINS_PER_OCTAVE)))
    chroma = librosa.feature.chroma_stft(y=y, sr=SR, n_fft=N_FFT, hop_length=HOP)
    channels = [_enhance(_to_uint8_image(s)) for s in (mel, mfcc, cqt, chroma)]
    tensor = np.stack([c.astype(np.float32) / 255.0 for c in channels], axis=-1)
    return channels, tensor


class CastToFloat32(tf.keras.layers.Layer):
    def call(self, x):
        return tf.cast(x, tf.float32)


def se_block(x, ratio=SE_RATIO):
    C = x.shape[-1]
    sq = tf.keras.layers.GlobalAveragePooling2D()(x)
    ex = tf.keras.layers.Dense(max(C // ratio, 1), activation='relu',
                               kernel_regularizer=tf.keras.regularizers.l2(L2_REG))(sq)
    ex = tf.keras.layers.Dense(C, activation='sigmoid',
                               kernel_regularizer=tf.keras.regularizers.l2(L2_REG))(ex)
    ex = tf.keras.layers.Reshape((1, 1, C))(ex)
    return tf.keras.layers.Multiply()([x, ex])


def build_model(n_classes=8, imagenet=False):
    """Arsitektur sama dengan build_model_opsi_c di step5_train.py.
    imagenet=False agar backend tidak mengunduh bobot ImageNet; bobot akhir dimuat dari file."""
    inputs = tf.keras.Input(shape=(224, 224, 4), name='input_4ch')
    x = tf.keras.layers.Conv2D(3, (1, 1), padding='same', use_bias=False, name='channel_proj',
                               kernel_regularizer=tf.keras.regularizers.l2(L2_REG))(inputs)
    x = tf.keras.layers.BatchNormalization(name='proj_bn')(x)
    x = tf.keras.layers.Activation('relu', name='proj_relu')(x)
    base = tf.keras.applications.ResNet50V2(include_top=False,
                                            weights='imagenet' if imagenet else None,
                                            input_shape=(224, 224, 3), pooling=None)
    x = base(x, training=False)
    x = se_block(x)
    x = tf.keras.layers.Reshape((7 * 7, 2048), name='reshape_to_seq')(x)
    x = tf.keras.layers.Bidirectional(
        tf.keras.layers.GRU(64, return_sequences=False,
                            kernel_regularizer=tf.keras.regularizers.l2(L2_REG),
                            recurrent_regularizer=tf.keras.regularizers.l2(L2_REG / 10)),
        name='bigru')(x)
    x = tf.keras.layers.Dense(128, kernel_regularizer=tf.keras.regularizers.l2(L2_REG), name='head_dense')(x)
    x = tf.keras.layers.BatchNormalization(name='head_bn')(x)
    x = tf.keras.layers.Activation('relu', name='head_relu')(x)
    x = tf.keras.layers.Dropout(DROPOUT, name='head_dropout')(x)
    x = CastToFloat32(name='cast_fp32')(x)
    outputs = tf.keras.layers.Dense(n_classes, activation='softmax', name='predictions', dtype='float32')(x)
    model = tf.keras.Model(inputs, outputs, name='SER_OpsiC')
    return model, base
