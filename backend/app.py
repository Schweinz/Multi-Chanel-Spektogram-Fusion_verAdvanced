"""
Backend API untuk aplikasi Paper 2.

Endpoint:
  GET  /api/health
  GET  /api/models            daftar model: 'pretrained' (hanya baca) + run hasil training ulang
  POST /api/predict           upload WAV + model_id -> probabilitas 8 emosi + spektrogram yang sudah ditingkatkan
  POST /api/fetch-predict     sama, tapi file diambil dari tautan http(s) publik
  POST /api/train             mulai training ulang; hasilnya disimpan ke run baru, model lain tidak berubah
  GET  /api/train/{run_id}    status training
"""
import base64
import ipaddress
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
import uuid
from datetime import datetime, timezone

import cv2
import numpy as np
import tensorflow as tf
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

import model_def as md

MAX_BYTES = 5 * 1024 * 1024
ALLOWED_ORIGINS = [o.strip() for o in os.environ.get('SER_ALLOWED_ORIGINS', '*').split(',') if o.strip()]

app = FastAPI(title='SER Paper 2 API')
app.add_middleware(CORSMiddleware, allow_origins=ALLOWED_ORIGINS, allow_methods=['*'], allow_headers=['*'])

_model_cache = {}


def _now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def _run_dir(run_id):
    if not run_id.isalnum():
        raise HTTPException(400, 'run_id tidak valid')
    return os.path.join(md.RUNS_DIR, run_id)


def _list_runs():
    out = []
    if not os.path.isdir(md.RUNS_DIR):
        return out
    for rid in sorted(os.listdir(md.RUNS_DIR)):
        meta_p = os.path.join(md.RUNS_DIR, rid, 'meta.json')
        if os.path.isfile(meta_p):
            with open(meta_p, encoding='utf-8') as f:
                meta = json.load(f)
            if meta.get('state') == 'done':
                out.append({'id': rid, 'label': f"Hasil training ulang {meta.get('created', rid)}",
                            'readonly': False, 'test_accuracy': meta.get('test_accuracy')})
    return out


def _load_model(model_id):
    if model_id in _model_cache:
        return _model_cache[model_id]
    if model_id == 'pretrained':
        path = md.PRETRAINED_WEIGHTS
    else:
        path = os.path.join(_run_dir(model_id), 'weights.weights.h5')
    if not os.path.isfile(path):
        raise HTTPException(503, 'File bobot model belum tersedia di server')
    if path.endswith('.keras'):
        # File lengkap dari training (arsitektur + bobot)
        model = tf.keras.models.load_model(path, compile=False,
                                           custom_objects={'CastToFloat32': md.CastToFloat32})
    else:
        model, _ = md.build_model(n_classes=len(md.EMOTIONS))
        model.load_weights(path)
    _model_cache[model_id] = model
    return model


def _encode_jpg(img):
    ok, buf = cv2.imencode('.jpg', img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    return base64.b64encode(buf.tobytes()).decode('ascii') if ok else ''


def _predict_file(path, model_id):
    model = _load_model(model_id)
    y = md.load_audio(path)
    channels, tensor = md.four_channels(y)
    probs = model.predict(tensor[None, ...], verbose=0)[0].astype(float)
    top = int(np.argmax(probs))
    names = ['Mel', 'MFCC', 'CQT', 'Chroma']
    return {
        'model': model_id,
        'labels': md.EMOTIONS,
        'probs': [round(p, 6) for p in probs],
        'top': md.EMOTIONS[top],
        'top_prob': round(float(probs[top]), 6),
        'channels': [{'name': n, 'jpg_base64': _encode_jpg(c)} for n, c in zip(names, channels)],
    }


def _is_public_host(host):
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror:
        return False
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            return False
    return True


@app.get('/api/health')
def health():
    return {'ok': True, 'pretrained_available': os.path.isfile(md.PRETRAINED_WEIGHTS)}


@app.get('/api/models')
def models():
    items = [{'id': 'pretrained', 'label': 'Model terlatih (Paper 2, B4)', 'readonly': True,
              'available': os.path.isfile(md.PRETRAINED_WEIGHTS)}]
    items += _list_runs()
    return {'models': items}


@app.post('/api/predict')
async def predict(file: UploadFile = File(...), model_id: str = Form('pretrained')):
    data = await file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(413, 'File lebih dari 5 MB')
    with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp:
        tmp.write(data)
        path = tmp.name
    try:
        return _predict_file(path, model_id)
    finally:
        os.unlink(path)


@app.post('/api/fetch-predict')
def fetch_predict(url: str = Form(...), model_id: str = Form('pretrained')):
    parts = urllib.parse.urlparse(url)
    if parts.scheme not in ('http', 'https') or not parts.hostname:
        raise HTTPException(400, 'Tautan harus http atau https')
    if not _is_public_host(parts.hostname):
        raise HTTPException(400, 'Host tidak diizinkan')
    req = urllib.request.Request(url, headers={'User-Agent': 'ser-paper2/1.0'})
    with urllib.request.urlopen(req, timeout=15) as resp:
        ctype = resp.headers.get('Content-Type', '')
        if 'audio' not in ctype and 'octet-stream' not in ctype:
            raise HTTPException(400, 'Tautan bukan file audio')
        data = resp.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, 'File lebih dari 5 MB')
    with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp:
        tmp.write(data)
        path = tmp.name
    try:
        return _predict_file(path, model_id)
    finally:
        os.unlink(path)


@app.post('/api/train')
def start_train(epochs_stage1: int = Form(30), epochs_stage2: int = Form(100)):
    dataset = os.environ.get('SER_DATASET_DIR')
    if not dataset or not os.path.isdir(dataset):
        raise HTTPException(503, 'Folder dataset RAVDESS belum dikonfigurasi di server (SER_DATASET_DIR)')
    # Satu training dalam satu waktu
    for rid in os.listdir(md.RUNS_DIR) if os.path.isdir(md.RUNS_DIR) else []:
        st = os.path.join(md.RUNS_DIR, rid, 'status.json')
        if os.path.isfile(st):
            with open(st, encoding='utf-8') as f:
                if json.load(f).get('state') == 'running':
                    raise HTTPException(409, 'Training lain sedang berjalan')
    run_id = datetime.now().strftime('run%Y%m%d%H%M%S') + uuid.uuid4().hex[:4]
    rdir = _run_dir(run_id)
    os.makedirs(rdir, exist_ok=True)
    with open(os.path.join(rdir, 'meta.json'), 'w', encoding='utf-8') as f:
        json.dump({'id': run_id, 'created': _now(), 'state': 'running'}, f)
    subprocess.Popen([sys.executable, os.path.join(md.BASE_DIR, 'train.py'),
                      '--run-dir', rdir, '--data-dir', dataset,
                      '--epochs1', str(epochs_stage1), '--epochs2', str(epochs_stage2)],
                     stdout=open(os.path.join(rdir, 'log.txt'), 'w'), stderr=subprocess.STDOUT)
    return {'run_id': run_id, 'state': 'running'}


@app.get('/api/train/{run_id}')
def train_status(run_id: str):
    rdir = _run_dir(run_id)
    st = os.path.join(rdir, 'status.json')
    if not os.path.isfile(st):
        meta = os.path.join(rdir, 'meta.json')
        if os.path.isfile(meta):
            with open(meta, encoding='utf-8') as f:
                return json.load(f)
        raise HTTPException(404, 'Run tidak ditemukan')
    with open(st, encoding='utf-8') as f:
        return json.load(f)
