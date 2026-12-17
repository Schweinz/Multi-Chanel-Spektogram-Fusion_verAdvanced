# Backend SER Paper 2

API untuk menjalankan model Paper 2 dari aplikasi web. Backend dipisah dari situs Vercel karena TensorFlow dan model ResNet50V2 terlalu besar untuk fungsi serverless.

## Dua file model, tidak saling menimpa

| Model | File | Keterangan |
|---|---|---|
| `pretrained` | `models/pretrained/ser_b4_pretrained.weights.h5` | Model yang sudah dilatih. Hanya dibaca. Tidak pernah ditulis oleh backend. |
| run baru | `models/runs/<run_id>/weights.weights.h5` | Hasil training ulang dari tombol di aplikasi. Setiap training membuat folder baru. |

`train.py` punya pengaman yang menolak menulis ke folder model pretrained.

## Menjalankan lokal

    pip install -r requirements.txt
    # letakkan bobot terlatih di models/pretrained/ser_b4_pretrained.weights.h5
    # (opsional, untuk training ulang) set folder dataset RAVDESS:
    export SER_DATASET_DIR=/path/ke/ravdess_wav
    uvicorn app:app --reload --port 7860

Lalu di `web/index.html` isi `window.SER_API = "http://localhost:7860"`.

## Deploy

Gunakan Dockerfile di folder ini (misalnya di Hugging Face Spaces tipe Docker, Render, atau Railway). Set variabel:
- `SER_ALLOWED_ORIGINS` = domain situs Vercel, misalnya `https://nama-project.vercel.app`
- `SER_DATASET_DIR` jika training ulang ingin diaktifkan
- File bobot pretrained harus disertakan di `models/pretrained/`

## Endpoint

- `GET /api/health`
- `GET /api/models`
- `POST /api/predict` (file WAV, `model_id`)
- `POST /api/fetch-predict` (`url`, `model_id`), hanya tautan publik http/https
- `POST /api/train` (`epochs_stage1`, `epochs_stage2`)
- `GET /api/train/{run_id}`

## Catatan

Bobot model belum ada di repo. Tanpa `ser_b4_pretrained.weights.h5`, `/api/predict` mengembalikan 503 dan aplikasi menampilkan pesan bahwa model belum tersedia. Aplikasi tidak menampilkan prediksi palsu.
