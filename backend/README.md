# Backend SER Paper 2

API untuk menjalankan model Paper 2 dari aplikasi web. Backend dipisah dari situs Vercel karena TensorFlow dan model ResNet50V2 terlalu besar untuk fungsi serverless.

## Dua file model, tidak saling menimpa

| Model | File | Keterangan |
|---|---|---|
| `pretrained` | `models/pretrained/best_B4_opsiC.keras` | Model B4 yang sudah dilatih. Dunduh dari GitHub Release `Bobot` saat build Docker. Hanya dibaca. |
| run baru | `models/runs/<run_id>/weights.weights.h5` | Hasil training ulang dari tombol di aplikasi. Setiap training membuat folder baru. |

`train.py` punya pengaman yang menolak menulis ke folder model pretrained.

## Menjalankan lokal

    pip install -r requirements.txt
    # unduh best_B4_opsiC.keras dari release Bobot ke models/pretrained/
    # (opsional, untuk training ulang) set folder dataset RAVDESS:
    export SER_DATASET_DIR=/path/ke/ravdess_wav
    uvicorn app:app --reload --port 7860

Lalu di `web/index.html` isi `window.SER_API = "http://localhost:7860"`.

## Deploy

Gunakan Dockerfile di folder ini (misalnya di Hugging Face Spaces tipe Docker, Render, atau Railway). Set variabel:
- `SER_ALLOWED_ORIGINS` = domain situs Vercel, misalnya `https://nama-project.vercel.app`
- `SER_DATASET_DIR` jika training ulang ingin diaktifkan
- File model dunduh otomatis dari release `Bobot` saat build (argumen `MODEL_URL` bisa diubah)

## Endpoint

- `GET /api/health`
- `GET /api/models`
- `POST /api/predict` (file WAV, `model_id`)
- `POST /api/fetch-predict` (`url`, `model_id`), hanya tautan publik http/https
- `POST /api/train` (`epochs_stage1`, `epochs_stage2`)
- `GET /api/train/{run_id}`

## Catatan

Bobot model belum ada di repo. Tanpa `best_B4_opsiC.keras`, `/api/predict` mengembalikan 503 dan aplikasi menampilkan pesan bahwa model belum tersedia. Aplikasi tidak menampilkan prediksi palsu.
