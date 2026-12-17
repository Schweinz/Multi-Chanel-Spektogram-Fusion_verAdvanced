# Paper 2: Aplikasi SER Multi-Kanal

Situs statis untuk Paper 2. Tab **Coba Aplikasi** memuat alur lengkap: pilih sumber audio (unggah WAV atau tautan), pilih model, lihat tahap proses, lalu hasil berupa grafik probabilitas dan spektrogram yang sudah ditingkatkan.

## Menghubungkan backend

Prediksi dan training dijalankan oleh backend di folder `../backend`, karena TensorFlow dan model ResNet50V2 tidak bisa berjalan di Vercel. Di `index.html`, isi:

    window.SER_API = "https://url-backend-kamu"

Jika kosong, aplikasi tetap bisa menampilkan preview spektrogram dari file kamu, tetapi tidak menampilkan prediksi.

## Deploy ke Vercel

Atur Root Directory ke `web` dan Framework Preset ke *Other*. Tidak ada build step.
