# Paper 2: Hasil Eksperimen SER Multi-Kanal

Situs statis yang menampilkan hasil eksperimen Paper 2 (ablasi B1–B4, F1 per emosi, relevansi kanal, metode, dan keterbatasan).

## Deploy ke Vercel

Cara 1, lewat CLI:

    npm i -g vercel
    cd paper2-web
    vercel          # ikuti prompt, pilih preview
    vercel --prod   # deploy produksi

Cara 2, lewat dashboard: buat project baru di vercel.com, unggah folder ini (atau hubungkan repo GitHub), lalu deploy. Tidak ada build step; Vercel langsung menyajikan index.html.

## Catatan

Situs ini tidak menjalankan model. ResNet50V2 dan TensorFlow terlalu besar untuk fungsi serverless Vercel, sehingga halaman hanya menampilkan angka hasil yang sudah dihitung.
