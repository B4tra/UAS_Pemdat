# Klasterisasi Judul Netflix Berbasis Sinopsis untuk Dasar Sistem Rekomendasi Konten

Proyek akhir Data Science berbasis metodologi **CRISP-DM** yang berfokus pada *unsupervised clustering* judul Netflix hanya berdasarkan kolom sinopsis (`description`) dari dataset *Netflix Movies and TV Shows* (`data/raw/netflix_titles.csv`).

## Ringkasan Pendekatan
- **Representasi Teks:** Ekstraksi fitur **TF-IDF**, reduksi dimensi **TruncatedSVD**, dan **L2 normalization**.
- **Perbandingan Algoritma:** **K-Means**, **Agglomerative Clustering**, dan **Gaussian Mixture Model** pada data dan nilai *k* yang sama (`random_state=42`).
- **Dasar Rekomendasi & Evaluasi:** *Cosine similarity* yang dibatasi pada *cluster* yang sama, lalu dievaluasi menggunakan *genre overlap* dari kolom `listed_in` (genre tidak pernah dipakai sebagai fitur model).
- **Demo Web Lokal:** Aplikasi **Streamlit** (`app.py`) dengan dua halaman: (1) ringkasan dataset + EDA, dan (2) tabel perbandingan algoritma.

## Struktur Proyek

```text
netflix-clustering/
├── PROJECT_CONTEXT.md
├── README.md
├── requirements.txt
├── app.py
├── venv/
├── data/
│   ├── raw/
│   │   └── netflix_titles.csv
│   └── processed/
├── notebooks/
├── src/
├── artifacts/
├── reports/
│   └── figures/
└── docs/
    └── LIBRARY_LOG.md
```

## Perintah Harian (Windows PowerShell)

Jalankan perintah berikut dari folder `netflix-clustering/`:

```powershell
cd netflix-clustering
.\venv\Scripts\Activate.ps1
```

> Jika PowerShell memblokir eksekusi skrip `.ps1` pada sesi baru, jalankan terlebih dahulu:
> `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`

Setelah `venv` aktif:

```powershell
# Membuka Jupyter Notebook (gunakan kernel "Python 3.11 (netflix-clustering)")
jupyter notebook

# Menjalankan aplikasi Streamlit lokal
streamlit run app.py
```

Daftar lengkap *library* beserta versi dan tahap penggunaannya terdokumentasi di [docs/LIBRARY_LOG.md](docs/LIBRARY_LOG.md).
