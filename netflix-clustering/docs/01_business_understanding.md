# Tahap 1 CRISP-DM: Business Understanding
**Judul Proyek:** Klasterisasi Judul Netflix Berbasis Sinopsis untuk Dasar Sistem Rekomendasi Konten

## 1. Latar Belakang
Pertumbuhan katalog pada platform *video streaming* seperti Netflix menimbulkan tantangan *information overload* bagi pengguna serta masalah *item cold-start* pada konten baru yang belum memiliki riwayat interaksi pengguna. Pengelompokan otomatis (*content clustering*) berbasis teks sinopsis (`description`) membantu memetakan tema naratif katalog secara objektif tanpa bias pelabelan manual, sekaligus mempersempit ruang pencarian kandidat rekomendasi konten serupa.

## 2. Rumusan Masalah
1. Bagaimana merepresentasikan sinopsis (`description`) judul Netflix melalui **TF-IDF**, **TruncatedSVD**, dan **L2 normalization** agar menghasilkan *cluster* tematik yang koheren dan mudah diinterpretasikan?
2. Bagaimana perbandingan performa **K-Means**, **Agglomerative Clustering**, dan **Gaussian Mixture Model** pada fitur serta jumlah *cluster* ($k$) yang sama (`random_state=42`) berdasarkan metrik internal?
3. Apakah rekomendasi berbasis **cosine similarity** di dalam *cluster* yang sama menghasilkan *genre overlap* (`listed_in`) yang lebih tinggi dibandingkan *random baseline*?

## 3. Tujuan Proyek
1. Membangun *pipeline* representasi teks sinopsis berbahasa Inggris menggunakan **TF-IDF**, **TruncatedSVD**, dan **L2 normalization**.
2. Membandingkan **K-Means**, **Agglomerative Clustering**, dan **Gaussian Mixture Model** secara adil pada matriks data dan nilai $k$ yang identik (`random_state=42`).
3. Menguji efektivitas **cosine similarity** dalam *cluster* yang sama sebagai dasar rekomendasi konten menggunakan evaluasi *genre overlap* pada `listed_in`.
4. Menyajikan hasil eksplorasi data dan tabel perbandingan algoritma melalui demo **Streamlit** lokal serta presentasi akhir.

## 4. Kriteria Keberhasilan
1. **Perbandingan Kuantitatif Algoritma:** Tepat **3 algoritma** dievaluasi pada data, nilai $k$, dan `random_state=42` yang identik menggunakan **Silhouette Score** ($> 0$), **Davies-Bouldin Index** (lebih rendah lebih baik), dan **Calinski-Harabasz Index** (lebih tinggi lebih baik) hingga terpilih **1 model terbaik**.
2. **Interpretabilitas & Keseimbangan Klaster:** **100% *cluster*** pada model terpilih memiliki nama tema unik berdasarkan **Top-10 kata kunci TF-IDF** dan **$\ge 3$ sampel judul representatif**, dengan ukuran satu *cluster* terbesar **$\le 50\%$** total data.
3. **Validasi Dasar Rekomendasi (*Genre Overlap*):** Rekomendasi **Top-5** berbasis *cluster-restricted cosine similarity* mencapai rata-rata *genre overlap* pada `listed_in` (proporsi rekomendasi berbagi $\ge 1$ genre dan rata-rata *Jaccard similarity*) **lebih tinggi ($> 1{,}0\times$)** dibandingkan *random baseline* (`random_state=42`).
4. **Kesiapan *Deliverable* Lokal:** **100% keluaran proyek** (*4 notebook* CRISP-DM, artefak `artifacts/`, presentasi `.pptx`, dan aplikasi **Streamlit** `app.py` 2 halaman) berjalan lokal dengan **0 *runtime error***.

## 5. Ruang Lingkup dan Batasan
- **Pendekatan *Content-Based* Murni:** Dataset `data/raw/netflix_titles.csv` (`8.807` baris, `12` kolom) tidak memiliki data interaksi pengguna, sehingga *collaborative filtering* tidak tercakup.
- **Fitur Tunggal Sinopsis Bahasa Inggris:** Pemodelan klasterisasi **hanya** memakai teks berbahasa Inggris pada kolom `description`. Kolom `listed_in` **tidak pernah** menjadi fitur model dan hanya digunakan saat evaluasi *genre overlap*.
- **Dasar Rekomendasi:** Hasil klasterisasi dan *cosine similarity* merupakan fondasi penyaringan kandidat, bukan sistem rekomendasi produksi penuh.
- **Demo Lokal Terbatas:** Aplikasi **Streamlit** hanya berjalan lokal dengan **2 halaman**: (1) ringkasan dataset + EDA, dan (2) tabel perbandingan algoritma.

## 6. Pemetaan CRISP-DM ke Notebook dan File Proyek

| Tahap CRISP-DM | Berkas Proyek | Keluaran Utama |
|---|---|---|
| 1. *Business Understanding* | `docs/01_business_understanding.md` | Rumusan masalah, kriteria keberhasilan terukur, batasan, mitigasi risiko |
| 2. *Data Understanding* | `notebooks/01_data_understanding.ipynb`, `reports/figures/` | Profil kualitas data, statistik teks `description`, visualisasi EDA |
| 3. *Data Preparation* | `notebooks/02_data_preparation.ipynb`, `data/processed/`, `artifacts/`, `src/` | Pembersihan sinopsis, matriks **TF-IDF**, proyeksi **TruncatedSVD** + **L2 normalization** |
| 4. *Modeling* | `notebooks/03_modeling.ipynb`, `artifacts/` | Penentuan $k$ serta pelatihan **K-Means**, **Agglomerative Clustering**, dan **GMM** (`random_state=42`) |
| 5. *Evaluation* | `notebooks/04_evaluation.ipynb`, `reports/figures/` | Metrik internal, penamaan tema *cluster*, evaluasi *Top-5 genre overlap* vs *random baseline* |
| 6. *Deployment* | `app.py`, berkas `.pptx`, `docs/LIBRARY_LOG.md` | Aplikasi **Streamlit** lokal (2 halaman) dan materi presentasi 15 menit |

## 7. Risiko dan Mitigasinya

| Risiko Teknis | Dampak | Strategi Mitigasi |
|---|---|---|
| **Silhouette Score rendah pada data teks** | Matriks teks *sparse* membuat jarak antardokumen rapat | Reduksi dimensi **TruncatedSVD** + **L2 normalization**, dipadukan evaluasi 3 metrik, koherensi tema, dan *genre overlap* |
| **Klaster didominasi nama tokoh / kata umum** | Tema *cluster* bias pada nama karakter atau kata generik | Penghapusan *English stopwords*, penyaringan ambang `min_df` & `max_df`, serta audit Top-10 kata TF-IDF |
| **Sinopsis sangat pendek (1–2 kalimat)** | Minimnya irisan kosakata langsung antarjudul | Proyeksi ruang laten **TruncatedSVD** untuk menangkap kemiripan konteks semantik |
| **Beban memori Agglomerative & GMM** | Tidak efisien jika dilatih pada matriks TF-IDF penuh | Melatih ketiga algoritma pada matriks padat hasil **TruncatedSVD** + **L2 normalization** yang seragam |

## 8. Studi Kasus Rujukan

> **[PLACEHOLDER — AKAN DIISI OLEH PENULIS]**

| No | Penulis & Tahun | Objek Studi | Metode | Temuan Utama & Relevansi |
|---:|---|---|---|---|
| 1 | *[Isi Penulis, Tahun]* | *[Isi Dataset/Domain]* | *[Mis. TF-IDF + K-Means]* | *[Isi metrik/temuan utama dan perbandingan dengan proyek ini]* |
| 2 | *[Isi Penulis, Tahun]* | *[Isi Dataset/Domain]* | *[Mis. SVD + Clustering]* | *[Isi metrik/temuan utama dan celah yang dijawab proyek ini]* |
