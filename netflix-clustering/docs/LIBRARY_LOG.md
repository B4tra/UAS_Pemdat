# Log Library Pihak Ketiga

Dokumen ini mencatat seluruh *library* pihak ketiga yang digunakan secara langsung pada proyek **"Klasterisasi Judul Netflix Berbasis Sinopsis untuk Dasar Sistem Rekomendasi Konten"**, dengan versi yang sama persis (*pinned*) pada `requirements.txt`.

> Catatan: Sub-dependensi (*transitive dependencies*) dikelola secara otomatis oleh `pip` saat instalasi dari `requirements.txt`.

| No | Nama Library | Versi | Tujuan Penggunaan | Tahap Penggunaan (CRISP-DM / Deliverable) |
|---:|---|---|---|---|
| 1 | `pandas` | `3.1.2` | Manipulasi data tabular, pembacaan CSV, eksplorasi statistik, dan evaluasi *genre overlap* | Data Understanding, Data Preparation, Evaluation, Deployment |
| 2 | `numpy` | `2.4.6` | Operasi array numerik, perhitungan vektor, dan *cosine similarity* | Data Preparation, Modeling, Evaluation |
| 3 | `scipy` | `1.17.1` | Struktur *sparse matrix* hasil ekstraksi fitur TF-IDF dan dukungan komputasi ilmiah | Data Preparation, Modeling |
| 4 | `scikit-learn` | `1.9.1` | Ekstraksi teks (`TfidfVectorizer`), reduksi dimensi (`TruncatedSVD`), *L2 normalization*, algoritma K-Means, Agglomerative Clustering, Gaussian Mixture Model, serta metrik evaluasi (*Silhouette Score*, dll.) | Data Preparation, Modeling, Evaluation |
| 5 | `matplotlib` | `3.11.2` | Pembuatan grafik dasar dan penyimpanan visualisasi statis ke `reports/figures/` | Data Understanding, Evaluation, Deployment |
| 6 | `seaborn` | `0.13.2` | Visualisasi distribusi statistik dan *exploratory data analysis* (EDA) | Data Understanding, Evaluation, Deployment |
| 7 | `joblib` | `1.6.0` | Serialisasi dan pemuatan *pipeline*, model klasterisasi, serta matriks fitur ke/dari `artifacts/` | Modeling, Deployment |
| 8 | `streamlit` | `1.68.0` | Pembuatan aplikasi web demo lokal (halaman ringkasan dataset + EDA dan tabel perbandingan algoritma) | Deployment |
| 9 | `jupyter` | `1.1.1` | Lingkungan interaktif untuk menjalankan dan meninjau eksperimen pada `notebooks/` | Data Understanding, Data Preparation, Modeling, Evaluation |
| 10 | `ipykernel` | `7.4.0` | Penyedia *kernel* Python khusus `venv` agar *notebook* berjalan terisolasi di lingkungan proyek | Environment Setup & Notebooks |
| 11 | `nbconvert` | `7.17.2` | Eksekusi dan konversi *notebook* Jupyter secara terprogram untuk verifikasi maupun pelaporan | Evaluation & Reporting |
| 12 | `python-pptx` | `1.0.2` | Pembuatan otomatis dokumen presentasi `.pptx` (presentasi 15 menit) | Final Deliverable (Presentation) |
