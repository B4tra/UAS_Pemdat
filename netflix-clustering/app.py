"""Aplikasi Streamlit lokal: Klasterisasi Judul Netflix Berbasis Sinopsis.

Aplikasi ini HANYA memuat artefak yang sudah dihitung sebelumnya (tidak ada pelatihan ulang).
Jalankan dengan: streamlit run app.py
"""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

# Jalur relatif terhadap lokasi app.py (tanpa hard-coded absolute path)
PROJECT_ROOT = Path(__file__).resolve().parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

st.set_page_config(page_title="Klasterisasi Judul Netflix", page_icon="🎬", layout="wide")


class ArtefakHilang(Exception):
    """Dilempar ketika berkas artefak yang dibutuhkan tidak ditemukan."""


def _pastikan_ada(path: Path) -> Path:
    if not path.exists():
        raise ArtefakHilang(path.relative_to(PROJECT_ROOT).as_posix())
    return path


@st.cache_data(show_spinner=False)
def muat_json(nama_berkas: str) -> dict:
    path = _pastikan_ada(ARTIFACTS_DIR / nama_berkas)
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def muat_csv(nama_berkas: str) -> pd.DataFrame:
    return pd.read_csv(_pastikan_ada(ARTIFACTS_DIR / nama_berkas))


@st.cache_data(show_spinner=False)
def muat_gambar(nama_berkas: str) -> bytes:
    return _pastikan_ada(FIGURES_DIR / nama_berkas).read_bytes()


def tampilkan_gambar(nama_berkas: str, keterangan: str) -> None:
    """Menampilkan gambar; bila hilang, tampilkan pesan ramah (bukan crash)."""
    try:
        st.image(muat_gambar(nama_berkas), caption=keterangan, width="stretch")
    except ArtefakHilang as err:
        st.warning(
            f"Gambar `{err}` belum tersedia. Jalankan notebook yang sesuai terlebih dahulu "
            "untuk menghasilkannya."
        )


def pesan_artefak_hilang(err: ArtefakHilang, notebook: str) -> None:
    st.error(
        f"Berkas artefak `{err}` tidak ditemukan. "
        f"Jalankan notebook `{notebook}` terlebih dahulu, lalu muat ulang halaman ini."
    )


# ---------------------------------------------------------------------------
# Halaman 1: Ringkasan Dataset dan EDA
# ---------------------------------------------------------------------------
def halaman_ringkasan() -> None:
    st.title("Klasterisasi Judul Netflix Berbasis Sinopsis")
    st.subheader("Dasar Sistem Rekomendasi Konten")
    st.markdown(
        """
Proyek ini mengelompokkan judul film dan serial Netflix hanya berdasarkan teks sinopsis
(kolom `description`) menggunakan metodologi **CRISP-DM**. Teks direpresentasikan dengan
**TF-IDF**, direduksi dengan **TruncatedSVD**, lalu dinormalisasi **L2**. Tiga algoritma
dibandingkan pada data dan jumlah *cluster* yang sama: **K-Means**, **Agglomerative Clustering**,
dan **Gaussian Mixture Model**. Hasil *cluster* menjadi dasar rekomendasi konten melalui
*cosine similarity* di dalam *cluster* yang sama, dan dievaluasi dengan *genre overlap*
(`listed_in` hanya untuk evaluasi, tidak pernah menjadi fitur model).
        """
    )

    st.header("Angka Kunci Dataset")
    try:
        eda = muat_json("eda_summary.json")
    except ArtefakHilang as err:
        pesan_artefak_hilang(err, "notebooks/01_data_understanding.ipynb")
        return

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Jumlah Judul", f"{eda['n_rows']:,}")
    k2.metric("Jumlah Kolom", eda["n_columns"])
    k3.metric("Film (Movie)", f"{eda['n_movies']:,}")
    k4.metric("Serial TV (TV Show)", f"{eda['n_tv_shows']:,}")

    k5, k6, k7, k8 = st.columns(4)
    k5.metric("Rentang Tahun Rilis", f"{eda['release_year_min']} - {eda['release_year_max']}")
    k6.metric("Jumlah Genre Unik", eda["n_unique_genres"])
    k7.metric("Rata-rata Kata per Sinopsis", f"{eda['description_words_mean']:.1f}")
    k8.metric("Sinopsis Kosong", eda["description_missing"])

    st.header("Eksplorasi Data (EDA)")
    kiri, kanan = st.columns(2)
    with kiri:
        tampilkan_gambar("01_type_distribution.png", "Komposisi tipe konten")
        tampilkan_gambar("01_top_genres.png", "15 genre terbanyak (hanya untuk eksplorasi dan evaluasi)")
        tampilkan_gambar("01_missing_values.png", "Persentase missing value per kolom")
    with kanan:
        tampilkan_gambar("01_release_year.png", "Jumlah judul per tahun rilis")
        tampilkan_gambar("01_description_length.png", "Distribusi panjang sinopsis")
        tampilkan_gambar("02_svd_explained_variance.png", "Cumulative explained variance TruncatedSVD (100 komponen)")


# ---------------------------------------------------------------------------
# Halaman 2: Perbandingan Algoritma
# ---------------------------------------------------------------------------
KOLOM_TERTINGGI = ["silhouette_score", "calinski_harabasz_index", "min_max_ratio", "stability_ari_mean"]
KOLOM_TERENDAH = ["davies_bouldin_index", "fit_time_sec", "size_std"]

NAMA_KOLOM = {
    "algorithm": "Algoritma",
    "silhouette_score": "Silhouette Score (↑)",
    "davies_bouldin_index": "Davies-Bouldin Index (↓)",
    "calinski_harabasz_index": "Calinski-Harabasz Index (↑)",
    "fit_time_sec": "Fit Time (detik) (↓)",
    "min_max_ratio": "Rasio Ukuran Min/Max (↑)",
    "size_std": "Std Ukuran Cluster (↓)",
    "stability_ari_mean": "Stabilitas 10-Seed Mean ARI (↑)",
}


def _sorot_terbaik(df: pd.DataFrame):
    """Styler: sorot nilai terbaik per metrik (hijau)."""
    gaya = "background-color: #c7f0d2; color: #0b4d1f; font-weight: bold"

    def warna(kolom: pd.Series):
        if kolom.name in KOLOM_TERTINGGI:
            terbaik = kolom.max()
        elif kolom.name in KOLOM_TERENDAH:
            terbaik = kolom.min()
        else:
            return [""] * len(kolom)
        return [gaya if v == terbaik else "" for v in kolom]

    format_angka = {
        "silhouette_score": "{:.4f}",
        "davies_bouldin_index": "{:.4f}",
        "calinski_harabasz_index": "{:.2f}",
        "fit_time_sec": "{:.4f}",
        "min_max_ratio": "{:.4f}",
        "size_std": "{:.2f}",
        "stability_ari_mean": "{:.4f}",
    }
    return df.style.apply(warna, axis=0).format(format_angka)


def halaman_perbandingan() -> None:
    st.title("Perbandingan Algoritma Klasterisasi")

    try:
        hasil = muat_csv("results_comparison.csv")
    except ArtefakHilang as err:
        pesan_artefak_hilang(err, "notebooks/04_evaluation.ipynb")
        return

    k_terpilih = int(hasil["k"].iloc[0])
    terbaik = hasil.loc[hasil["is_best"].astype(bool)].iloc[0]

    c1, c2, c3 = st.columns(3)
    c1.metric("Jumlah Cluster (k)", k_terpilih)
    c2.metric("Algoritma Terbaik", str(terbaik["algorithm"]))
    c3.metric("Silhouette Score Terbaik", f"{hasil['silhouette_score'].max():.4f}")

    st.header("Tabel Perbandingan Metrik")
    st.caption("Sel berwarna hijau menandai nilai terbaik pada setiap metrik. Panah menunjukkan arah yang lebih baik.")
    kolom_tampil = [c for c in NAMA_KOLOM if c in hasil.columns]
    tabel = hasil[kolom_tampil].set_index("algorithm")
    st.dataframe(_sorot_terbaik(tabel).relabel_index([NAMA_KOLOM[c] for c in tabel.columns], axis=1), width="stretch")

    st.header("Kesimpulan")
    st.markdown(
        f"""
- **{terbaik['algorithm']}** dipilih sebagai algoritma terbaik secara keseluruhan (rata-rata peringkat
  **{terbaik['mean_rank']:.2f}**; semakin kecil semakin baik) pada **k = {k_terpilih}**.
- Unggul pada **Silhouette Score**, **Davies-Bouldin Index**, **Calinski-Harabasz Index**, dan waktu pelatihan tercepat.
- *Trade-off*: **Gaussian Mixture Model** menghasilkan ukuran *cluster* paling merata, sedangkan
  **Agglomerative Clustering** paling stabil karena deterministik (ARI = 1).
- Nilai *Silhouette Score* yang rendah (di bawah 0,1) lazim pada teks pendek berbasis **TF-IDF**, sehingga
  hasil juga dinilai dari interpretabilitas tema dan *genre overlap*.
        """
    )

    st.header("Visualisasi 2D Cluster (PCA)")
    tampilkan_gambar("04_pca_clusters_2d.png", f"Proyeksi PCA 2D pada X_svd, diwarnai menurut cluster {terbaik['algorithm']}")

    st.header("Ringkasan Tema Cluster")
    try:
        ringkasan = muat_csv("cluster_summary.csv")
    except ArtefakHilang as err:
        pesan_artefak_hilang(err, "notebooks/04_evaluation.ipynb")
        return
    tampil = ringkasan[["cluster_id", "theme_name", "size", "percentage", "top_10_terms"]].rename(
        columns={
            "cluster_id": "Cluster",
            "theme_name": "Nama Tema",
            "size": "Jumlah Judul",
            "percentage": "Persentase (%)",
            "top_10_terms": "10 Istilah TF-IDF Teratas",
        }
    )
    st.dataframe(tampil, width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# Navigasi sidebar (hanya 2 halaman)
# ---------------------------------------------------------------------------
st.sidebar.title("Navigasi")
pilihan = st.sidebar.radio("Pilih halaman:", ["Ringkasan Dataset dan EDA", "Perbandingan Algoritma"])

if pilihan == "Ringkasan Dataset dan EDA":
    halaman_ringkasan()
else:
    halaman_perbandingan()
