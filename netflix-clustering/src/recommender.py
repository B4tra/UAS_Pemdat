"""Modul sistem dasar rekomendasi konten Netflix berbasis kemiripan sinopsis (X_svd).

Catatan penting sesuai konvensi proyek:
- Kemiripan (cosine similarity) dihitung MURNI dari dot product matriks X_svd
  yang telah dinormalisasi L2 (hasil TF-IDF + TruncatedSVD + L2 Normalizer).
- Kolom genre (`listed_in`) TIDAK PERNAH digunakan untuk menghitung kemiripan;
  fungsi penguraian genre di modul ini semata-mata dipakai pada tahap evaluasi.
"""

from __future__ import annotations

import difflib
from pathlib import Path
import time
import warnings

import numpy as np
import pandas as pd

RANDOM_STATE = 42


def resolve_project_root() -> Path:
    """Menentukan direktori root proyek `netflix-clustering` secara relatif."""
    here = Path(__file__).resolve().parent.parent
    if (here / "artifacts" / "X_svd.npy").exists():
        return here
    for cand in [Path.cwd(), Path.cwd().parent, Path.cwd() / "netflix-clustering"]:
        if (cand / "artifacts" / "X_svd.npy").exists():
            return cand
    raise FileNotFoundError("Direktori proyek netflix-clustering tidak dapat ditemukan secara relatif.")


def normalize_title_key(title: str) -> str:
    """Menormalisasi judul untuk pencarian case-insensitive dan tahan spasi khusus (mis. \\xa0)."""
    return " ".join(str(title).split()).lower()


def parse_genre_set(listed_in_value: str) -> set[str]:
    """Mengubah string kolom `listed_in` menjadi himpunan genre (khusus evaluasi)."""
    if pd.isna(listed_in_value):
        return set()
    return {g.strip() for g in str(listed_in_value).split(",") if g.strip()}


class SynopsisRecommender:
    """Kelas pembungkus pencarian rekomendasi berbasis dot product pada X_svd."""

    def __init__(self, project_root: Path | None = None) -> None:
        self.project_root = project_root if project_root is not None else resolve_project_root()
        artifacts_dir = self.project_root / "artifacts"
        clustered_path = self.project_root / "data" / "processed" / "df_clustered.csv"
        results_comp_path = artifacts_dir / "results_comparison.csv"
        cluster_sum_path = artifacts_dir / "cluster_summary.csv"
        x_svd_path = artifacts_dir / "X_svd.npy"

        # Memuat algoritma terbaik secara dinamis dari artifacts/results_comparison.csv
        df_results = pd.read_csv(results_comp_path)
        best_rows = df_results.loc[df_results["is_best"].astype(bool)]
        if best_rows.empty:
            raise ValueError("Tidak ditemukan baris dengan is_best=True pada results_comparison.csv.")

        self.best_algorithm: str = str(best_rows.iloc[0]["algorithm"])
        self.best_label_col: str = str(best_rows.iloc[0]["label_column"])

        # Memuat dataset terklaster, matriks X_svd (L2-normalized), dan nama tema cluster
        self.df = pd.read_csv(clustered_path).reset_index(drop=True)
        self.X_svd = np.load(x_svd_path)

        if len(self.df) != self.X_svd.shape[0]:
            raise ValueError("Jumlah baris df_clustered.csv dan X_svd.npy tidak selaras!")

        # Memastikan X_svd benar-benar ternormalisasi L2 sehingga cosine similarity = dot product
        norms = np.linalg.norm(self.X_svd, axis=1)
        if not np.allclose(norms, 1.0, atol=1e-5):
            raise ValueError("Matriks X_svd belum ternormalisasi L2 = 1.0!")

        self.labels = self.df[self.best_label_col].to_numpy(dtype=int)
        self.cluster_counts = pd.Series(self.labels).value_counts().to_dict()

        if cluster_sum_path.exists():
            df_cs = pd.read_csv(cluster_sum_path)
            self.theme_map: dict[int, str] = dict(
                zip(df_cs["cluster_id"].astype(int), df_cs["theme_name"].astype(str))
            )
        else:
            self.theme_map = {int(c): f"Cluster {int(c):02d}" for c in np.unique(self.labels)}

        # Membangun indeks pencarian judul (exact trimmed & case-insensitive)
        self.df["_clean_exact_title"] = self.df["title"].apply(lambda s: " ".join(str(s).split()))
        self.df["_norm_title_key"] = self.df["title"].apply(normalize_title_key)

        self._key_to_indices: dict[str, list[int]] = {}
        for idx, key in enumerate(self.df["_norm_title_key"]):
            self._key_to_indices.setdefault(key, []).append(idx)

    def resolve_title_index(self, title: str) -> int:
        """Mencari indeks baris judul secara case-insensitive beserta penanganan judul tidak dikenal."""
        if not isinstance(title, str) or not title.strip():
            raise ValueError("Parameter `title` harus berupa string judul yang tidak kosong.")

        exact_trimmed = " ".join(title.split())
        norm_key = exact_trimmed.lower()

        matched_indices = self._key_to_indices.get(norm_key)
        if not matched_indices:
            # Memberikan saran judul terdekat agar pesan kesalahan informatif
            all_keys = list(self._key_to_indices.keys())
            substr_keys = [k for k in all_keys if norm_key in k][:3]
            close_keys = substr_keys or difflib.get_close_matches(norm_key, all_keys, n=3, cutoff=0.5)
            suggestions = [str(self.df.loc[self._key_to_indices[k][0], "title"]) for k in close_keys]
            saran_teks = f" Apakah maksud Anda: {suggestions}?" if suggestions else ""
            raise ValueError(f"Judul '{title}' tidak ditemukan di dalam katalog Netflix.{saran_teks}")

        if len(matched_indices) == 1:
            return matched_indices[0]

        # Jika terdapat duplikasi judul saat case-insensitive (mis. Movie vs TV Show), prioritaskan exact case
        exact_matches = [
            i for i in matched_indices if self.df.loc[i, "_clean_exact_title"] == exact_trimmed
        ]
        chosen_idx = exact_matches[0] if len(exact_matches) == 1 else matched_indices[0]
        chosen_row = self.df.loc[chosen_idx]
        warnings.warn(
            f"Judul '{title}' cocok dengan {len(matched_indices)} entri katalog (case-insensitive). "
            f"Menggunakan entri '{chosen_row['title']}' (show_id={chosen_row['show_id']}, type={chosen_row['type']}).",
            UserWarning,
            stacklevel=2,
        )
        return chosen_idx

    def recommend_by_index(
        self,
        query_idx: int,
        n: int = 10,
        mode: str = "cluster",
    ) -> tuple[np.ndarray, np.ndarray, str, int]:
        """Mengembalikan indeks rekomendasi, skor cosine, mode efektif, dan jumlah kandidat."""
        if mode not in {"cluster", "global"}:
            raise ValueError(f"Mode '{mode}' tidak valid. Gunakan 'cluster' atau 'global'.")
        if int(n) < 1:
            raise ValueError("Jumlah rekomendasi `n` minimal harus 1.")
        if int(n) >= len(self.df):
            raise ValueError(f"Jumlah rekomendasi `n` ({n}) melebihi ukuran katalog ({len(self.df) - 1}).")

        n = int(n)
        query_cluster = int(self.labels[query_idx])
        cluster_size = int(self.cluster_counts[query_cluster])
        effective_mode = mode

        # Fallback otomatis ke 'global' apabila ukuran cluster lebih kecil dari n + 1
        if mode == "cluster" and cluster_size < (n + 1):
            warnings.warn(
                f"Ukuran Cluster {query_cluster:02d} ({cluster_size} judul) lebih kecil dari n + 1 ({n + 1}). "
                "Beralih otomatis (fallback) ke mode='global'.",
                UserWarning,
                stacklevel=2,
            )
            effective_mode = "global"

        query_vec = self.X_svd[query_idx]

        if effective_mode == "cluster":
            candidate_idx = np.where((self.labels == query_cluster) & (np.arange(len(self.df)) != query_idx))[0]
            # X_svd sudah L2-normalized sehingga cosine similarity = dot product
            scores = self.X_svd[candidate_idx] @ query_vec
            order = np.argsort(-scores, kind="mergesort")[:n]
            return candidate_idx[order], scores[order], effective_mode, int(len(candidate_idx))

        # Mode 'global': dot product terhadap seluruh katalog kecuali diri sendiri
        all_scores = self.X_svd @ query_vec
        all_scores = all_scores.copy()
        all_scores[query_idx] = -np.inf
        top_idx = np.argsort(-all_scores, kind="mergesort")[:n]
        return top_idx, all_scores[top_idx], effective_mode, int(len(self.df) - 1)

    def recommend(self, title: str, n: int = 10, mode: str = "cluster") -> pd.DataFrame:
        """Menghasilkan Top-n rekomendasi judul Netflix berbasis kemiripan sinopsis.

        Parameter
        ---------
        title : str
            Judul film atau serial Netflix (mendukung pencarian case-insensitive).
        n : int, default=10
            Jumlah judul rekomendasi yang dikembalikan.
        mode : {'cluster', 'global'}, default='cluster'
            'cluster' membatasi pencarian hanya pada anggota cluster yang sama;
            'global' mencari pada seluruh katalog (atau menjadi fallback jika ukuran cluster < n + 1).
        """
        query_idx = self.resolve_title_index(title)
        rec_idx, rec_scores, effective_mode, candidate_pool = self.recommend_by_index(
            query_idx=query_idx,
            n=n,
            mode=mode,
        )

        rec_df = self.df.iloc[rec_idx][["show_id", "title", "type", "listed_in", "description"]].copy()
        rec_clusters = self.labels[rec_idx]
        rec_df.insert(0, "rank", np.arange(1, len(rec_idx) + 1))
        rec_df.insert(4, "cluster_id", rec_clusters)
        rec_df.insert(5, "theme_name", [self.theme_map[int(c)] for c in rec_clusters])
        rec_df["cosine_score"] = np.round(rec_scores.astype(float), 6)
        rec_df["mode_used"] = effective_mode
        rec_df["candidate_pool_size"] = candidate_pool
        return rec_df.reset_index(drop=True)


_DEFAULT_RECOMMENDER: SynopsisRecommender | None = None


def get_recommender() -> SynopsisRecommender:
    """Mengambil instance singleton `SynopsisRecommender` agar pemuatan artefak efisien."""
    global _DEFAULT_RECOMMENDER
    if _DEFAULT_RECOMMENDER is None:
        _DEFAULT_RECOMMENDER = SynopsisRecommender()
    return _DEFAULT_RECOMMENDER


def recommend(title: str, n: int = 10, mode: str = "cluster") -> pd.DataFrame:
    """Fungsi tingkat-modul untuk merekomendasikan Top-n judul Netflix berbasis sinopsis."""
    return get_recommender().recommend(title=title, n=n, mode=mode)


def evaluate_recommendation_methods(
    n_queries: int = 500,
    n: int = 10,
    seed: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mengevaluasi Random Baseline, Global Cosine, dan Cluster-Restricted Cosine dengan genre overlap.

    Mengembalikan:
    - df_summary: tabel perbandingan 3 metode
    - df_per_query: rincian skor per judul kueri (500 baris) untuk analisis mendalam
    """
    rec_engine = get_recommender()
    n_catalog = len(rec_engine.df)
    genre_sets = [parse_genre_set(val) for val in rec_engine.df["listed_in"]]

    rng_sample = np.random.default_rng(seed)
    query_indices = rng_sample.choice(n_catalog, size=n_queries, replace=False)

    # Generator terpisah ber-seed tetap untuk pemilihan kandidat Random Baseline
    rng_random = np.random.default_rng(seed)
    all_indices = np.arange(n_catalog)

    method_specs = [
        ("Random Baseline", "random"),
        ("Global Cosine", "global"),
        ("Cluster-Restricted Cosine", "cluster"),
    ]

    summary_rows = []
    per_query_records: dict[int, dict[str, object]] = {
        int(qi): {
            "query_idx": int(qi),
            "show_id": str(rec_engine.df.loc[qi, "show_id"]),
            "title": str(rec_engine.df.loc[qi, "title"]),
            "cluster_id": int(rec_engine.labels[qi]),
            "theme_name": rec_engine.theme_map[int(rec_engine.labels[qi])],
            "listed_in": str(rec_engine.df.loc[qi, "listed_in"]),
        }
        for qi in query_indices
    }

    for method_label, m_code in method_specs:
        pair_jaccards: list[float] = []
        pair_hits: list[float] = []
        pool_sizes: list[int] = []

        t_start = time.perf_counter()
        for qi in query_indices:
            qi_int = int(qi)
            if m_code == "random":
                valid_pool = all_indices[all_indices != qi_int]
                rec_idx = rng_random.choice(valid_pool, size=n, replace=False)
                pool_sz = int(len(valid_pool))
            else:
                rec_idx, _, _, pool_sz = rec_engine.recommend_by_index(
                    query_idx=qi_int,
                    n=n,
                    mode=m_code,
                )

            q_genres = genre_sets[qi_int]
            q_jacc_list: list[float] = []
            q_hit_list: list[float] = []

            for ri in rec_idx:
                r_genres = genre_sets[int(ri)]
                inter = len(q_genres & r_genres)
                union = len(q_genres | r_genres)
                j_val = (inter / union) if union > 0 else 0.0
                h_val = 1.0 if inter >= 1 else 0.0
                pair_jaccards.append(j_val)
                pair_hits.append(h_val)
                q_jacc_list.append(j_val)
                q_hit_list.append(h_val)

            pool_sizes.append(pool_sz)
            per_query_records[qi_int][f"jaccard_{m_code}"] = float(np.mean(q_jacc_list))
            per_query_records[qi_int][f"hit_pct_{m_code}"] = float(np.mean(q_hit_list) * 100.0)

        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        avg_pool = float(np.mean(pool_sizes))
        full_pool = float(n_catalog - 1)

        summary_rows.append({
            "method": method_label,
            "n_queries": int(n_queries),
            "top_n": int(n),
            "seed": int(seed),
            "mean_jaccard": float(np.mean(pair_jaccards)),
            "shared_genre_pct": float(np.mean(pair_hits) * 100.0),
            "avg_candidate_pool": round(avg_pool, 2),
            "search_reduction_pct": round((1.0 - avg_pool / full_pool) * 100.0, 2),
            "eval_time_ms": round(elapsed_ms, 2),
        })

    return pd.DataFrame(summary_rows), pd.DataFrame(list(per_query_records.values()))
