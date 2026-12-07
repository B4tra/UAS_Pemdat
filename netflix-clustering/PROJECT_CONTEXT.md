# PROJECT CONTEXT

## PROJECT
- Title: "Klasterisasi Judul Netflix Berbasis Sinopsis untuk Dasar Sistem Rekomendasi Konten"
- Dataset: Kaggle "Netflix Movies and TV Shows" (`netflix_titles.csv`, about 8,807 rows, 12 columns), located in `data/raw/netflix_titles.csv`.
- Task type: unsupervised clustering on the `description` column ONLY.
- Methodology: CRISP-DM.
- Text representation: TF-IDF, then TruncatedSVD + L2 normalization.
- Compare exactly 3 algorithms: K-Means, Agglomerative Clustering, Gaussian Mixture Model. Same data, same k, `random_state=42`.
- Recommendation basis: cosine similarity restricted to the same cluster. Evaluated by genre overlap using `listed_in`. Genre is NEVER a model feature.
- Web demo: Streamlit, local only. Pages: (1) dataset summary + EDA, (2) algorithm comparison table.
- Deliverables: Python code (notebooks + `app.py`), a PPTX (15-minute presentation), and the web project folder.

## CONVENTIONS (apply to every future task)
- Language: code comments, notebook markdown, chart labels, and Streamlit text are in Bahasa Indonesia; technical terms stay in English (e.g. TF-IDF, cluster, Silhouette Score).
- Print intermediate values (shapes, counts, parameters, scores) so each step is visible.
- Use `random_state=42` everywhere. No hard-coded absolute paths (always use relative paths from the `netflix-clustering/` project root).
- Every third-party library must be recorded in `docs/LIBRARY_LOG.md` (name, version, purpose, stage).
- Do not add algorithms, features, or pages beyond the agreed scope. If something is ambiguous, stop and ask.

## AGREED ENVIRONMENT & SETUP
- OS: Windows (PowerShell)
- Python runtime: Python 3.11 (`python -m venv venv` from device `PATH`)
- Virtual environment: `venv/` in project root (`.\venv\Scripts\Activate.ps1`)
- Jupyter kernel: `netflix-clustering` (`Python 3.11 (netflix-clustering)`, installed with `--sys-prefix` inside `venv/`)
- Dependency pinning: Direct project libraries are pinned with exact `==X.Y.Z` versions in `requirements.txt` and logged 1-to-1 in `docs/LIBRARY_LOG.md`.
