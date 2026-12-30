# Codebase — Deep Learning Final Exam (UAS)

Repository for the three **Fashion Catalog Deep Learning** tasks by **Cheyza Amanda Syafira** (`101032300081`) and **Monica Febyana** (`101032330068`).

- **Deadline:** Saturday, 9 January 2027 at 23:59 WIB (UTC+7)
- **Dataset Versions:** `DL1 v2` (`4.84 GB`), `DL2 v2` (`103.32 MB`), `DL3 original` (`329.71 MB`) — total `5.27 GB`
- **Global Random Seed:** `SEED = 42`

---

## Team Role Split / Pembagian Kerja

| Member | NIM | Assigned Scope |
| --- | --- | --- |
| **Monica Febyana** | `101032330068` | **Task 1 (DL1 — 100%)** catalog attribute classification (`atribut.csv`) + **Task 2 (DL2 — Model Training)** dual-encoder / multimodal training & embedding export + PR reviewer for Cheyza |
| **Cheyza Amanda Syafira** | `101032300081` | **Task 3 (DL3 — 100%)** next-basket recommendation (`rekomendasi.csv`) + **Task 2 (DL2 — Data, Evaluation, Top-10 Retrieval & Error Analysis)** (`pencarian.csv`) + reproducibility pipeline & `laporan.pdf` compilation + PR reviewer for Monica |

---

## Primary Evaluation Metrics (Locked Before Model Comparisons)

| Task | Primary Metric | Companion Metrics |
| --- | --- | --- |
| **Task 1 (DL1)** | *Macro F1* per attribute *(recommended; to be confirmed by Monica)* | Per-attribute accuracy, confusion pairs |
| **Task 2 (DL2)** | **`NDCG@10`** (binary relevance, `IDCG@10` on `min(|rel|, 10)`) | `MRR@10`, `Recall@10`, `HitRate@10`, buckets (`rel==2`, `3..9`, `>=10`) |
| **Task 3 (DL3)** | **`NDCG@12`** (binary relevance, `IDCG@12` on `min(|targets|, 12)`) | `Recall@12`, `HitRate@12`, split (`1` vs. `>1` prior orders), repeat vs. novel |

---

## DL2 Embedding Handoff Contract (Monica → Cheyza)

After training DL2 models, Monica exports **`.npz`** archives (without pickle) matching this exact contract so `code/dl2/retrieval.py` can score validation and generate `pencarian.csv` directly on CPU:

| File | Required Keys | Shape / Dtype |
| --- | --- | --- |
| `gallery_<split>_embs.npz` | `product_ids`, `embeddings` | `product_ids`: `(N,)` str; `embeddings`: `(N, D)` float32 |
| `query_<split>_embs.npz` | `query_ids`, `embeddings` | `query_ids`: `(Q,)` str; `embeddings`: `(Q, D)` float32 |

*(At prediction time, **only** query text embeddings and gallery image embeddings are used — never `deskripsi_train.csv` or ground-truth relevance lists.)*

---

## Expected External Data Layout (Do NOT Commit to GitHub)

Place the three extracted dataset folders **side by side** outside this repository (and leave `DL1_Mahasiswa/gambar/*.zip` compressed):

```text
<DATA_DIR>/
├── DL1_Mahasiswa/        # v2 — 150 numbered ZIPs (1,000 JPEGs each, 512x512)
├── DL2_Mahasiswa/        # v2 — kueri_*.csv, galeri_*.csv, relevansi_*.parquet, deskripsi_train.csv
├── DL3_Mahasiswa/        # original — train/part-00..19.parquet, pelanggan.parquet, riwayat_tambahan_test.parquet
└── cache_dl3/            # Auto-generated local cache (product_vocab, val_histories, val_targets, eda_summary.json)
```

---

## Repository Structure

```text
UAS-Deep-Learning/
├── laporan.pdf                 # Final combined report (max 18 pages) — added at finalization
├── atribut.csv                 # DL1 test predictions (15,000 rows)
├── pencarian.csv               # DL2 test predictions (250,000 rows, ranks 1-10)
├── rekomendasi.csv             # DL3 test predictions (480,000 rows, ranks 1-12)
├── kontribusi.md               # Individual contributions, merged PR links & AI tools disclosure
└── code/
    ├── README.md               # This file (versions, paths, seeds, handoff contract, CLI commands)
    ├── requirements.txt        # Python dependencies
    ├── dl1/                    # Monica — Task 1 (catalog attribute classification)
    ├── dl2/
    │   ├── data_loader.py      # Cheyza — Batched PyArrow loaders & validation EDA
    │   ├── metrics.py          # Cheyza — NDCG@10 / MRR@10 / Recall@10 & CSV writer
    │   └── retrieval.py        # Cheyza — Batched CPU cosine-similarity top-10 retrieval
    └── dl3/
        ├── etl.py              # Cheyza — Low-RAM DuckDB/PyArrow ETL & integrity checks
        └── metrics.py          # Cheyza — NDCG@12 / Recall@12 / HitRate@12 & CSV writer
```

---

## PR #1 Verification & ETL Commands

```bash
# Unit self-tests (deterministic metric math, CSV validator, retrieval engine)
python code/dl3/metrics.py --self-test
python code/dl2/metrics.py --self-test
python code/dl2/retrieval.py --self-test

# DL2 validation EDA & gallery disjointness verification
python code/dl2/data_loader.py --data-dir <DATA_DIR>

# DL3 low-RAM DuckDB/PyArrow ETL (train/validation ONLY — never reads November test history)
python code/dl3/etl.py --data-dir <DATA_DIR>

# DL3 POST-FREEZE ONLY (adds riwayat_tambahan_test.parquet for Dec 1, 2025 test inference)
python code/dl3/etl.py --data-dir <DATA_DIR> --build-test-context

# DL2 validation scoring & test CSV export from Monica's exported .npz embeddings
python code/dl2/retrieval.py --data-dir <DATA_DIR> --query-embs <q_val.npz> --gallery-embs <g_val.npz> --evaluate-val
python code/dl2/retrieval.py --data-dir <DATA_DIR> --query-embs <q_test.npz> --gallery-embs <g_test.npz> --predict-test --out pencarian.csv
```

---

## Package Versions (Environment Reference)

Tested locally on Python `3.11.9` (CPU, Windows):
- `torch`: `2.16.0+cpu`
- `pyarrow`: `27.0.0`
- `duckdb`: `2.0.1`
- `pandas`: `3.0.5`
- `numpy`: `2.4.6`
- `scikit-learn`: `1.9.0`
- `scipy`: `1.17.1`
- `matplotlib`: `3.11.1`
- `tqdm`: `4.69.1`
- `Pillow`: `12.3.0`

Install dependencies:
```bash
pip install -r code/requirements.txt
```

*(GPU training environment details for DL1 & DL2 will be added here by Monica once training runs complete.)*

---

## Saved Weights & Files Over 100 MB

| Task | Artifact | Size | Download Link / Notes |
| --- | --- | --- | --- |
| DL1 | Best attribute classifier checkpoint | TBD | *To be linked (Google Drive / Hugging Face) by Monica* |
| DL2 | Best multimodal retrieval checkpoint & gallery embeddings | TBD | *To be linked by Monica* |
| DL3 | Best next-basket neural recommender checkpoint | TBD | *To be committed (<100 MB) or linked by Cheyza* |

---

## One-Command Reproduction

> **Placeholder — will be finalized once DL1, DL2, and DL3 pipelines are merged:**
> ```bash
> python code/reproduce_all.py --data-dir <PATH_TO_UAS_DL_DATA>
> ```

---

## Format Verification

Run each official checker from inside its dataset folder:
```bash
python <DATA_DIR>/DL1_Mahasiswa/periksa.py <REPO_DIR>/atribut.csv
python <DATA_DIR>/DL2_Mahasiswa/periksa.py <REPO_DIR>/pencarian.csv
python <DATA_DIR>/DL3_Mahasiswa/periksa.py <REPO_DIR>/rekomendasi.csv
```
