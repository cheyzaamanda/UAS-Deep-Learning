"""Fast batched CPU cosine-similarity top-10 retrieval engine for DL2.

Embedding Handoff Contract (Monica -> Cheyza):
  - Gallery file (`gallery_<split>_embs.npz`):
      * `product_ids`: shape (N,), string array of product_id values
      * `embeddings`:  shape (N, D), float32 array of image embeddings
  - Query file (`query_<split>_embs.npz`):
      * `query_ids`:   shape (Q,), string array of query_id values
      * `embeddings`:  shape (Q, D), float32 array of query text embeddings

At prediction time, ONLY query text embeddings and gallery image embeddings are used.

Usage:
    python code/dl2/retrieval.py --self-test
    python code/dl2/retrieval.py --data-dir <UAS_DL_Data> --query-embs <q.npz> --gallery-embs <g.npz> --evaluate-val
    python code/dl2/retrieval.py --data-dir <UAS_DL_Data> --query-embs <q.npz> --gallery-embs <g.npz> --predict-test --out pencarian.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dl2.data_loader import load_gallery, load_relevance_dict
from dl2.metrics import evaluate_dl2_predictions, write_pencarian_csv


def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    mat = np.asarray(mat, dtype=np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0).astype(np.float32)
    return mat / safe_norms


def load_embs_npz(path: Path, id_key: str) -> Tuple[np.ndarray, np.ndarray]:
    """Load embeddings handoff archive (.npz) and validate shape/dtype."""
    data = np.load(path, allow_pickle=False)
    if id_key not in data or "embeddings" not in data:
        raise ValueError(f"{path}: expected keys [{id_key!r}, 'embeddings'], found {list(data.keys())}")
    ids = np.asarray(data[id_key]).astype(str)
    embs = np.asarray(data["embeddings"], dtype=np.float32)
    if embs.ndim != 2 or len(ids) != embs.shape[0]:
        raise ValueError(f"{path}: shape mismatch ids={ids.shape}, embeddings={embs.shape}")
    if len(set(ids.tolist())) != len(ids):
        raise ValueError(f"{path}: duplicate IDs detected in {id_key!r}")
    return ids, embs


def retrieve_top_k(
    query_ids: np.ndarray,
    query_embs: np.ndarray,
    gallery_ids: np.ndarray,
    gallery_embs: np.ndarray,
    k: int = 10,
    batch_size: int = 1024,
) -> Dict[str, List[str]]:
    """Return top-k distinct gallery product_ids per query sorted by cosine similarity."""
    if query_embs.shape[1] != gallery_embs.shape[1]:
        raise ValueError(
            f"Embedding dim mismatch: query D={query_embs.shape[1]} vs gallery D={gallery_embs.shape[1]}"
        )
    if gallery_embs.shape[0] < k:
        raise ValueError(f"Gallery size {gallery_embs.shape[0]} < requested k={k}")

    q_norm = _l2_normalize(query_embs)
    g_norm_t = _l2_normalize(gallery_embs).T  # (D, N)
    gallery_list = gallery_ids.tolist()

    preds: Dict[str, List[str]] = {}
    n_queries = q_norm.shape[0]
    for start in range(0, n_queries, batch_size):
        end = min(start + batch_size, n_queries)
        sims = q_norm[start:end] @ g_norm_t  # (B, N)
        top_part = np.argpartition(-sims, kth=k - 1, axis=1)[:, :k]
        row_arange = np.arange(end - start)[:, None]
        part_scores = sims[row_arange, top_part]
        order = np.argsort(-part_scores, axis=1)
        top_idx = top_part[row_arange, order]
        for i, qid in enumerate(query_ids[start:end]):
            preds[str(qid)] = [gallery_list[j] for j in top_idx[i]]
    return preds


def run_self_test() -> int:
    """Verify exact top-10 recovery, zero-norm safety, and uniqueness on synthetic data."""
    rng = np.random.default_rng(42)
    n_gal, dim, n_q = 200, 64, 15
    gallery_ids = np.array([f"P{i:05d}" for i in range(n_gal)])
    gallery_embs = rng.standard_normal((n_gal, dim)).astype(np.float32)

    query_ids = np.array([f"Q{i:05d}" for i in range(n_q)])
    chosen = rng.choice(n_gal, size=n_q, replace=False)
    query_embs = gallery_embs[chosen].copy()
    # Inject a zero-norm query row to verify safe normalization
    query_embs[-1] = 0.0

    preds = retrieve_top_k(query_ids, query_embs, gallery_ids, gallery_embs, k=10, batch_size=4)
    assert len(preds) == n_q
    for i in range(n_q - 1):
        top10 = preds[str(query_ids[i])]
        assert len(top10) == 10 and len(set(top10)) == 10
        assert top10[0] == str(gallery_ids[chosen[i]]), f"Expected exact match at rank 1 for Q{i}"
    # Zero-norm query still returns 10 distinct valid IDs with no NaN
    last_top10 = preds[str(query_ids[-1])]
    assert len(last_top10) == 10 and len(set(last_top10)) == 10

    print("DL2 RETRIEVAL SELF-TEST PASSED")
    print(f"  Exact rank-1 recovery: {n_q - 1}/{n_q - 1} non-zero queries | zero-norm safe: True")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="DL2 CPU top-10 retrieval engine.")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--data-dir", type=Path, help="Parent folder containing DL2_Mahasiswa/")
    parser.add_argument("--query-embs", type=Path, help="Path to query_<split>_embs.npz")
    parser.add_argument("--gallery-embs", type=Path, help="Path to gallery_<split>_embs.npz")
    parser.add_argument("--evaluate-val", action="store_true", help="Score validation predictions.")
    parser.add_argument("--predict-test", action="store_true", help="Write test pencarian.csv.")
    parser.add_argument("--out", type=Path, default=Path("pencarian.csv"), help="Output CSV path.")
    parser.add_argument("--batch-size", type=int, default=1024)
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()
    if not (args.data_dir and args.query_embs and args.gallery_embs):
        parser.error("--data-dir, --query-embs, and --gallery-embs are required unless --self-test is used.")

    q_ids, q_embs = load_embs_npz(args.query_embs, "query_ids")
    g_ids, g_embs = load_embs_npz(args.gallery_embs, "product_ids")
    preds = retrieve_top_k(q_ids, q_embs, g_ids, g_embs, k=10, batch_size=args.batch_size)

    if args.evaluate_val:
        gal_val = set(load_gallery(args.data_dir, "validation", verify_splits=True)["product_id"])
        if set(g_ids.tolist()) != gal_val:
            raise ValueError("Gallery embeddings do not match galeri_validation.csv exactly!")
        rel = load_relevance_dict(args.data_dir, "validation")
        metrics = evaluate_dl2_predictions(preds, rel, k=10)
        print(json.dumps(metrics, indent=2))

    if args.predict_test:
        dl2_dir = args.data_dir if args.data_dir.name == "DL2_Mahasiswa" else args.data_dir / "DL2_Mahasiswa"
        gal_test = set(load_gallery(args.data_dir, "test", verify_splits=True)["product_id"])
        if set(g_ids.tolist()) != gal_test:
            raise ValueError("Gallery embeddings do not match galeri_test.csv / kandidat_test.csv!")
        nrows = write_pencarian_csv(
            preds_by_query=preds,
            template_path=dl2_dir / "template_pencarian.csv",
            candidate_set=gal_test,
            out_path=args.out,
            k=10,
        )
        print(f"Wrote {args.out} ({nrows:,} rows)")

    return 0


if __name__ == "__main__":
    sys.exit(main())
