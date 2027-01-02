from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Set, Tuple

import numpy as np
import pandas as pd

NEG_CLAUSE_STRICT_RE = re.compile(
    r"jangan|jgn|bukan|lewati|hindari|skip|kecuali|nggak usah|gak usah|ga usah|gk usah|tidak usah|gausah|tak usah",
    re.I,
)
OR_RE = re.compile(r"\batau\b", re.I)
POCKET_RE = re.compile(r"\b(?:saku|kantong|bersaku)\b", re.I)
SLEEVE_RE = re.compile(r"\b(?:lengan|tangan|berlengan|sleeve|pdk|pjg)\b", re.I)
HARD_COLOR_RE = re.compile(
    r"\b(?:item|biru|blue|navy|dongker|hijau|green|zaitun|olive|toska|turquoise)\b",
    re.I,
)

_DISCOUNTS_CACHE: Dict[int, List[float]] = {}


def _discounts(k: int) -> List[float]:
    if k not in _DISCOUNTS_CACHE:
        _DISCOUNTS_CACHE[k] = [1.0 / math.log2(rank + 1) for rank in range(1, k + 1)]
    return _DISCOUNTS_CACHE[k]


def _idcg(n_rel: int, k: int) -> float:
    m = min(n_rel, k)
    if m <= 0:
        return 0.0
    return sum(_discounts(k)[:m])


def ndcg_at_k(ranked_ids: Sequence[str], relevant_set: Set[str], k: int = 10) -> float:
    if not relevant_set:
        return 0.0
    disc = _discounts(k)
    seen: Set[str] = set()
    dcg = 0.0
    for idx, pid in enumerate(ranked_ids[:k]):
        if pid in relevant_set and pid not in seen:
            dcg += disc[idx]
            seen.add(pid)
    return dcg / _idcg(len(relevant_set), k)


def mrr_at_k(ranked_ids: Sequence[str], relevant_set: Set[str], k: int = 10) -> float:
    for idx, pid in enumerate(ranked_ids[:k], start=1):
        if pid in relevant_set:
            return 1.0 / idx
    return 0.0


def recall_at_k(ranked_ids: Sequence[str], relevant_set: Set[str], k: int = 10) -> float:
    if not relevant_set:
        return 0.0
    return len(set(ranked_ids[:k]) & relevant_set) / len(relevant_set)


def hit_rate_at_k(ranked_ids: Sequence[str], relevant_set: Set[str], k: int = 10) -> float:
    return 1.0 if (set(ranked_ids[:k]) & relevant_set) else 0.0


def _aggregate(
    qids: Iterable[str],
    preds_by_query: Mapping[str, Sequence[str]],
    rel_by_query: Mapping[str, Set[str]],
    k: int,
) -> Dict[str, float]:
    n = 0
    s_ndcg = s_mrr = s_rec = s_hit = 0.0
    for qid in qids:
        rel = rel_by_query[qid]
        pred = preds_by_query[qid]
        s_ndcg += ndcg_at_k(pred, rel, k)
        s_mrr += mrr_at_k(pred, rel, k)
        s_rec += recall_at_k(pred, rel, k)
        s_hit += hit_rate_at_k(pred, rel, k)
        n += 1
    if n == 0:
        return {
            f"ndcg@{k}": 0.0,
            f"mrr@{k}": 0.0,
            f"recall@{k}": 0.0,
            f"hit_rate@{k}": 0.0,
            "n_queries": 0,
        }
    return {
        f"ndcg@{k}": round(s_ndcg / n, 6),
        f"mrr@{k}": round(s_mrr / n, 6),
        f"recall@{k}": round(s_rec / n, 6),
        f"hit_rate@{k}": round(s_hit / n, 6),
        "n_queries": int(n),
    }


def evaluate_predictions_with_slices(
    preds_by_query: Mapping[str, Sequence[str]],
    rel_by_query: Mapping[str, Set[str]],
    queries_df: pd.DataFrame | None = None,
    k: int = 10,
) -> Dict[str, Dict[str, float]]:
    """Evaluasi overall, bucket jumlah relevan (sesuai Cheyza), plus slice linguistik DL2."""
    all_ids = list(rel_by_query.keys())
    results: Dict[str, Dict[str, float]] = {
        "overall": _aggregate(all_ids, preds_by_query, rel_by_query, k),
        "rel_eq_2": _aggregate([q for q in all_ids if len(rel_by_query[q]) == 2], preds_by_query, rel_by_query, k),
        "rel_3_to_9": _aggregate([q for q in all_ids if 3 <= len(rel_by_query[q]) <= 9], preds_by_query, rel_by_query, k),
        "rel_ge_10": _aggregate([q for q in all_ids if len(rel_by_query[q]) >= 10], preds_by_query, rel_by_query, k),
    }
    if queries_df is not None:
        texts = queries_df["text"].astype(str)
        qids = queries_df["query_id"].astype(str).tolist()
        is_neg = texts.str.contains(NEG_CLAUSE_STRICT_RE).tolist()
        is_or = texts.str.contains(OR_RE).tolist()
        has_pocket = texts.str.contains(POCKET_RE).tolist()
        has_sleeve = texts.str.contains(SLEEVE_RE).tolist()
        has_hard_col = texts.str.contains(HARD_COLOR_RE).tolist()

        slice_map = {
            "slice_neg_clause": [q for q, f in zip(qids, is_neg) if f and q in rel_by_query],
            "slice_no_neg_clause": [q for q, f in zip(qids, is_neg) if not f and q in rel_by_query],
            "slice_has_or": [q for q, f in zip(qids, is_or) if f and q in rel_by_query],
            "slice_no_or": [q for q, f in zip(qids, is_or) if not f and q in rel_by_query],
            "slice_mentions_pocket": [q for q, f in zip(qids, has_pocket) if f and q in rel_by_query],
            "slice_mentions_sleeve": [q for q, f in zip(qids, has_sleeve) if f and q in rel_by_query],
            "slice_hard_color_terms": [q for q, f in zip(qids, has_hard_col) if f and q in rel_by_query],
        }
        for s_name, s_ids in slice_map.items():
            results[s_name] = _aggregate(s_ids, preds_by_query, rel_by_query, k)
    return results


def _l2_normalize_np(mat: np.ndarray) -> np.ndarray:
    mat = np.asarray(mat, dtype=np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0).astype(np.float32)
    return mat / safe_norms


def load_embs_npz(path: str | Path, id_key: str) -> Tuple[np.ndarray, np.ndarray]:
    data = np.load(path, allow_pickle=False)
    if id_key not in data or "embeddings" not in data:
        raise ValueError(f"{path}: kunci wajib [{id_key!r}, 'embeddings'], ditemukan {list(data.keys())}")
    ids = np.asarray(data[id_key]).astype(str)
    embs = np.asarray(data["embeddings"], dtype=np.float32)
    if embs.ndim != 2 or len(ids) != embs.shape[0]:
        raise ValueError(f"{path}: shape mismatch ids={ids.shape}, embeddings={embs.shape}")
    if len(set(ids.tolist())) != len(ids):
        raise ValueError(f"{path}: ID duplikat ditemukan di {id_key!r}")
    return ids, embs


def retrieve_top_k_np(
    query_ids: Sequence[str] | np.ndarray,
    query_embs: np.ndarray,
    gallery_ids: Sequence[str] | np.ndarray,
    gallery_embs: np.ndarray,
    k: int = 10,
    batch_size: int = 1024,
) -> Dict[str, List[str]]:
    q_norm = _l2_normalize_np(query_embs)
    g_norm_t = _l2_normalize_np(gallery_embs).T
    gallery_list = [str(x) for x in gallery_ids]
    q_list = [str(x) for x in query_ids]

    preds: Dict[str, List[str]] = {}
    for start in range(0, len(q_list), batch_size):
        end = min(start + batch_size, len(q_list))
        sims = q_norm[start:end] @ g_norm_t
        top_part = np.argpartition(-sims, kth=k - 1, axis=1)[:, :k]
        row_arange = np.arange(end - start)[:, None]
        part_scores = sims[row_arange, top_part]
        order = np.argsort(-part_scores, axis=1)
        top_idx = top_part[row_arange, order]
        for i, qid in enumerate(q_list[start:end]):
            preds[qid] = [gallery_list[j] for j in top_idx[i]]
    return preds


def write_pencarian_csv(
    preds_by_query: Mapping[str, Sequence[str]],
    template_path: str | Path,
    candidate_set: Set[str],
    out_path: str | Path,
    k: int = 10,
) -> int:
    template_path = Path(template_path)
    out_path = Path(out_path)
    with template_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if header != ["query_id", "rank", "product_id"]:
            raise ValueError(f"Header template tidak sesuai: {header}")
        template_rows = list(reader)

    expected_queries = {row[0] for row in template_rows}
    if len(template_rows) != len(expected_queries) * k:
        raise ValueError(f"Baris template {len(template_rows)} != {len(expected_queries)} * {k}")

    for qid in expected_queries:
        if qid not in preds_by_query:
            raise ValueError(f"Prediksi query_id={qid} hilang")
        items = list(preds_by_query[qid])
        if len(items) != k:
            raise ValueError(f"query_id={qid}: wajib {k} item, dapat {len(items)}")
        if len(set(items)) != k:
            raise ValueError(f"query_id={qid}: duplikat product_id dalam top-{k}")
        invalid = [pid for pid in items if pid not in candidate_set]
        if invalid:
            raise ValueError(f"query_id={qid}: product_id tidak sah {invalid[:3]}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["query_id", "rank", "product_id"])
        for qid, rank_str, _ in template_rows:
            rank = int(rank_str)
            if not (1 <= rank <= k):
                raise ValueError(f"Rank tidak sah {rank} untuk {qid}")
            writer.writerow([qid, rank, preds_by_query[qid][rank - 1]])
    return len(template_rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluasi slice DL2 & generator pencarian.csv")
    parser.add_argument("--dl2-dir", type=Path, required=True)
    parser.add_argument("--query-embs", type=Path, required=True)
    parser.add_argument("--gallery-embs", type=Path, required=True)
    parser.add_argument("--evaluate-val", action="store_true")
    parser.add_argument("--predict-test", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("pencarian.csv"))
    parser.add_argument("--save-json", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=1024)
    args = parser.parse_args()

    dl2_dir = args.dl2_dir if args.dl2_dir.name == "DL2_Mahasiswa" else args.dl2_dir / "DL2_Mahasiswa"
    q_ids, q_embs = load_embs_npz(args.query_embs, "query_ids")
    g_ids, g_embs = load_embs_npz(args.gallery_embs, "product_ids")
    preds = retrieve_top_k_np(q_ids, q_embs, g_ids, g_embs, k=10, batch_size=args.batch_size)

    if args.evaluate_val:
        gal_val = set(pd.read_csv(dl2_dir / "galeri_validation.csv", usecols=["product_id"], dtype=str)["product_id"])
        if set(g_ids.tolist()) != gal_val:
            raise ValueError("Gallery embeddings tidak cocok persis dengan galeri_validation.csv!")
        q_df = pd.read_csv(dl2_dir / "kueri_validation.csv", dtype=str, keep_default_na=False)
        rel_df = pd.read_parquet(dl2_dir / "relevansi_validation.parquet")
        rel = {str(q): set(pids) for q, pids in zip(rel_df["query_id"], rel_df["product_ids"])}
        metrics = evaluate_predictions_with_slices(preds, rel, queries_df=q_df, k=10)
        print(json.dumps(metrics, indent=2))
        if args.save_json:
            args.save_json.parent.mkdir(parents=True, exist_ok=True)
            args.save_json.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    if args.predict_test:
        gal_test = set(pd.read_csv(dl2_dir / "kandidat_test.csv", usecols=["product_id"], dtype=str)["product_id"])
        if set(g_ids.tolist()) != gal_test:
            raise ValueError("Gallery embeddings tidak cocok persis dengan kandidat_test.csv!")
        n_rows = write_pencarian_csv(
            preds_by_query=preds,
            template_path=dl2_dir / "template_pencarian.csv",
            candidate_set=gal_test,
            out_path=args.out,
            k=10,
        )
        print(f"Tersimpan {args.out} ({n_rows:,} baris)")
    return 0


if __name__ == "__main__":
    sys.exit(main())