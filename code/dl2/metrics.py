"""Deterministic evaluation metrics and submission writer for DL2 (Product Search).

Primary metric (selected before model comparison): NDCG@10 (binary relevance).
Companion metrics: MRR@10, Recall@10, HitRate@10, plus relevance-size buckets
(rel == 2, 3 <= rel <= 9, rel >= 10).

Usage:
    python code/dl2/metrics.py --self-test
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
import tempfile
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Set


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
    """Compute binary-relevance NDCG@k for one query."""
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
    """Compute Reciprocal Rank@k (1 / rank of first relevant hit, else 0)."""
    for idx, pid in enumerate(ranked_ids[:k], start=1):
        if pid in relevant_set:
            return 1.0 / idx
    return 0.0


def recall_at_k(ranked_ids: Sequence[str], relevant_set: Set[str], k: int = 10) -> float:
    """Compute Recall@k (fraction of relevant items found in top-k)."""
    if not relevant_set:
        return 0.0
    return len(set(ranked_ids[:k]) & relevant_set) / len(relevant_set)


def hit_rate_at_k(ranked_ids: Sequence[str], relevant_set: Set[str], k: int = 10) -> float:
    """Return 1.0 if at least one relevant item appears in top-k."""
    return 1.0 if (set(ranked_ids[:k]) & relevant_set) else 0.0


def _aggregate(
    qids: Iterable[str],
    preds_by_query: Mapping[str, Sequence[str]],
    rel_by_query: Mapping[str, Set[str]],
    k: int,
) -> Dict[str, float]:
    n = 0
    s_ndcg = 0.0
    s_mrr = 0.0
    s_rec = 0.0
    s_hit = 0.0
    for qid in qids:
        rel = rel_by_query[qid]
        pred = preds_by_query[qid]
        s_ndcg += ndcg_at_k(pred, rel, k)
        s_mrr += mrr_at_k(pred, rel, k)
        s_rec += recall_at_k(pred, rel, k)
        s_hit += hit_rate_at_k(pred, rel, k)
        n += 1
    if n == 0:
        return {f"ndcg@{k}": 0.0, f"mrr@{k}": 0.0, f"recall@{k}": 0.0, f"hit_rate@{k}": 0.0, "n_queries": 0}
    return {
        f"ndcg@{k}": s_ndcg / n,
        f"mrr@{k}": s_mrr / n,
        f"recall@{k}": s_rec / n,
        f"hit_rate@{k}": s_hit / n,
        "n_queries": n,
    }


def evaluate_dl2_predictions(
    preds_by_query: Mapping[str, Sequence[str]],
    rel_by_query: Mapping[str, Set[str]],
    k: int = 10,
) -> Dict[str, Dict[str, float]]:
    """Evaluate DL2 rankings overall and by relevance-set size bucket."""
    missing = set(rel_by_query) - set(preds_by_query)
    if missing:
        raise ValueError(f"Missing predictions for {len(missing)} queries (e.g. {sorted(missing)[:5]})")

    all_ids = list(rel_by_query.keys())
    eq2_ids = [qid for qid in all_ids if len(rel_by_query[qid]) == 2]
    mid_ids = [qid for qid in all_ids if 3 <= len(rel_by_query[qid]) <= 9]
    ge10_ids = [qid for qid in all_ids if len(rel_by_query[qid]) >= 10]

    return {
        "overall": _aggregate(all_ids, preds_by_query, rel_by_query, k),
        "rel_eq_2": _aggregate(eq2_ids, preds_by_query, rel_by_query, k),
        "rel_3_to_9": _aggregate(mid_ids, preds_by_query, rel_by_query, k),
        "rel_ge_10": _aggregate(ge10_ids, preds_by_query, rel_by_query, k),
    }


def write_pencarian_csv(
    preds_by_query: Mapping[str, Sequence[str]],
    template_path: Path,
    candidate_set: Set[str],
    out_path: Path,
    k: int = 10,
) -> int:
    """Write pencarian.csv in template order with strict format validation."""
    template_path = Path(template_path)
    out_path = Path(out_path)

    with template_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if header != ["query_id", "rank", "product_id"]:
            raise ValueError(f"Unexpected template header: {header}")
        template_rows = list(reader)

    expected_queries = {row[0] for row in template_rows}
    if len(template_rows) != len(expected_queries) * k:
        raise ValueError(
            f"Template row count {len(template_rows)} != {len(expected_queries)} * {k}"
        )

    for qid in expected_queries:
        if qid not in preds_by_query:
            raise ValueError(f"Missing prediction list for query_id={qid}")
        items = list(preds_by_query[qid])
        if len(items) != k:
            raise ValueError(f"query_id={qid}: expected {k} items, got {len(items)}")
        if len(set(items)) != k:
            raise ValueError(f"query_id={qid}: duplicate product_id in ranking")
        invalid = [pid for pid in items if pid not in candidate_set]
        if invalid:
            raise ValueError(f"query_id={qid}: invalid candidate IDs {invalid[:3]}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["query_id", "rank", "product_id"])
        for qid, rank_str, _ in template_rows:
            rank = int(rank_str)
            if not (1 <= rank <= k):
                raise ValueError(f"Invalid rank {rank} for query_id={qid}")
            writer.writerow([qid, rank, preds_by_query[qid][rank - 1]])

    return len(template_rows)


def run_self_test() -> int:
    """Verify NDCG@10 math (2 relevant items, rank 1->10 drop) and CSV validator."""
    rel2 = {"P1", "P2"}
    idcg2 = 1.0 + 1.0 / math.log2(3)

    s_both = ndcg_at_k(["P1", "P2"] + [f"N{i}" for i in range(8)], rel2, k=10)
    s_rank1 = ndcg_at_k(["P1"] + [f"N{i}" for i in range(9)], rel2, k=10)
    s_rank10 = ndcg_at_k([f"N{i}" for i in range(9)] + ["P1"], rel2, k=10)

    exp_rank1 = 1.0 / idcg2
    exp_rank10 = (1.0 / math.log2(11)) / idcg2
    drop_pct = (1.0 - s_rank10 / s_rank1) * 100.0

    assert math.isclose(s_both, 1.0, rel_tol=1e-9)
    assert math.isclose(s_rank1, exp_rank1, rel_tol=1e-9)
    assert math.isclose(s_rank10, exp_rank10, rel_tol=1e-9)

    # CSV validator checks
    valid_cands = {f"P{i}" for i in range(1, 15)}
    with tempfile.TemporaryDirectory() as tmp:
        tpl = Path(tmp) / "template.csv"
        out = Path(tmp) / "pencarian.csv"
        with tpl.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["query_id", "rank", "product_id"])
            for r in range(1, 11):
                w.writerow(["Q00001", r, ""])

        good = {"Q00001": [f"P{i}" for i in range(1, 11)]}
        assert write_pencarian_csv(good, tpl, valid_cands, out, k=10) == 10

        bad_dup = {"Q00001": ["P1", "P1"] + [f"P{i}" for i in range(3, 11)]}
        try:
            write_pencarian_csv(bad_dup, tpl, valid_cands, out, k=10)
            raise AssertionError("Expected ValueError on duplicate product_id")
        except ValueError:
            pass

        bad_cand = {"Q00001": ["P999"] + [f"P{i}" for i in range(2, 11)]}
        try:
            write_pencarian_csv(bad_cand, tpl, valid_cands, out, k=10)
            raise AssertionError("Expected ValueError on invalid product_id")
        except ValueError:
            pass

    print("DL2 METRICS SELF-TEST PASSED")
    print(f"  2 rel at ranks [1, 2] -> NDCG@10 = {s_both:.5f} (perfect)")
    print(f"  1 of 2 at rank [1]    -> NDCG@10 = {s_rank1:.5f} (MRR@10 = 1.00000)")
    print(f"  1 of 2 at rank [10]   -> NDCG@10 = {s_rank10:.5f} (MRR@10 = 0.10000, NDCG drop = {drop_pct:.1f}%)")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="DL2 NDCG@10 evaluator & submission writer.")
    parser.add_argument("--self-test", action="store_true", help="Run built-in unit self-tests.")
    args = parser.parse_args()
    if args.self_test:
        return run_self_test()
    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
