"""Deterministic evaluation metrics and submission writer for DL3 (Next-Basket).

Primary metric (selected before model comparison): NDCG@12 (binary relevance).
Companion metrics: Recall@12, HitRate@12, segmented (1 vs >1 prior orders),
and repeat-vs-novel target breakdown.

Usage:
    python code/dl3/metrics.py --self-test
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
import tempfile
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Set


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


def ndcg_at_k(preds: Sequence[str], targets: Set[str], k: int = 12) -> float:
    """Compute binary-relevance NDCG@k for one case."""
    if not targets:
        return 0.0
    disc = _discounts(k)
    seen: Set[str] = set()
    dcg = 0.0
    for idx, item in enumerate(preds[:k]):
        if item in targets and item not in seen:
            dcg += disc[idx]
            seen.add(item)
    return dcg / _idcg(len(targets), k)


def recall_at_k(preds: Sequence[str], targets: Set[str], k: int = 12) -> float:
    """Compute Recall@k (fraction of basket items recovered in top-k)."""
    if not targets:
        return 0.0
    hits = len(set(preds[:k]) & targets)
    return hits / len(targets)


def hit_rate_at_k(preds: Sequence[str], targets: Set[str], k: int = 12) -> float:
    """Return 1.0 if at least one target item appears in top-k, else 0.0."""
    if not targets:
        return 0.0
    return 1.0 if (set(preds[:k]) & targets) else 0.0


def _aggregate_bucket(
    case_ids: Iterable[str],
    preds_by_case: Mapping[str, Sequence[str]],
    targets_by_case: Mapping[str, Set[str]],
    k: int,
) -> Dict[str, float]:
    n = 0
    sum_ndcg = 0.0
    sum_rec = 0.0
    sum_hit = 0.0
    for cid in case_ids:
        tgt = targets_by_case[cid]
        pred = preds_by_case[cid]
        sum_ndcg += ndcg_at_k(pred, tgt, k)
        sum_rec += recall_at_k(pred, tgt, k)
        sum_hit += hit_rate_at_k(pred, tgt, k)
        n += 1
    if n == 0:
        return {f"ndcg@{k}": 0.0, f"recall@{k}": 0.0, f"hit_rate@{k}": 0.0, "n_cases": 0}
    return {
        f"ndcg@{k}": sum_ndcg / n,
        f"recall@{k}": sum_rec / n,
        f"hit_rate@{k}": sum_hit / n,
        "n_cases": n,
    }


def evaluate_dl3_predictions(
    preds_by_case: Mapping[str, Sequence[str]],
    targets_by_case: Mapping[str, Set[str]],
    prior_orders_by_case: Mapping[str, int],
    prior_items_by_case: Optional[Mapping[str, Set[str]]] = None,
    k: int = 12,
) -> Dict[str, Dict[str, float]]:
    """Evaluate DL3 predictions overall, by prior-order count, and repeat vs novel."""
    missing = set(targets_by_case) - set(preds_by_case)
    if missing:
        sample = sorted(missing)[:5]
        raise ValueError(f"Missing predictions for {len(missing)} cases (e.g. {sample})")

    all_ids = list(targets_by_case.keys())
    one_ids = [cid for cid in all_ids if prior_orders_by_case.get(cid, 0) == 1]
    multi_ids = [cid for cid in all_ids if prior_orders_by_case.get(cid, 0) > 1]

    result: Dict[str, Dict[str, float]] = {
        "overall": _aggregate_bucket(all_ids, preds_by_case, targets_by_case, k),
        "one_order": _aggregate_bucket(one_ids, preds_by_case, targets_by_case, k),
        "multi_order": _aggregate_bucket(multi_ids, preds_by_case, targets_by_case, k),
    }

    if prior_items_by_case is not None:
        total_targets = 0
        repeat_targets = 0
        repeat_hits = 0
        novel_targets = 0
        novel_hits = 0
        for cid in all_ids:
            tgt = targets_by_case[cid]
            top_k = set(preds_by_case[cid][:k])
            hist = prior_items_by_case.get(cid, set())
            for item in tgt:
                total_targets += 1
                if item in hist:
                    repeat_targets += 1
                    if item in top_k:
                        repeat_hits += 1
                else:
                    novel_targets += 1
                    if item in top_k:
                        novel_hits += 1
        result["repeat_analysis"] = {
            "total_targets": float(total_targets),
            "repeat_targets": float(repeat_targets),
            "novel_targets": float(novel_targets),
            "repeat_target_share": (repeat_targets / total_targets) if total_targets else 0.0,
            f"repeat_recall@{k}": (repeat_hits / repeat_targets) if repeat_targets else 0.0,
            f"novel_recall@{k}": (novel_hits / novel_targets) if novel_targets else 0.0,
        }

    return result


def write_rekomendasi_csv(
    preds_by_case: Mapping[str, Sequence[str]],
    template_path: Path,
    candidate_set: Set[str],
    out_path: Path,
    k: int = 12,
) -> int:
    """Write rekomendasi.csv in template order with strict format validation."""
    template_path = Path(template_path)
    out_path = Path(out_path)

    with template_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if header != ["case_id", "rank", "product_id"]:
            raise ValueError(f"Unexpected template header: {header}")
        template_rows = list(reader)

    expected_cases = {row[0] for row in template_rows}
    if len(template_rows) != len(expected_cases) * k:
        raise ValueError(
            f"Template row count {len(template_rows)} != {len(expected_cases)} * {k}"
        )

    for cid in expected_cases:
        if cid not in preds_by_case:
            raise ValueError(f"Missing prediction list for case_id={cid}")
        items = list(preds_by_case[cid])
        if len(items) != k:
            raise ValueError(f"case_id={cid}: expected {k} items, got {len(items)}")
        if len(set(items)) != k:
            raise ValueError(f"case_id={cid}: duplicate product_id in ranking")
        invalid = [pid for pid in items if pid not in candidate_set]
        if invalid:
            raise ValueError(f"case_id={cid}: invalid candidate IDs {invalid[:3]}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["case_id", "rank", "product_id"])
        for cid, rank_str, _ in template_rows:
            rank = int(rank_str)
            if not (1 <= rank <= k):
                raise ValueError(f"Invalid rank {rank} for case_id={cid}")
            writer.writerow([cid, rank, preds_by_case[cid][rank - 1]])

    return len(template_rows)


def run_self_test() -> int:
    """Verify NDCG@12 math (2-of-3 basket, repeat credit) and CSV validator."""
    targets = {"P1", "P2", "P3"}
    idcg3 = 1.0 + 1.0 / math.log2(3) + 1.0 / math.log2(4)

    preds_top = ["P1", "P2"] + [f"N{i}" for i in range(10)]
    exp_top = (1.0 + 1.0 / math.log2(3)) / idcg3
    got_top = ndcg_at_k(preds_top, targets, k=12)
    assert math.isclose(got_top, exp_top, rel_tol=1e-9), f"{got_top} != {exp_top}"

    preds_bot = [f"N{i}" for i in range(10)] + ["P1", "P2"]
    exp_bot = (1.0 / math.log2(12) + 1.0 / math.log2(13)) / idcg3
    got_bot = ndcg_at_k(preds_bot, targets, k=12)
    assert math.isclose(got_bot, exp_bot, rel_tol=1e-9), f"{got_bot} != {exp_bot}"

    res = evaluate_dl3_predictions(
        preds_by_case={"R1": preds_top, "R2": preds_bot},
        targets_by_case={"R1": targets, "R2": targets},
        prior_orders_by_case={"R1": 1, "R2": 5},
        prior_items_by_case={"R1": {"P1"}, "R2": {"P3"}},
        k=12,
    )
    assert res["one_order"]["n_cases"] == 1
    assert res["multi_order"]["n_cases"] == 1
    assert math.isclose(res["repeat_analysis"]["repeat_target_share"], 2 / 6, rel_tol=1e-9)
    assert math.isclose(res["repeat_analysis"]["repeat_recall@12"], 1 / 2, rel_tol=1e-9)
    assert math.isclose(res["repeat_analysis"]["novel_recall@12"], 3 / 4, rel_tol=1e-9)

    valid_cands = {f"P{i}" for i in range(1, 20)}
    with tempfile.TemporaryDirectory() as tmp:
        tpl = Path(tmp) / "template.csv"
        out = Path(tmp) / "rekomendasi.csv"
        with tpl.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["case_id", "rank", "product_id"])
            for r in range(1, 13):
                w.writerow(["R00001", r, ""])

        good = {"R00001": [f"P{i}" for i in range(1, 13)]}
        assert write_rekomendasi_csv(good, tpl, valid_cands, out, k=12) == 12

        bad_dup = {"R00001": ["P1", "P1"] + [f"P{i}" for i in range(3, 13)]}
        try:
            write_rekomendasi_csv(bad_dup, tpl, valid_cands, out, k=12)
            raise AssertionError("Expected ValueError on duplicate product_id")
        except ValueError:
            pass

        bad_cand = {"R00001": ["P999"] + [f"P{i}" for i in range(2, 13)]}
        try:
            write_rekomendasi_csv(bad_cand, tpl, valid_cands, out, k=12)
            raise AssertionError("Expected ValueError on invalid product_id")
        except ValueError:
            pass

    print("DL3 METRICS SELF-TEST PASSED")
    print(f"  2-of-3 at ranks [1, 2]   -> NDCG@12 = {got_top:.5f} (Recall@12 = {2/3:.5f})")
    print(f"  2-of-3 at ranks [11, 12] -> NDCG@12 = {got_bot:.5f} (Recall@12 = {2/3:.5f})")
    print(f"  Repeat target credit     -> repeat_recall@12 = {res['repeat_analysis']['repeat_recall@12']:.3f}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="DL3 NDCG@12 evaluator & submission writer.")
    parser.add_argument("--self-test", action="store_true", help="Run built-in unit self-tests.")
    args = parser.parse_args()
    if args.self_test:
        return run_self_test()
    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
