"""Data loaders and validation EDA for DL2 v2 (Indonesian Product Search).

Usage:
    python code/dl2/data_loader.py --data-dir <PATH_TO_UAS_DL_DATA>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Iterator, Set

import pandas as pd
import pyarrow.parquet as pq


VALID_SPLITS = ("train", "validation", "test")
NEGATION_PATTERN = r"jangan|tanpa|bukan|lewati|hindari|skip|kecuali"
OR_PATTERN = r"\batau\b"


def _resolve_dl2_dir(data_dir: Path) -> Path:
    data_dir = Path(data_dir).resolve()
    return data_dir if data_dir.name == "DL2_Mahasiswa" else data_dir / "DL2_Mahasiswa"


def load_queries(data_dir: Path, split: str) -> pd.DataFrame:
    """Load kueri_<split>.csv with columns ['query_id', 'text']."""
    if split not in VALID_SPLITS:
        raise ValueError(f"split must be one of {VALID_SPLITS}, got {split!r}")
    path = _resolve_dl2_dir(data_dir) / f"kueri_{split}.csv"
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if list(df.columns) != ["query_id", "text"]:
        raise ValueError(f"Unexpected columns in {path.name}: {list(df.columns)}")
    return df


def load_gallery(data_dir: Path, split: str, verify_splits: bool = True) -> pd.DataFrame:
    """Load galeri_<split>.csv with columns ['product_id', 'image_id', 'shard']."""
    if split not in VALID_SPLITS:
        raise ValueError(f"split must be one of {VALID_SPLITS}, got {split!r}")
    dl2_dir = _resolve_dl2_dir(data_dir)
    path = dl2_dir / f"galeri_{split}.csv"
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if list(df.columns) != ["product_id", "image_id", "shard"]:
        raise ValueError(f"Unexpected columns in {path.name}: {list(df.columns)}")

    if verify_splits and split in ("validation", "test"):
        other = "test" if split == "validation" else "validation"
        other_ids = set(pd.read_csv(dl2_dir / f"galeri_{other}.csv", usecols=["product_id"], dtype=str)["product_id"])
        this_ids = set(df["product_id"])
        if not this_ids.isdisjoint(other_ids):
            raise ValueError(f"DL2 leakage: galeri_{split} overlaps galeri_{other}")
        if split == "test":
            cand_ids = set(pd.read_csv(dl2_dir / "kandidat_test.csv", usecols=["product_id"], dtype=str)["product_id"])
            if this_ids != cand_ids:
                raise ValueError("galeri_test.csv does not match kandidat_test.csv exactly")
    return df


def load_descriptions_train(data_dir: Path) -> pd.DataFrame:
    """Load deskripsi_train.csv — TRAINING ONLY (never use at test inference!)."""
    path = _resolve_dl2_dir(data_dir) / "deskripsi_train.csv"
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def iter_relevance_batches(
    data_dir: Path,
    split: str = "train",
    batch_size: int = 4096,
) -> Iterator[pd.DataFrame]:
    """Stream relevansi_<split>.parquet in low-RAM batches via PyArrow."""
    if split not in ("train", "validation"):
        raise ValueError(f"Relevance labels exist only for train/validation, got {split!r}")
    path = _resolve_dl2_dir(data_dir) / f"relevansi_{split}.parquet"
    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=batch_size, columns=["query_id", "product_ids"]):
        yield batch.to_pandas()


def load_relevance_dict(data_dir: Path, split: str = "validation") -> Dict[str, Set[str]]:
    """Load relevansi_<split>.parquet as {query_id: set(product_ids)}."""
    if split != "validation":
        raise ValueError("Full in-memory dict is intended for validation; use iter_relevance_batches() for train.")
    dl2_dir = _resolve_dl2_dir(data_dir)
    df = pd.read_parquet(dl2_dir / "relevansi_validation.parquet")
    return {str(qid): set(pids) for qid, pids in zip(df["query_id"], df["product_ids"])}


def summarize_dl2_validation(data_dir: Path) -> Dict[str, object]:
    """Compute exact DL2 validation EDA statistics and verify gallery integrity."""
    dl2_dir = _resolve_dl2_dir(data_dir)
    qv = load_queries(dl2_dir, "validation")
    gv = load_gallery(dl2_dir, "validation", verify_splits=True)
    gt = load_gallery(dl2_dir, "test", verify_splits=True)
    rel = load_relevance_dict(dl2_dir, "validation")

    gv_set = set(gv["product_id"])
    all_rel_pids = set().union(*rel.values())
    if not (all_rel_pids <= gv_set):
        raise ValueError("Found validation relevant product IDs outside galeri_validation.csv")

    lens = pd.Series([len(rel[qid]) for qid in qv["query_id"]])
    txt_lower = qv["text"].str.lower()
    neg_count = int(txt_lower.str.contains(NEGATION_PATTERN, regex=True).sum())
    or_count = int(txt_lower.str.contains(OR_PATTERN, regex=True).sum())

    return {
        "n_val_queries": int(len(qv)),
        "n_val_gallery": int(len(gv)),
        "n_test_gallery": int(len(gt)),
        "total_relevant_pairs": int(lens.sum()),
        "unique_relevant_products": int(len(all_rel_pids)),
        "rel_per_query": {
            "min": int(lens.min()),
            "p25": float(lens.quantile(0.25)),
            "median": float(lens.median()),
            "mean": round(float(lens.mean()), 2),
            "p75": float(lens.quantile(0.75)),
            "max": int(lens.max()),
            "eq_0": int((lens == 0).sum()),
            "eq_1": int((lens == 1).sum()),
            "eq_2": int((lens == 2).sum()),
            "lt_10": int((lens < 10).sum()),
        },
        "queries_with_negation_hint": neg_count,
        "queries_with_or_hint": or_count,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="DL2 v2 data loader & validation EDA.")
    parser.add_argument("--data-dir", required=True, type=Path, help="Parent folder containing DL2_Mahasiswa/")
    args = parser.parse_args()
    summary = summarize_dl2_validation(args.data_dir)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
