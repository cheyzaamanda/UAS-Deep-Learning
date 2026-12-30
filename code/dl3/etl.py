"""Low-RAM DuckDB + PyArrow ETL pipeline for DL3 (Next-Basket Recommendation).

Key anti-leakage guarantees:
1. Default run NEVER reads `riwayat_tambahan_test.parquet` (November 2025 orders).
2. Asserts `max(train.timestamp) < min(validation.cutoff)` (2025-11-01).
3. Asserts validation and test customer IDs are strictly disjoint.
4. Asserts `kandidat.csv == kandidat_test.csv` and all validation targets are in `kandidat.csv`.
5. Only when `--build-test-context` is explicitly passed (AFTER freezing the model)
   does it combine `train` + `riwayat_tambahan_test.parquet` for December 1, 2025 inference.

Usage:
    python code/dl3/etl.py --data-dir <PATH_TO_UAS_DL_DATA>
    python code/dl3/etl.py --data-dir <PATH_TO_UAS_DL_DATA> --build-test-context
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict

import duckdb
import numpy as np
import pandas as pd


SEED = 42


def _sql_path(p: Path) -> str:
    return p.resolve().as_posix().replace("'", "''")


def verify_dl3_integrity(con: duckdb.DuckDBPyConnection, dl3_dir: Path) -> Dict[str, Any]:
    """Run strict integrity and anti-leakage assertions on DL3 files."""
    parts = sorted((dl3_dir / "train").glob("part-*.parquet"))
    if len(parts) != 20:
        raise ValueError(f"Expected 20 train parquet shards, found {len(parts)}")

    train_glob = _sql_path(dl3_dir / "train" / "part-*.parquet")
    val_csv = _sql_path(dl3_dir / "validation.csv")
    test_csv = _sql_path(dl3_dir / "test.csv")
    tv_csv = _sql_path(dl3_dir / "target_validation.csv")
    cand_csv = _sql_path(dl3_dir / "kandidat.csv")
    cand_test_csv = _sql_path(dl3_dir / "kandidat_test.csv")

    stats = con.execute(
        f"""
        SELECT
            COUNT(*) AS n_rows,
            COUNT(DISTINCT customer_id) AS n_customers,
            COUNT(DISTINCT order_id) AS n_orders,
            COUNT(DISTINCT product_id) AS n_products,
            CAST(MIN(timestamp) AS VARCHAR) AS min_ts,
            CAST(MAX(timestamp) AS VARCHAR) AS max_ts,
            STRING_AGG(DISTINCT channel, ',' ORDER BY channel) AS channels
        FROM read_parquet('{train_glob}')
        """
    ).fetchall()[0]
    n_rows, n_cust, n_ord, n_prod, min_ts, max_ts, channels = stats

    val_min_cutoff = con.execute(
        f"SELECT CAST(MIN(cutoff) AS VARCHAR) FROM read_csv_auto('{val_csv}')"
    ).fetchall()[0][0]
    if max_ts >= val_min_cutoff:
        raise ValueError(f"Data leakage: train max_ts={max_ts} >= val min_cutoff={val_min_cutoff}")

    overlap = con.execute(
        f"""
        SELECT COUNT(*) FROM (
            SELECT DISTINCT customer_id FROM read_csv_auto('{val_csv}')
            INTERSECT
            SELECT DISTINCT customer_id FROM read_csv_auto('{test_csv}')
        )
        """
    ).fetchall()[0][0]
    if overlap != 0:
        raise ValueError(f"Validation and test customers overlap: {overlap}")

    cand_df = pd.read_csv(dl3_dir / "kandidat.csv", dtype=str)
    cand_test_df = pd.read_csv(dl3_dir / "kandidat_test.csv", dtype=str)
    cand_set = set(cand_df["product_id"])
    cand_test_set = set(cand_test_df["product_id"])
    if cand_set != cand_test_set:
        raise ValueError("kandidat.csv and kandidat_test.csv differ!")

    bad_targets = con.execute(
        f"""
        SELECT COUNT(*) FROM read_csv_auto('{tv_csv}')
        WHERE product_id NOT IN (SELECT product_id FROM read_csv_auto('{cand_csv}'))
        """
    ).fetchall()[0][0]
    if bad_targets != 0:
        raise ValueError(f"Found {bad_targets} validation targets outside kandidat.csv")

    return {
        "n_train_shards": len(parts),
        "n_train_rows": int(n_rows),
        "n_train_customers": int(n_cust),
        "n_train_orders": int(n_ord),
        "n_train_products": int(n_prod),
        "train_min_timestamp": str(min_ts),
        "train_max_timestamp": str(max_ts),
        "val_min_cutoff": str(val_min_cutoff),
        "channels": str(channels),
        "n_candidates": len(cand_set),
    }


def _build_histories_table(
    con: duckdb.DuckDBPyConnection,
    case_csv_path: Path,
    source_sql: str,
    pelanggan_path: Path,
    out_path: Path,
) -> int:
    """Build time-ordered per-order nested history parquet for target cases."""
    case_sql = _sql_path(case_csv_path)
    pel_sql = _sql_path(pelanggan_path)
    out_sql = _sql_path(out_path)

    con.execute(
        f"""
        COPY (
            WITH cases AS (
                SELECT case_id, customer_id, cutoff
                FROM read_csv_auto('{case_sql}')
            ),
            filtered AS (
                SELECT
                    t.customer_id,
                    t.order_id,
                    t.timestamp,
                    v.product_idx,
                    t.price_idr,
                    t.channel
                FROM ({source_sql}) t
                JOIN cases c ON t.customer_id = c.customer_id
                JOIN product_vocab_tbl v ON t.product_id = v.product_id
                WHERE t.timestamp < c.cutoff
            ),
            orders AS (
                SELECT
                    customer_id,
                    order_id,
                    timestamp,
                    LIST(CAST(product_idx AS INTEGER) ORDER BY product_idx) AS items,
                    CAST(AVG(price_idr) AS FLOAT) AS mean_price_idr,
                    ANY_VALUE(channel) AS channel
                FROM filtered
                GROUP BY customer_id, order_id, timestamp
            ),
            cust_hist AS (
                SELECT
                    customer_id,
                    COUNT(*)::INTEGER AS n_prior_orders,
                    LIST(order_id ORDER BY timestamp, order_id) AS order_ids,
                    LIST(CAST(epoch_ms(timestamp) AS BIGINT) ORDER BY timestamp, order_id) AS order_ts_ms,
                    LIST(items ORDER BY timestamp, order_id) AS order_items,
                    LIST(channel ORDER BY timestamp, order_id) AS order_channels,
                    LIST(mean_price_idr ORDER BY timestamp, order_id) AS order_mean_prices
                FROM orders
                GROUP BY customer_id
            )
            SELECT
                c.case_id,
                c.customer_id,
                COALESCE(p.region, CAST(-1 AS SMALLINT)) AS region,
                COALESCE(p.segment, CAST(-1 AS SMALLINT)) AS segment,
                COALESCE(h.n_prior_orders, 0)::INTEGER AS n_prior_orders,
                h.order_ids,
                h.order_ts_ms,
                h.order_items,
                h.order_channels,
                h.order_mean_prices
            FROM cases c
            LEFT JOIN read_parquet('{pel_sql}') p USING(customer_id)
            LEFT JOIN cust_hist h USING(customer_id)
            ORDER BY c.case_id
        ) TO '{out_sql}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )
    return int(con.execute(f"SELECT COUNT(*) FROM read_parquet('{out_sql}')").fetchall()[0][0])


def build_dl3_cache(
    data_dir: Path,
    cache_dir: Path,
    include_test_november: bool = False,
) -> Dict[str, Any]:
    """Build compact local DuckDB/Parquet caches strictly outside the Git repo."""
    t0 = time.time()
    np.random.seed(SEED)
    data_dir = Path(data_dir).resolve()
    dl3_dir = data_dir / "DL3_Mahasiswa"
    dl2_dir = data_dir / "DL2_Mahasiswa"
    cache_dir = Path(cache_dir).resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect()
    integrity = verify_dl3_integrity(con, dl3_dir)

    train_glob = _sql_path(dl3_dir / "train" / "part-*.parquet")
    val_csv = _sql_path(dl3_dir / "validation.csv")
    tv_csv = _sql_path(dl3_dir / "target_validation.csv")
    cand_df = pd.read_csv(dl3_dir / "kandidat.csv", dtype=str).sort_values("product_id").reset_index(drop=True)
    cand_df["product_idx"] = np.arange(len(cand_df), dtype=np.int32)

    # Register sorted canonical product index mapping (0..119999)
    con.register("cand_map_df", cand_df[["product_idx", "product_id"]])

    # Product statistics from train (< 2025-11-01) ONLY
    prod_stats_df = con.execute(
        f"""
        SELECT
            c.product_idx,
            c.product_id,
            COALESCE(s.train_count, 0)::BIGINT AS train_count,
            COALESCE(s.train_unique_customers, 0)::BIGINT AS train_unique_customers,
            COALESCE(s.recent_30d_count, 0)::BIGINT AS recent_30d_count,
            COALESCE(s.mean_price_idr, 0.0)::DOUBLE AS mean_price_idr
        FROM cand_map_df c
        LEFT JOIN (
            SELECT
                product_id,
                COUNT(*) AS train_count,
                COUNT(DISTINCT customer_id) AS train_unique_customers,
                SUM(CASE WHEN timestamp >= TIMESTAMP '2025-10-01 00:00:00' THEN 1 ELSE 0 END) AS recent_30d_count,
                AVG(price_idr) AS mean_price_idr
            FROM read_parquet('{train_glob}')
            GROUP BY product_id
        ) s USING(product_id)
        ORDER BY c.product_idx
        """
    ).fetchdf()

    desc_path = dl2_dir / "deskripsi_train.csv"
    if desc_path.exists():
        desc_df = pd.read_csv(desc_path, dtype=str, keep_default_na=False)
        prod_stats_df = prod_stats_df.merge(desc_df[["product_id", "description"]], on="product_id", how="left")
        prod_stats_df["description"] = prod_stats_df["description"].fillna("")
    else:
        prod_stats_df["description"] = ""

    vocab_out = cache_dir / "product_vocab.parquet"
    prod_stats_df.to_parquet(vocab_out, index=False)
    con.register("product_vocab_tbl", prod_stats_df[["product_idx", "product_id"]])

    # Validation histories (strictly train < 2025-11-01)
    val_hist_out = cache_dir / "val_histories.parquet"
    n_val_hist = _build_histories_table(
        con=con,
        case_csv_path=dl3_dir / "validation.csv",
        source_sql=f"SELECT customer_id, order_id, timestamp, product_id, price_idr, channel FROM read_parquet('{train_glob}')",
        pelanggan_path=dl3_dir / "pelanggan.parquet",
        out_path=val_hist_out,
    )

    # Validation targets
    val_tgt_out = cache_dir / "val_targets.parquet"
    val_tgt_sql = _sql_path(val_tgt_out)
    con.execute(
        f"""
        COPY (
            SELECT
                v.case_id,
                v.customer_id,
                LIST(CAST(pv.product_idx AS INTEGER) ORDER BY pv.product_idx) AS target_indices,
                LIST(tv.product_id ORDER BY pv.product_idx) AS target_product_ids
            FROM read_csv_auto('{val_csv}') v
            JOIN read_csv_auto('{tv_csv}') tv USING(case_id)
            JOIN product_vocab_tbl pv ON tv.product_id = pv.product_id
            GROUP BY v.case_id, v.customer_id
            ORDER BY v.case_id
        ) TO '{val_tgt_sql}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )

    # Detailed validation EDA
    split_stats = con.execute(
        f"""
        SELECT
            COUNT(*) AS n_val_cases,
            SUM(CASE WHEN n_prior_orders = 0 THEN 1 ELSE 0 END) AS zero_order_cases,
            SUM(CASE WHEN n_prior_orders = 1 THEN 1 ELSE 0 END) AS one_order_cases,
            SUM(CASE WHEN n_prior_orders > 1 THEN 1 ELSE 0 END) AS multi_order_cases,
            ROUND(AVG(n_prior_orders), 3) AS avg_prior_orders,
            MAX(n_prior_orders) AS max_prior_orders
        FROM read_parquet('{_sql_path(val_hist_out)}')
        """
    ).fetchall()[0]

    repeat_stats = con.execute(
        f"""
        WITH tr_pairs AS (
            SELECT DISTINCT customer_id, product_id
            FROM read_parquet('{train_glob}')
            WHERE customer_id IN (SELECT customer_id FROM read_csv_auto('{val_csv}'))
        )
        SELECT
            COUNT(*) AS total_targets,
            SUM(CASE WHEN tp.product_id IS NOT NULL THEN 1 ELSE 0 END) AS repeat_targets
        FROM read_csv_auto('{tv_csv}') tv
        JOIN read_csv_auto('{val_csv}') v USING(case_id)
        LEFT JOIN tr_pairs tp ON v.customer_id = tp.customer_id AND tv.product_id = tp.product_id
        """
    ).fetchall()[0]

    basket_stats = con.execute(
        f"""
        WITH b AS (
            SELECT case_id, COUNT(*) AS sz
            FROM read_csv_auto('{tv_csv}')
            GROUP BY case_id
        )
        SELECT MIN(sz), MEDIAN(sz), ROUND(AVG(sz), 3), MAX(sz) FROM b
        """
    ).fetchall()[0]

    top12_popular = (
        prod_stats_df.sort_values(["train_count", "product_id"], ascending=[False, True])
        .head(12)[["product_id", "train_count"]]
        .to_dict(orient="records")
    )

    pel_stats = con.execute(
        f"""
        SELECT COUNT(*), COUNT(DISTINCT region), COUNT(DISTINCT segment)
        FROM read_parquet('{_sql_path(dl3_dir / "pelanggan.parquet")}')
        """
    ).fetchall()[0]

    summary: Dict[str, Any] = {
        "seed": SEED,
        "integrity": integrity,
        "pelanggan": {
            "n_profiles": int(pel_stats[0]),
            "n_regions": int(pel_stats[1]),
            "n_segments": int(pel_stats[2]),
        },
        "validation": {
            "n_cases": int(split_stats[0]),
            "zero_order_cases": int(split_stats[1]),
            "one_order_cases": int(split_stats[2]),
            "multi_order_cases": int(split_stats[3]),
            "avg_prior_orders": float(split_stats[4]),
            "max_prior_orders": int(split_stats[5]),
            "total_targets": int(repeat_stats[0]),
            "repeat_targets": int(repeat_stats[1]),
            "repeat_pct": round(100.0 * repeat_stats[1] / repeat_stats[0], 2),
            "basket_min": int(basket_stats[0]),
            "basket_median": float(basket_stats[1]),
            "basket_mean": float(basket_stats[2]),
            "basket_max": int(basket_stats[3]),
        },
        "top12_popular_train": top12_popular,
        "cache_files": {
            "product_vocab": str(vocab_out),
            "val_histories": str(val_hist_out),
            "val_targets": str(val_tgt_out),
        },
        "test_context_built": False,
        "elapsed_s": round(time.time() - t0, 2),
    }

    if include_test_november:
        extra_path = dl3_dir / "riwayat_tambahan_test.parquet"
        test_csv_path = dl3_dir / "test.csv"
        extra_max_ts = con.execute(
            f"SELECT CAST(MAX(timestamp) AS VARCHAR) FROM read_parquet('{_sql_path(extra_path)}')"
        ).fetchall()[0][0]
        test_min_cutoff = con.execute(
            f"SELECT CAST(MIN(cutoff) AS VARCHAR) FROM read_csv_auto('{_sql_path(test_csv_path)}')"
        ).fetchall()[0][0]
        if extra_max_ts >= test_min_cutoff:
            raise ValueError(
                f"Data leakage: extra max_ts={extra_max_ts} >= test min_cutoff={test_min_cutoff}"
            )
        combined_sql = (
            f"SELECT customer_id, order_id, timestamp, product_id, price_idr, channel "
            f"FROM read_parquet('{train_glob}') "
            f"UNION ALL "
            f"SELECT customer_id, order_id, timestamp, product_id, price_idr, channel "
            f"FROM read_parquet('{_sql_path(extra_path)}')"
        )
        test_hist_out = cache_dir / "test_histories_post_freeze.parquet"
        n_test_hist = _build_histories_table(
            con=con,
            case_csv_path=test_csv_path,
            source_sql=combined_sql,
            pelanggan_path=dl3_dir / "pelanggan.parquet",
            out_path=test_hist_out,
        )
        test_zero = con.execute(
            f"SELECT COUNT(*) FROM read_parquet('{_sql_path(test_hist_out)}') WHERE n_prior_orders = 0"
        ).fetchall()[0][0]
        if test_zero != 0:
            raise ValueError(f"Found {test_zero} test cases with zero prior history after November merge")
        summary["test_context_built"] = True
        summary["test_cases"] = n_test_hist
        summary["cache_files"]["test_histories_post_freeze"] = str(test_hist_out)
        summary["elapsed_s"] = round(time.time() - t0, 2)

    eda_out = cache_dir / "eda_summary.json"
    eda_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    con.close()
    assert n_val_hist == summary["validation"]["n_cases"]
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Build low-RAM DL3 DuckDB/Parquet cache.")
    parser.add_argument("--data-dir", required=True, type=Path, help="Parent folder containing DL3_Mahasiswa/")
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Output cache folder (default: <data-dir>/cache_dl3)",
    )
    parser.add_argument(
        "--build-test-context",
        action="store_true",
        help="POST-FREEZE ONLY: combine train + riwayat_tambahan_test.parquet for Dec 1 test inference.",
    )
    args = parser.parse_args()

    cache_dir = args.cache_dir or (args.data_dir / "cache_dl3")
    summary = build_dl3_cache(
        data_dir=args.data_dir,
        cache_dir=cache_dir,
        include_test_november=args.build_test_context,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
