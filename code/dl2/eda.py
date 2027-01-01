from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# Regex pola negasi dasar (sama dengan data_loader.py Cheyza) vs pola klausa negasi lebih ketat
NEG_CHEYZA_RE = re.compile(r"jangan|tanpa|bukan|lewati|hindari|skip|kecuali", re.I)
NEG_CLAUSE_RE = re.compile(
    r"jangan|jgn|bukan|lewati|hindari|skip|kecuali|nggak usah|gak usah|ga usah|gk usah|tidak usah|gausah|tak usah",
    re.I,
)
TANPA_NON_ATTR_RE = re.compile(r"\btanpa\s+(?!motif\b|corak\b|pola\b|saku\b|kantong\b)", re.I)
OR_RE = re.compile(r"\batau\b", re.I)
POCKET_RE = re.compile(r"\b(?:saku|kantong|bersaku)\b", re.I)
SLEEVE_RE = re.compile(r"\b(?:lengan|tangan|berlengan|sleeve|pdk|pjg)\b", re.I)
SLANG_MARKERS = {
    "item_color": re.compile(r"\bitem\b", re.I),
    "dongker": re.compile(r"\bdongker\b", re.I),
    "burgundy": re.compile(r"\bburgundy\b", re.I),
    "turquoise": re.compile(r"\bturquoise\b", re.I),
    "toska": re.compile(r"\btoska\b", re.I),
    "zaitun": re.compile(r"\bzaitun\b", re.I),
    "olive": re.compile(r"\bolive\b", re.I),
    "navy": re.compile(r"\bnavy\b", re.I),
    "biru_or_blue": re.compile(r"\b(?:biru|blue)\b", re.I),
    "hijau_or_green": re.compile(r"\b(?:hijau|green)\b", re.I),
    "plaid": re.compile(r"\bplaid\b", re.I),
    "chevron": re.compile(r"\bchevron\b", re.I),
    "plain": re.compile(r"\bplain\b", re.I),
    "kembang": re.compile(r"\bkembang\b", re.I),
    "titik": re.compile(r"titik-titik", re.I),
    "belang": re.compile(r"\bbelang\b", re.I),
}

WORD_RE = re.compile(r"[a-zA-Z0-9\-]+")


def resolve_dir(path_str: str, expected_name: str) -> Path:
    p = Path(path_str).resolve()
    return p if p.name == expected_name else p / expected_name


def stream_relevance_stats(pq_path: Path, valid_pids: set[str], batch_size: int = 10000) -> dict:
    pf = pq.ParquetFile(pq_path)
    lens: list[int] = []
    n_invalid_pid = 0
    unique_pids: set[str] = set()
    total_pairs = 0

    for batch in pf.iter_batches(batch_size=batch_size, columns=["query_id", "product_ids"]):
        col = batch.column("product_ids")
        for arr in col.to_pylist():
            n = len(arr)
            lens.append(n)
            total_pairs += n
            for pid in arr:
                unique_pids.add(pid)
                if pid not in valid_pids:
                    n_invalid_pid += 1

    arr_len = np.asarray(lens, dtype=np.int32)
    return {
        "n_queries": int(len(arr_len)),
        "total_pairs": int(total_pairs),
        "unique_relevant_products": int(len(unique_pids)),
        "coverage_pct_of_gallery": round(len(unique_pids) / max(len(valid_pids), 1) * 100.0, 2),
        "invalid_pid_refs": int(n_invalid_pid),
        "min": int(arr_len.min()),
        "p10": float(np.quantile(arr_len, 0.10)),
        "p25": float(np.quantile(arr_len, 0.25)),
        "median": float(np.median(arr_len)),
        "mean": round(float(arr_len.mean()), 2),
        "p75": float(np.quantile(arr_len, 0.75)),
        "p90": float(np.quantile(arr_len, 0.90)),
        "max": int(arr_len.max()),
        "eq_0": int((arr_len == 0).sum()),
        "eq_1": int((arr_len == 1).sum()),
        "eq_2": int((arr_len == 2).sum()),
        "from_3_to_9": int(((arr_len >= 3) & (arr_len <= 9)).sum()),
        "ge_10": int((arr_len >= 10).sum()),
        "lt_10": int((arr_len < 10).sum()),
    }


def analyze_queries(df: pd.DataFrame, name: str) -> tuple[dict, set[str]]:
    texts = df["text"].astype(str)
    n = len(texts)
    word_lens = texts.str.split().str.len().to_numpy()
    char_lens = texts.str.len().to_numpy()

    neg_cheyza = int(texts.str.contains(NEG_CHEYZA_RE).sum())
    neg_clause = int(texts.str.contains(NEG_CLAUSE_RE).sum())
    neg_tanpa_other = int(texts.str.contains(TANPA_NON_ATTR_RE).sum())
    has_or = int(texts.str.contains(OR_RE).sum())
    has_pocket = int(texts.str.contains(POCKET_RE).sum())
    has_sleeve = int(texts.str.contains(SLEEVE_RE).sum())

    prefix_cnt = Counter()
    vocab: set[str] = set()
    for t in texts:
        toks = WORD_RE.findall(t.lower())
        vocab.update(toks)
        if len(toks) >= 2:
            prefix_cnt[" ".join(toks[:2])] += 1

    slang_counts = {k: int(texts.str.contains(pat).sum()) for k, pat in SLANG_MARKERS.items()}

    stats = {
        "n_rows": int(n),
        "unique_texts": int(texts.nunique()),
        "words_min_med_max": [int(word_lens.min()), float(np.median(word_lens)), int(word_lens.max())],
        "chars_min_med_max": [int(char_lens.min()), float(np.median(char_lens)), int(char_lens.max())],
        "pct_neg_cheyza_regex": round(neg_cheyza / n * 100.0, 2),
        "pct_neg_clause_strict": round(neg_clause / n * 100.0, 2),
        "cnt_tanpa_non_attr": neg_tanpa_other,
        "pct_or_atau": round(has_or / n * 100.0, 2),
        "pct_mentions_pocket": round(has_pocket / n * 100.0, 2),
        "pct_mentions_sleeve": round(has_sleeve / n * 100.0, 2),
        "vocab_size": int(len(vocab)),
        "top_2word_prefixes": prefix_cnt.most_common(12),
        "slang_marker_counts": slang_counts,
    }
    return stats, vocab


def analyze_descriptions(desc_df: pd.DataFrame) -> dict:
    descs = desc_df["description"].astype(str)
    slot_len_cnt = Counter()
    slot_samples: dict[int, Counter] = {}
    for d in descs:
        parts = [p.strip().lower() for p in d.split(",")]
        slot_len_cnt[len(parts)] += 1
        for idx, val in enumerate(parts):
            if idx not in slot_samples:
                slot_samples[idx] = Counter()
            slot_samples[idx][val] += 1

    slot_summary = {}
    for idx in sorted(slot_samples):
        c = slot_samples[idx]
        slot_summary[f"slot_{idx}"] = {
            "n_unique": len(c),
            "all_values_if_le_60": sorted(c.keys()) if len(c) <= 60 else c.most_common(25),
            "counts": dict(c.most_common(60)) if len(c) <= 60 else dict(c.most_common(20)),
        }

    return {
        "n_rows": int(len(desc_df)),
        "unique_product_ids": int(desc_df["product_id"].nunique()),
        "slot_count_distribution": dict(sorted(slot_len_cnt.items())),
        "slot_summary": slot_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="EDA lengkap DL2 v2")
    parser.add_argument("--dl2-dir", type=str, required=True, help="Path ke DL2_Mahasiswa")
    parser.add_argument("--dl1-dir", type=str, default=None, help="Path ke DL1_Mahasiswa (opsional untuk cek leakage)")
    parser.add_argument("--save-json", type=str, default=None, help="Simpan ringkasan JSON (opsional)")
    args = parser.parse_args()

    dl2_dir = resolve_dir(args.dl2_dir, "DL2_Mahasiswa")

    desc_df = pd.read_csv(dl2_dir / "deskripsi_train.csv", dtype=str, keep_default_na=False)
    g_train = pd.read_csv(dl2_dir / "galeri_train.csv", dtype=str, keep_default_na=False)
    g_val = pd.read_csv(dl2_dir / "galeri_validation.csv", dtype=str, keep_default_na=False)
    g_test = pd.read_csv(dl2_dir / "galeri_test.csv", dtype=str, keep_default_na=False)
    q_train = pd.read_csv(dl2_dir / "kueri_train.csv", dtype=str, keep_default_na=False)
    q_val = pd.read_csv(dl2_dir / "kueri_validation.csv", dtype=str, keep_default_na=False)
    q_test = pd.read_csv(dl2_dir / "kueri_test.csv", dtype=str, keep_default_na=False)
    cand_test = pd.read_csv(dl2_dir / "kandidat_test.csv", dtype=str, keep_default_na=False)
    id_test = pd.read_csv(dl2_dir / "id_test.csv", dtype=str, keep_default_na=False)
    tpl_test = pd.read_csv(dl2_dir / "template_pencarian.csv", dtype=str, keep_default_na=False)

    # 1. Integrity & disjointness
    pt, pv, ps = set(g_train["product_id"]), set(g_val["product_id"]), set(g_test["product_id"])
    it, iv, is_ = set(g_train["image_id"]), set(g_val["image_id"]), set(g_test["image_id"])
    integrity = {
        "galeri_sizes": {"train": len(g_train), "val": len(g_val), "test": len(g_test)},
        "product_overlap_tv_vs_ts": {
            "train_val": len(pt & pv),
            "train_test": len(pt & ps),
            "val_test": len(pv & ps),
        },
        "image_overlap_tv_vs_ts": {
            "train_val": len(it & iv),
            "train_test": len(it & is_),
            "val_test": len(iv & is_),
        },
        "desc_matches_galeri_train": set(desc_df["product_id"]) == pt,
        "kandidat_matches_galeri_test": set(cand_test["product_id"]) == ps,
        "id_test_matches_kueri_test": set(id_test["query_id"]) == set(q_test["query_id"]),
        "template_rows": int(len(tpl_test)),
        "template_unique_queries": int(tpl_test["query_id"].nunique()),
        "shards_train": sorted(g_train["shard"].unique().tolist())[:5] + ["..."] + sorted(g_train["shard"].unique().tolist())[-2:],
        "shards_val_count": int(g_val["shard"].nunique()),
        "shards_test_count": int(g_test["shard"].nunique()),
    }

    if args.dl1_dir:
        dl1_dir = resolve_dir(args.dl1_dir, "DL1_Mahasiswa")
        d1_tr = set(pd.read_csv(dl1_dir / "train.csv", usecols=["image_id"], dtype=str)["image_id"])
        d1_va = set(pd.read_csv(dl1_dir / "validation.csv", usecols=["image_id"], dtype=str)["image_id"])
        d1_te = set(pd.read_csv(dl1_dir / "test.csv", usecols=["image_id"], dtype=str)["image_id"])
        integrity["dl1_image_alignment"] = {
            "dl2_train_eq_dl1_train": it == d1_tr,
            "dl2_val_eq_dl1_val": iv == d1_va,
            "dl2_test_eq_dl1_test": is_ == d1_te,
        }

    # 2. Deskripsi produk train
    desc_stats = analyze_descriptions(desc_df)

    # 3. Query stats & vocabulary shift
    qt_stats, qt_vocab = analyze_queries(q_train, "train")
    qv_stats, qv_vocab = analyze_queries(q_val, "val")
    qs_stats, qs_vocab = analyze_queries(q_test, "test")

    oov_val = sorted(qv_vocab - qt_vocab)
    oov_test = sorted(qs_vocab - qt_vocab)
    vocab_shift = {
        "oov_val_count": len(oov_val),
        "oov_val_sample": oov_val[:30],
        "oov_test_count": len(oov_test),
        "oov_test_sample": oov_test[:30],
    }

    # 4. Relevance distributions (streaming PyArrow)
    rel_train = stream_relevance_stats(dl2_dir / "relevansi_train.parquet", pt, batch_size=10000)
    rel_val = stream_relevance_stats(dl2_dir / "relevansi_validation.parquet", pv, batch_size=10000)

    # 5. Contoh kalimat negasi di val & test (diagnostik pola)
    val_neg_samples = q_val.loc[q_val["text"].str.contains(NEG_CLAUSE_RE), "text"].head(5).tolist()
    test_neg_samples = q_test.loc[q_test["text"].str.contains(NEG_CLAUSE_RE), "text"].head(5).tolist()

    # 6. Contoh perbedaan panjang slot deskripsi (jika ada selain 5)
    odd_desc = {}
    for d in desc_df["description"].astype(str):
        k = len([p.strip() for p in d.split(",")])
        if k != 5 and k not in odd_desc:
            odd_desc[k] = d

    report = {
        "integrity": integrity,
        "deskripsi_train": desc_stats,
        "odd_slot_description_examples": odd_desc,
        "queries": {"train": qt_stats, "validation": qv_stats, "test": qs_stats},
        "vocab_shift": vocab_shift,
        "relevance": {"train": rel_train, "validation": rel_val},
        "negation_samples": {"validation": val_neg_samples, "test": test_neg_samples},
    }

    print("=== 1. INTEGRITAS & ZERO LEAKAGE ===")
    print(json.dumps(integrity, indent=2, ensure_ascii=False))

    print("\n=== 2. STRUKTUR deskripsi_train.csv ===")
    print("Distribusi jumlah slot koma:", desc_stats["slot_count_distribution"])
    if odd_desc:
        print("Contoh slot != 5:", odd_desc)
    for sk, sv in desc_stats["slot_summary"].items():
        print(f"  {sk}: {sv['n_unique']} nilai unik | sampel={sv['all_values_if_le_60']}")

    print("\n=== 3. STATISTIK KUERI & PERGESERAN GAYA ===")
    for sp, st in report["queries"].items():
        print(f"\n[{sp.upper()}] n={st['n_rows']:,} | unik={st['unique_texts']:,} | kata min/med/max={st['words_min_med_max']}")
        print(
            f"  neg_cheyza={st['pct_neg_cheyza_regex']}% | neg_clause_strict={st['pct_neg_clause_strict']}% "
            f"(tanpa_non_attr={st['cnt_tanpa_non_attr']}) | OR={st['pct_or_atau']}% | "
            f"pocket={st['pct_mentions_pocket']}% | sleeve={st['pct_mentions_sleeve']}%"
        )
        print(f"  top prefixes: {st['top_2word_prefixes'][:6]}")
        print(f"  slang markers: {st['slang_marker_counts']}")

    print("\n=== 4. VOCAB SHIFT (OOV terhadap kueri_train) ===")
    print(f"  val  OOV={vocab_shift['oov_val_count']} | sample={vocab_shift['oov_val_sample'][:20]}")
    print(f"  test OOV={vocab_shift['oov_test_count']} | sample={vocab_shift['oov_test_sample'][:20]}")

    print("\n=== 5. DISTRIBUSI RELEVANSI (STREAMING PARQUET) ===")
    print("  TRAIN:", json.dumps(rel_train))
    print("  VAL  :", json.dumps(rel_val))

    print("\n=== 6. CONTOH KLAUSA NEGASI (VAL & TEST) ===")
    print("  VAL :", val_neg_samples[:3])
    print("  TEST:", test_neg_samples[:3])

    if args.save_json:
        out_p = Path(args.save_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nRingkasan EDA tersimpan di: {out_p.resolve()}")


if __name__ == "__main__":
    main()