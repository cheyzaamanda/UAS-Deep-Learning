from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from dataset import (
    ATTR_COLS,
    IGNORE_INDEX,
    DL1Dataset,
    load_label_maps,
    normalize_text,
    resolve_shard_path,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def clean_attr_series(series: pd.Series) -> pd.Series:
    return series.map(normalize_text)


def main() -> None:
    parser = argparse.ArgumentParser(description="EDA dan Smoke Test Data Loader DL1 v2")
    parser.add_argument(
        "--data-dir",
        type=str,
        default=os.environ.get("DL1_DIR", ""),
        help="Path ke folder DL1_Mahasiswa hasil ekstraksi (atau set env DL1_DIR).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/dl1_eda",
        help="Folder penyimpanan ringkasan CSV, JSON, dan grafik EDA.",
    )
    parser.add_argument(
        "--only-first-shard",
        action="store_true",
        help="Batasi pengecekan gambar & smoke test DataLoader ke gambar/000.zip saja.",
    )
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not args.data_dir:
        raise SystemExit(
            "Error: tentukan --data-dir \"path/ke/DL1_Mahasiswa\" atau set env DL1_DIR."
        )

    set_seed(args.seed)
    data_dir = Path(args.data_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== EDA DL1 v2 ===\nData dir  : {data_dir}\nOutput dir: {out_dir}")

    # 1. Cek file utama & jumlah ZIP shard
    expected_files = [
        "train.csv",
        "validation.csv",
        "test.csv",
        "label.csv",
        "template_atribut.csv",
    ]
    for fname in expected_files:
        fpath = data_dir / fname
        print(f"[FILE] {fname:<22} -> {'OK' if fpath.exists() else 'TIDAK ADA'}")

    zip_files = sorted((data_dir / "gambar").glob("*.zip"))
    print(f"[SHARD] Jumlah file ZIP di gambar/: {len(zip_files)} (harapan: 150)")

    # 2. Load CSV (semua sebagai string agar tidak salah tafsir nilai kosong/ID)
    train_df = pd.read_csv(data_dir / "train.csv", dtype=str, keep_default_na=False)
    val_df = pd.read_csv(data_dir / "validation.csv", dtype=str, keep_default_na=False)
    test_df = pd.read_csv(data_dir / "test.csv", dtype=str, keep_default_na=False)
    template_df = pd.read_csv(
        data_dir / "template_atribut.csv", dtype=str, keep_default_na=False
    )

    print("\n--- Ukuran & Kolom ---")
    for name, df in [
        ("train.csv", train_df),
        ("validation.csv", val_df),
        ("test.csv", test_df),
        ("template_atribut.csv", template_df),
    ]:
        print(f"{name:<22}: {df.shape} | kolom={list(df.columns)}")
        print(df.head(2).to_string(index=False))
        print()

    # 3. Validasi label.csv
    label_maps = load_label_maps(data_dir / "label.csv")
    print("--- Label Resmi (label.csv) ---")
    for attr in ATTR_COLS:
        print(f"{attr:<10} ({len(label_maps[attr]):>2}): {label_maps[attr]}")

    # 4. Audit missing label & ejaan label
    print("\n--- Audit Missing Label & Validitas Ejaan ---")
    missing_summary: dict[str, dict[str, int]] = {}
    for split_name, df in [("train", train_df), ("validation", val_df)]:
        missing_summary[split_name] = {}
        for attr in ATTR_COLS:
            cleaned = clean_attr_series(df[attr])
            n_miss = int(cleaned.isna().sum())
            invalid = sorted(set(cleaned.dropna()) - set(label_maps[attr]))
            missing_summary[split_name][attr] = n_miss
            print(
                f"{split_name:<10} | {attr:<8} | kosong={n_miss:>6} "
                f"({n_miss / len(df) * 100:5.2f}%) | invalid={len(invalid)}"
            )
            if invalid:
                print(f"   -> Label tidak resmi: {invalid}")

    # 5. Audit kebocoran ID & pemisahan shard
    print("\n--- Audit Kebocoran Data & Shard ---")
    train_ids = set(train_df["image_id"].str.strip())
    val_ids = set(val_df["image_id"].str.strip())
    test_ids = set(test_df["image_id"].str.strip())
    print(
        f"Duplikat image_id internal: train={len(train_df)-len(train_ids)}, "
        f"val={len(val_df)-len(val_ids)}, test={len(test_df)-len(test_ids)}"
    )
    print(
        f"Overlap image_id antar split: train&val={len(train_ids & val_ids)}, "
        f"train&test={len(train_ids & test_ids)}, val&test={len(val_ids & test_ids)}"
    )

    if "image_id" in template_df.columns:
        tmpl_ids = template_df["image_id"].str.strip().tolist()
        test_id_list = test_df["image_id"].str.strip().tolist()
        print(
            f"test.csv == template_atribut.csv: set_sama={set(tmpl_ids)==set(test_id_list)}, "
            f"urutan_sama={tmpl_ids==test_id_list}"
        )

    for split_name, df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        shards = sorted(df["shard"].str.strip().unique())
        missing_zips = [s for s in shards if not resolve_shard_path(data_dir, s).exists()]
        print(
            f"Shard {split_name:<5}: {len(shards):>3} unik ({shards[0]} .. {shards[-1]}) "
            f"| ZIP hilang={len(missing_zips)}"
        )

    # 6. Frekuensi label & ketidakseimbangan kelas
    print("\n--- Distribusi Frekuensi Label ---")
    freq_rows = []
    fig, axes = plt.subplots(3, 1, figsize=(12, 13))
    for ax, attr in zip(axes, ATTR_COLS):
        classes = label_maps[attr]
        t_counts = clean_attr_series(train_df[attr]).value_counts()
        v_counts = clean_attr_series(val_df[attr]).value_counts()

        t_vals = [int(t_counts.get(c, 0)) for c in classes]
        v_vals = [int(v_counts.get(c, 0)) for c in classes]

        t_total = sum(t_vals) or 1
        v_total = sum(v_vals) or 1
        for c, tc, vc in zip(classes, t_vals, v_vals):
            freq_rows.append(
                {
                    "attribute": attr,
                    "label": c,
                    "train_count": tc,
                    "train_pct": round(tc / t_total * 100, 3),
                    "val_count": vc,
                    "val_pct": round(vc / v_total * 100, 3),
                }
            )

        min_nz = min([x for x in t_vals if x > 0], default=0)
        ratio = (max(t_vals) / min_nz) if min_nz > 0 else float("inf")
        sorted_pairs = sorted(zip(classes, t_vals), key=lambda x: x[1])
        print(
            f"{attr:<8} | min={sorted_pairs[0]} | max={sorted_pairs[-1]} | "
            f"imbalance_ratio={ratio:.2f}x | 3 terjarang={sorted_pairs[:3]}"
        )

        x = np.arange(len(classes))
        w = 0.42
        ax.bar(x - w / 2, [v / t_total * 100 for v in t_vals], w, label="Train (%)")
        ax.bar(x + w / 2, [v / v_total * 100 for v in v_vals], w, label="Validation (%)")
        ax.set_title(f"Distribusi {attr} (Persentase dari label tersedia)")
        ax.set_xticks(x)
        ax.set_xticklabels(classes, rotation=30, ha="right")
        ax.set_ylabel("Persen (%)")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    fig.savefig(out_dir / "label_distribution_train_val.png", dpi=150)
    plt.close(fig)
    pd.DataFrame(freq_rows).to_csv(out_dir / "label_frequencies.csv", index=False)

    # 7. Cek kombinasi atribut baru di validation (DL1 v2 compositional shift)
    print("\n--- Kombinasi Atribut Baru di Validation ---")
    t_cols = {a: clean_attr_series(train_df[a]) for a in ATTR_COLS}
    v_cols = {a: clean_attr_series(val_df[a]) for a in ATTR_COLS}

    t_complete_mask = t_cols["category"].notna() & t_cols["color"].notna() & t_cols["pattern"].notna()
    train_triples = set(
        zip(
            t_cols["category"][t_complete_mask],
            t_cols["color"][t_complete_mask],
            t_cols["pattern"][t_complete_mask],
        )
    )
    val_triples_list = list(zip(v_cols["category"], v_cols["color"], v_cols["pattern"]))
    val_triples_unique = set(val_triples_list)
    unseen_triples = val_triples_unique - train_triples
    unseen_val_rows = sum(1 for t in val_triples_list if t not in train_triples)
    print(
        f"Baris train lengkap (3 label): {int(t_complete_mask.sum()):,} / {len(train_df):,}"
    )
    print(
        f"Kombinasi 3-atribut unik: train={len(train_triples)}, val={len(val_triples_unique)}, "
        f"baru di val={len(unseen_triples)} ({unseen_val_rows:,} baris val / "
        f"{unseen_val_rows / len(val_df) * 100:.2f}%)"
    )

    pair_stats = {}
    for a, b in [("category", "color"), ("category", "pattern"), ("color", "pattern")]:
        pmask = t_cols[a].notna() & t_cols[b].notna()
        t_pairs = set(zip(t_cols[a][pmask], t_cols[b][pmask]))
        v_pairs_list = list(zip(v_cols[a], v_cols[b]))
        unseen_p = set(v_pairs_list) - t_pairs
        unseen_p_rows = sum(1 for p in v_pairs_list if p not in t_pairs)
        pair_stats[f"{a}+{b}"] = {
            "unseen_unique": len(unseen_p),
            "unseen_val_rows": unseen_p_rows,
        }
        print(
            f"  Pasangan ({a}, {b}): baru={len(unseen_p)} unik ({unseen_p_rows:,} baris val)"
        )

    # 8. Visualisasi sampel gambar + cek ukuran/mode JPEG asli
    if args.only_first_shard:
        sample_pool = train_df[
            train_df["shard"].str.replace("\\", "/", regex=False).str.endswith("000.zip")
        ].copy()
        pool_label = "train (000.zip)"
    else:
        sample_pool = train_df.copy()
        pool_label = "train (seluruh shard)"

    print(f"\n--- Verifikasi Gambar & Visualisasi ({pool_label}) ---")
    sample_n = min(12, len(sample_pool))
    sampled_df = sample_pool.sample(n=sample_n, random_state=args.seed).reset_index(drop=True)
    raw_ds = DL1Dataset(sampled_df, data_dir=data_dir, label_maps=label_maps, transform=None)

    fig, axes = plt.subplots(3, 4, figsize=(14, 11))
    sizes, modes = set(), set()
    for i, ax in enumerate(axes.flat):
        if i >= sample_n:
            ax.axis("off")
            continue
        item = raw_ds[i]
        img = item["image"]
        sizes.add(img.size)
        modes.add(img.mode)
        row = sampled_df.iloc[i]
        cat = normalize_text(row["category"]) or "<KOSONG>"
        col = normalize_text(row["color"]) or "<KOSONG>"
        pat = normalize_text(row["pattern"]) or "<KOSONG>"
        ax.imshow(img)
        ax.set_title(f"{item['image_id']}\n{cat} | {col} | {pat}", fontsize=9)
        ax.axis("off")

    plt.tight_layout()
    fig.savefig(out_dir / "sample_grid_train.png", dpi=130)
    plt.close(fig)
    print(f"Ukuran asli sampel: {sizes} | mode warna: {modes}")

    # 9. Smoke test PyTorch DataLoader
    print("\n--- Smoke Test DataLoader PyTorch ---")
    tf = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
        ]
    )
    smoke_df = (
        train_df[train_df["shard"].str.replace("\\", "/", regex=False).str.endswith("000.zip")]
        .reset_index(drop=True)
    )
    smoke_ds = DL1Dataset(smoke_df, data_dir=data_dir, label_maps=label_maps, transform=tf)
    loader = DataLoader(
        smoke_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )
    batch = next(iter(loader))
    imgs = batch["image"]
    print(
        f"Batch train shape={tuple(imgs.shape)}, dtype={imgs.dtype}, "
        f"min={imgs.min().item():.3f}, max={imgs.max().item():.3f}"
    )
    for attr in ATTR_COLS:
        vals = batch[attr]
        n_ign = int((vals == IGNORE_INDEX).sum().item())
        print(f"  {attr:<8}: {vals.tolist()} (ignore_index={IGNORE_INDEX}: {n_ign})")

    # Smoke test 1 batch dari test.csv (tanpa label)
    test_sample_df = test_df.head(min(4, len(test_df))).reset_index(drop=True)
    test_ds = DL1Dataset(test_sample_df, data_dir=data_dir, transform=tf, is_test=True)
    test_batch = next(iter(DataLoader(test_ds, batch_size=len(test_sample_df), shuffle=False)))
    print(
        f"Batch test  shape={tuple(test_batch['image'].shape)}, "
        f"ids={test_batch['image_id']}"
    )

    # Simpan ringkasan JSON
    summary = {
        "n_train": len(train_df),
        "n_val": len(val_df),
        "n_test": len(test_df),
        "n_zips": len(zip_files),
        "n_classes": {a: len(label_maps[a]) for a in ATTR_COLS},
        "missing_labels": missing_summary,
        "train_complete_rows": int(t_complete_mask.sum()),
        "unseen_val_triples_unique": len(unseen_triples),
        "unseen_val_triples_rows": unseen_val_rows,
        "unseen_val_pairs": pair_stats,
        "only_first_shard_mode": args.only_first_shard,
    }
    with open(out_dir / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\nSelesai! Hasil EDA tersimpan di: {out_dir.resolve()}")


if __name__ == "__main__":
    main()