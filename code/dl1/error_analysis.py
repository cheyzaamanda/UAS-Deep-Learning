from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from .dataset import ATTR_COLS, DL1Dataset, load_label_maps, normalize_text
except ImportError:
    from dataset import ATTR_COLS, DL1Dataset, load_label_maps, normalize_text


def calc_subset_stats(df: pd.DataFrame, label_maps: dict[str, list[str]]) -> dict:
    out: dict = {"n_rows": int(len(df))}
    if len(df) == 0:
        return out

    exact = np.ones(len(df), dtype=bool)
    f1_all = []
    acc_all = []
    for attr in ATTR_COLS:
        yt = df[f"{attr}_true"].to_numpy()
        yp = df[f"{attr}_pred"].to_numpy()
        matches = yt == yp
        exact &= matches
        acc = float(matches.mean())
        acc_all.append(acc)

        f1s = []
        for c in label_maps[attr]:
            present = ((yt == c) | (yp == c)).any()
            if not present:
                continue
            tp = float(((yt == c) & (yp == c)).sum())
            fp = float(((yt != c) & (yp == c)).sum())
            fn = float(((yt == c) & (yp != c)).sum())
            denom = 2.0 * tp + fp + fn
            f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
        mf1 = float(np.mean(f1s)) if f1s else 0.0
        f1_all.append(mf1)
        out[f"{attr}_acc"] = round(acc, 6)
        out[f"{attr}_macro_f1_present"] = round(mf1, 6)

    out["mean_acc"] = round(float(np.mean(acc_all)), 6)
    out["mean_macro_f1_present"] = round(float(np.mean(f1_all)), 6)
    out["exact_match_3of3"] = round(float(exact.mean()), 6)
    return out


def plot_confusion_matrix(
    cm: np.ndarray, class_names: list[str], title: str, save_path: Path
) -> None:
    fig, ax = plt.subplots(figsize=(max(7, len(class_names) * 0.7), max(6, len(class_names) * 0.6)))
    im = ax.imshow(cm, cmap="Blues", aspect="auto")
    ax.set_title(title)
    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names, rotation=40, ha="right", fontsize=9)
    ax.set_yticklabels(class_names, fontsize=9)
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Label Asli")

    vmax = max(int(cm.max()), 1)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = int(cm[i, j])
            if val > 0:
                ax.text(
                    j,
                    i,
                    str(val),
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white" if val > vmax * 0.5 else "black",
                )

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_pair_examples(
    merged_val: pd.DataFrame,
    data_dir: Path,
    attr: str,
    label_a: str,
    label_b: str,
    save_path: Path,
    per_dir: int = 6,
    seed: int = 42,
) -> int:
    ab = merged_val[(merged_val[f"{attr}_true"] == label_a) & (merged_val[f"{attr}_pred"] == label_b)]
    ba = merged_val[(merged_val[f"{attr}_true"] == label_b) & (merged_val[f"{attr}_pred"] == label_a)]

    parts = []
    if len(ab) > 0:
        parts.append(ab.sample(n=min(per_dir, len(ab)), random_state=seed))
    if len(ba) > 0:
        parts.append(ba.sample(n=min(per_dir, len(ba)), random_state=seed))
    if not parts:
        return 0

    sample_df = pd.concat(parts, ignore_index=True)
    raw_ds = DL1Dataset(sample_df, data_dir=data_dir, transform=None, is_test=True, max_open_zips=32)

    n = len(sample_df)
    cols = min(4, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.4, rows * 3.6))
    axes_flat = list(np.atleast_1d(axes).flat)

    other_attrs = [a for a in ATTR_COLS if a != attr]
    for i, ax in enumerate(axes_flat):
        if i >= n:
            ax.axis("off")
            continue
        item = raw_ds[i]
        r = sample_df.iloc[i]
        other_txt = " | ".join(f"{r[f'{oa}_true']}" for oa in other_attrs)
        ax.imshow(item["image"])
        ax.set_title(
            f"{item['image_id']} ({attr})\nTrue: {r[f'{attr}_true']} | Pred: {r[f'{attr}_pred']}\n[{other_txt}]",
            fontsize=8.5,
        )
        ax.axis("off")

    fig.suptitle(
        f"Salah Klasifikasi {attr}: {label_a} <-> {label_b} "
        f"(total: {label_a}->{label_b}={len(ab)}, {label_b}->{label_a}={len(ba)})",
        fontsize=11,
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(save_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return n


def main() -> None:
    parser = argparse.ArgumentParser(description="Error Analysis & Metric Comparison DL1")
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--runs-dir", type=str, default="/kaggle/working/dl1_runs")
    parser.add_argument("--winner-run", type=str, default="exp3_ablation_convnext_full_weighted_ce")
    parser.add_argument("--output-dir", type=str, default="/kaggle/working/dl1_error_analysis")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    runs_dir = Path(args.runs_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    label_maps = load_label_maps(data_dir / "label.csv")
    train_df = pd.read_csv(data_dir / "train.csv", dtype=str, keep_default_na=False)
    val_df = pd.read_csv(data_dir / "validation.csv", dtype=str, keep_default_na=False)
    val_df["image_id"] = val_df["image_id"].str.strip()

    # 1. Rekap semua eksperimen exp*
    summaries: dict[str, dict] = {}
    comp_rows = []
    for p in sorted(runs_dir.glob("exp*/metrics_summary.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        name = d["run_name"]
        summaries[name] = d
        m = d["best_val_metrics"]
        vp_path = p.parent / "val_predictions.csv"
        exact_match = None
        if vp_path.exists():
            vp = pd.read_csv(vp_path, dtype=str, keep_default_na=False)
            ex = (
                (vp["category_true"] == vp["category_pred"])
                & (vp["color_true"] == vp["color_pred"])
                & (vp["pattern_true"] == vp["pattern_pred"])
            )
            exact_match = round(float(ex.mean()), 6)
        comp_rows.append(
            {
                "run_name": name,
                "best_epoch": d["best_epoch"],
                "mean_macro_f1": m["mean_macro_f1"],
                "mean_weighted_f1": m["mean_weighted_f1"],
                "mean_accuracy": m["mean_accuracy"],
                "exact_match_3of3": exact_match,
                "cat_macro_f1": m["per_attribute"]["category"]["macro_f1"],
                "col_macro_f1": m["per_attribute"]["color"]["macro_f1"],
                "pat_macro_f1": m["per_attribute"]["pattern"]["macro_f1"],
                "training_time_min": d["training_time_min"],
                "gpu_name": d["hardware"]["gpu_name"],
            }
        )

    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(out_dir / "metric_comparison_table.csv", index=False)

    # 2. F1 per kelas + frekuensi train (cek efek weighted_ce ke label langka vs umum)
    train_counts = {
        a: train_df[a].map(normalize_text).dropna().value_counts().to_dict()
        for a in ATTR_COLS
    }
    pc_rows = []
    for attr in ATTR_COLS:
        for lbl in label_maps[attr]:
            row = {
                "attribute": attr,
                "label": lbl,
                "train_count": int(train_counts[attr].get(lbl, 0)),
                "val_support": int(
                    summaries[args.winner_run]["best_val_metrics"]["per_attribute"][attr]["per_class"][lbl]["support"]
                ),
            }
            for rname, d in summaries.items():
                short = rname.split("_")[0]
                row[f"f1_{short}"] = d["best_val_metrics"]["per_attribute"][attr]["per_class"][lbl]["f1"]
            if "f1_exp2" in row and "f1_exp3" in row:
                row["delta_exp3_minus_exp2"] = round(row["f1_exp3"] - row["f1_exp2"], 6)
            pc_rows.append(row)

    pc_df = pd.DataFrame(pc_rows)
    pc_df.to_csv(out_dir / "per_class_f1_summary.csv", index=False)

    # 3. Winner predictions + seen vs unseen 3-attribute combinations
    winner_dir = runs_dir / args.winner_run
    win_pred = pd.read_csv(winner_dir / "val_predictions.csv", dtype=str, keep_default_na=False)
    win_pred["image_id"] = win_pred["image_id"].str.strip()
    merged_val = win_pred.merge(val_df[["image_id", "shard"]], on="image_id", how="left")

    t_cols = {a: train_df[a].map(normalize_text) for a in ATTR_COLS}
    t_complete = t_cols["category"].notna() & t_cols["color"].notna() & t_cols["pattern"].notna()
    train_triples = set(
        zip(
            t_cols["category"][t_complete],
            t_cols["color"][t_complete],
            t_cols["pattern"][t_complete],
        )
    )
    merged_val["is_unseen_triple"] = [
        (r.category_true, r.color_true, r.pattern_true) not in train_triples
        for r in merged_val.itertuples(index=False)
    ]
    seen_stats = calc_subset_stats(merged_val[~merged_val["is_unseen_triple"]], label_maps)
    unseen_stats = calc_subset_stats(merged_val[merged_val["is_unseen_triple"]], label_maps)

    # 4. Confusion matrices & top confused pairs (directional & bidirectional)
    win_meta = summaries[args.winner_run]["best_val_metrics"]["per_attribute"]
    bidir_all = []
    dir_by_attr = {}

    for attr in ATTR_COLS:
        classes = label_maps[attr]
        cm = np.asarray(win_meta[attr]["confusion_matrix"], dtype=np.int64)
        plot_confusion_matrix(
            cm,
            classes,
            f"Confusion Matrix — {attr} ({args.winner_run})",
            out_dir / f"confusion_matrix_{attr}.png",
        )

        dir_pairs = []
        n = len(classes)
        for i in range(n):
            for j in range(n):
                if i != j and cm[i, j] > 0:
                    dir_pairs.append(
                        {"true": classes[i], "pred": classes[j], "count": int(cm[i, j])}
                    )
        dir_pairs.sort(key=lambda x: x["count"], reverse=True)
        dir_by_attr[attr] = dir_pairs[:10]

        for i in range(n):
            for j in range(i + 1, n):
                c_ij = int(cm[i, j])
                c_ji = int(cm[j, i])
                tot = c_ij + c_ji
                if tot > 0:
                    bidir_all.append(
                        {
                            "attribute": attr,
                            "label_a": classes[i],
                            "label_b": classes[j],
                            "a_to_b": c_ij,
                            "b_to_a": c_ji,
                            "total_confused": tot,
                        }
                    )

    bidir_all.sort(key=lambda x: x["total_confused"], reverse=True)

    # Simpan visual contoh gambar untuk top 3 pasangan dua arah paling sering tertukar
    saved_grids = []
    for idx, pair in enumerate(bidir_all[:3], start=1):
        gpath = out_dir / f"error_examples_pair_{idx}_{pair['attribute']}_{pair['label_a']}_{pair['label_b']}.png"
        n_img = plot_pair_examples(
            merged_val,
            data_dir=data_dir,
            attr=pair["attribute"],
            label_a=pair["label_a"],
            label_b=pair["label_b"],
            save_path=gpath,
            per_dir=6,
        )
        saved_grids.append({"file": gpath.name, "n_images": n_img, **pair})

    # Simpan contoh kesalahan per kelas untuk rare pattern vs common pattern
    report_lines = []
    report_lines.append("=== PERBANDINGAN METRIK ANTAR EKSPERIMEN ===")
    report_lines.append(comp_df.to_string(index=False))
    report_lines.append("\n=== GENERALISASI KOMBINASI 3-ATRIBUT BARU (DL1 v2) ===")
    report_lines.append(f"Seen combos   : {seen_stats}")
    report_lines.append(f"Unseen combos : {unseen_stats}")
    report_lines.append("\n=== TOP 10 PASANGAN LABEL PALING SERING TERTUKAR (DUA ARAH) ===")
    for p in bidir_all[:10]:
        report_lines.append(
            f"  {p['attribute']:<8} | {p['label_a']} <-> {p['label_b']}: "
            f"total={p['total_confused']} ({p['label_a']}->{p['label_b']}={p['a_to_b']}, "
            f"{p['label_b']}->{p['label_a']}={p['b_to_a']})"
        )

    if "delta_exp3_minus_exp2" in pc_df.columns:
        report_lines.append("\n=== PERUBAHAN F1 PER KELAS (exp3 weighted_ce - exp2 ce) ===")
        for attr in ATTR_COLS:
            sub = pc_df[pc_df["attribute"] == attr].sort_values("train_count")
            report_lines.append(f"\n[{attr}] (diurutkan dari paling langka ke paling umum)")
            cols_show = ["label", "train_count", "val_support", "f1_exp2", "f1_exp3", "delta_exp3_minus_exp2"]
            report_lines.append(sub[cols_show].to_string(index=False))

    # Contoh kesalahan validasi untuk total jumlah salah
    n_err = {}
    for attr in ATTR_COLS:
        n_err[attr] = int((merged_val[f"{attr}_true"] != merged_val[f"{attr}_pred"]).sum())
    report_lines.append(f"\n=== TOTAL KESALAHAN DI VALIDASI (15.000 gambar) ===\n{n_err}")

    summary_text = "\n".join(report_lines)
    (out_dir / "error_analysis_summary.txt").write_text(summary_text, encoding="utf-8")

    with open(out_dir / "top_confusions.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "winner_run": args.winner_run,
                "seen_combos": seen_stats,
                "unseen_combos": unseen_stats,
                "total_errors": n_err,
                "top_bidirectional_pairs": bidir_all[:15],
                "top_directional_by_attribute": dir_by_attr,
                "saved_error_grids": saved_grids,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    print(summary_text)
    print(f"\nOutput error analysis tersimpan di: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
