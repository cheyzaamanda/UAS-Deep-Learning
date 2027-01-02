from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from torchvision import transforms

from image_model import DL2ImageEncoder, load_dl1_checkpoint_flexible
from labels import (
    CANONICAL_LABELS,
    DL2_ATTRS,
    DL2ImageDataset,
    parse_descriptions_df,
    save_embs_npz,
)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

ATTR_LOSS_WEIGHTS = {
    "category": 1.0,
    "color": 1.5,
    "pattern": 1.2,
    "sleeve": 1.0,
    "pocket": 1.5,
}

CONFUSING_COLOR_PAIRS = [
    ("putih", "krem"),
    ("hitam", "navy"),
    ("biru", "navy"),
    ("hijau", "zaitun"),
    ("hijau", "toska"),
    ("zaitun", "toska"),
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_dir(path_str: str, expected_name: str) -> Path:
    p = Path(path_str).resolve()
    return p if p.name == expected_name else p / expected_name


def build_transforms(img_size: int):
    # Sengaja TANPA ColorJitter kuat & TANPA crop agresif agar warna tipis, lengan, dan saku tempel utuh
    train_tf = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomAffine(degrees=6, translate=(0.03, 0.03), scale=(0.94, 1.04)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    return train_tf, eval_tf


def compute_class_weights(series: pd.Series, classes: list[str], power: float = 0.5) -> torch.Tensor:
    counts = np.array([max(int((series == c).sum()), 1) for c in classes], dtype=np.float64)
    w = (counts.sum() / (len(classes) * counts)) ** power
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32)


@torch.no_grad()
def evaluate_internal(model: DL2ImageEncoder, loader: DataLoader, device: torch.device, use_amp: bool) -> dict:
    model.eval()
    preds = {a: [] for a in DL2_ATTRS}
    targets = {a: [] for a in DL2_ATTRS}

    for batch in loader:
        imgs = batch["image"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
            outputs = model(imgs)
        for a in DL2_ATTRS:
            preds[a].append(outputs[a].argmax(dim=-1).cpu().numpy())
            targets[a].append(batch[a].numpy())

    metrics: dict = {}
    f1_list = []
    exact_mask = None
    for a in DL2_ATTRS:
        y_pred = np.concatenate(preds[a])
        y_true = np.concatenate(targets[a])
        f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        acc = float((y_pred == y_true).mean())
        metrics[f"{a}_macro_f1"] = round(f1, 5)
        metrics[f"{a}_acc"] = round(acc, 5)
        f1_list.append(f1)
        hit = y_pred == y_true
        exact_mask = hit if exact_mask is None else (exact_mask & hit)

    metrics["mean_macro_f1_5attr"] = round(float(np.mean(f1_list)), 5)
    metrics["exact_5attr_acc"] = round(float(exact_mask.mean()), 5)

    # Ringkas kebingungan pasangan warna kritis pada internal val
    c_true = np.concatenate(targets["color"])
    c_pred = np.concatenate(preds["color"])
    c_l2i = {lbl: i for i, lbl in enumerate(CANONICAL_LABELS["color"])}
    pair_errs = {}
    for a_lbl, b_lbl in CONFUSING_COLOR_PAIRS:
        ia, ib = c_l2i[a_lbl], c_l2i[b_lbl]
        ab = int(((c_true == ia) & (c_pred == ib)).sum())
        ba = int(((c_true == ib) & (c_pred == ia)).sum())
        pair_errs[f"{a_lbl}<->{b_lbl}"] = ab + ba
    metrics["color_pair_confusions"] = pair_errs
    return metrics


@torch.no_grad()
def extract_split(
    model: DL2ImageEncoder,
    gal_df: pd.DataFrame,
    dl1_dir: Path,
    eval_tf,
    device: torch.device,
    mode: str,
    batch_size: int,
    num_workers: int,
    use_amp: bool,
    temperature: float = 1.0,
) -> tuple[list[str], np.ndarray]:
    ds = DL2ImageDataset(
        df=gal_df,
        dl1_dir=dl1_dir,
        transform=eval_tf,
        include_labels=False,
        max_open_zips=128,
    )
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
    )
    model.eval()
    all_ids: list[str] = []
    all_vecs: list[np.ndarray] = []
    t0 = time.time()
    for step, batch in enumerate(loader, 1):
        imgs = batch["image"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
            if mode == "features":
                vec = model.extract_features(imgs)
            elif mode == "probs":
                vec = model.predict_probs_concat(imgs, temperature=temperature)
            elif mode == "logits":
                vec = model.predict_logits_concat(imgs)
            else:
                raise ValueError(f"Mode ekstraksi tidak dikenal: {mode}")
        all_vecs.append(vec.float().cpu().numpy())
        all_ids.extend(batch["product_id"])
        if step % 200 == 0 or step == len(loader):
            print(f"    [{mode}] {step}/{len(loader)} batch ({time.time()-t0:.1f}s)")

    embs = np.concatenate(all_vecs, axis=0).astype(np.float32)
    if np.isnan(embs).any() or np.isinf(embs).any():
        raise ValueError(f"Ditemukan NaN/Inf pada embedding mode={mode}!")
    return all_ids, embs


def main() -> None:
    parser = argparse.ArgumentParser(description="DL2 5-Attribute ConvNeXt-Tiny Trainer & Gallery Extractor")
    parser.add_argument("--dl1-dir", type=str, required=True)
    parser.add_argument("--dl2-dir", type=str, required=True)
    parser.add_argument("--dl1-ckpt", type=str, default=None, help="Path exp3_best_model.pt DL1")
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--eval-batch-size", type=int, default=256)
    parser.add_argument("--lr-backbone", type=float, default=5e-5)
    parser.add_argument("--lr-head", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--val-frac", type=float, default=0.05)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--extract-dl1-frozen", action="store_true", help="Ekstrak fitur 768-dim DL1 frozen (exp1)")
    parser.add_argument("--extract-only", action="store_true", help="Lewati training, hanya ekstrak dari --ckpt")
    parser.add_argument("--ckpt", type=str, default=None, help="Checkpoint dl2_img_best.pt untuk --extract-only")
    parser.add_argument("--skip-extract", action="store_true")
    parser.add_argument("--save-logits", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    dl1_dir = resolve_dir(args.dl1_dir, "DL1_Mahasiswa")
    dl2_dir = resolve_dir(args.dl2_dir, "DL2_Mahasiswa")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _, eval_tf = build_transforms(args.img_size)
    train_tf, _ = build_transforms(args.img_size)

    g_train = pd.read_csv(dl2_dir / "galeri_train.csv", dtype=str, keep_default_na=False)
    g_val = pd.read_csv(dl2_dir / "galeri_validation.csv", dtype=str, keep_default_na=False)
    g_test = pd.read_csv(dl2_dir / "galeri_test.csv", dtype=str, keep_default_na=False)

    # MODE 1: Ekstrak fitur 768-dim frozen dari DL1 exp3_best_model.pt (untuk exp1 baseline)
    if args.extract_dl1_frozen:
        if not args.dl1_ckpt:
            raise ValueError("--dl1-ckpt wajib diisi untuk --extract-dl1-frozen")
        print("=== Ekstraksi Fitur DL1 Frozen (768-dim) untuk exp1 Baseline ===")
        model_dl1 = DL2ImageEncoder(model_name="convnext_tiny", pretrained=False)
        load_dl1_checkpoint_flexible(model_dl1, args.dl1_ckpt)
        model_dl1.to(device)
        for sp_name, g_df in [("train", g_train), ("validation", g_val), ("test", g_test)]:
            print(f"  -> Split {sp_name} ({len(g_df):,} gambar)")
            ids, embs = extract_split(
                model_dl1, g_df, dl1_dir, eval_tf, device,
                mode="features", batch_size=args.eval_batch_size,
                num_workers=args.num_workers, use_amp=use_amp,
            )
            save_path = out_dir / f"gallery_dl1_frozen_{sp_name}_embs.npz"
            save_embs_npz(save_path, "product_ids", ids, embs)
            print(f"     Tersimpan: {save_path} | shape={embs.shape}")
        return

    best_ckpt_path = Path(args.ckpt) if args.ckpt else (out_dir / "dl2_img_best.pt")

    # MODE 2: Training 5-attribute ConvNeXt-Tiny (dari deskripsi_train.csv saja — zero val leakage)
    if not args.extract_only:
        desc_df = pd.read_csv(dl2_dir / "deskripsi_train.csv", dtype=str, keep_default_na=False)
        parsed = parse_descriptions_df(desc_df)
        full_df = g_train.merge(parsed, on="product_id", how="inner")
        if len(full_df) != len(g_train):
            raise ValueError(f"Mismatch merge deskripsi_train vs galeri_train: {len(full_df)} vs {len(g_train)}")

        strat_key = full_df["color"] + "__" + full_df["pocket"]
        tr_df, va_df = train_test_split(
            full_df, test_size=args.val_frac, stratify=strat_key, random_state=args.seed
        )
        tr_df = tr_df.reset_index(drop=True)
        va_df = va_df.reset_index(drop=True)
        print(f"Internal split DL2 Image Encoder: train={len(tr_df):,} | internal_val={len(va_df):,}")

        tr_ds = DL2ImageDataset(tr_df, dl1_dir, transform=train_tf, include_labels=True, max_open_zips=128)
        va_ds = DL2ImageDataset(va_df, dl1_dir, transform=eval_tf, include_labels=True, max_open_zips=128)
        tr_loader = DataLoader(
            tr_ds, batch_size=args.batch_size, shuffle=True,
            num_workers=args.num_workers, pin_memory=True,
            persistent_workers=(args.num_workers > 0), drop_last=True,
        )
        va_loader = DataLoader(
            va_ds, batch_size=args.eval_batch_size, shuffle=False,
            num_workers=args.num_workers, pin_memory=True,
            persistent_workers=(args.num_workers > 0),
        )

        model = DL2ImageEncoder(model_name="convnext_tiny", pretrained=(args.dl1_ckpt is None))
        if args.dl1_ckpt:
            load_dl1_checkpoint_flexible(model, args.dl1_ckpt)
        model.to(device)

        # Mild inverse-sqrt frequency weights agar rare colors terangkat tanpa merusak kalibrasi probabilitas
        criteria = {}
        for a in DL2_ATTRS:
            cw = compute_class_weights(tr_df[a], CANONICAL_LABELS[a], power=0.5).to(device)
            criteria[a] = nn.CrossEntropyLoss(weight=cw)

        optimizer = torch.optim.AdamW(
            [
                {"params": model.backbone.parameters(), "lr": args.lr_backbone},
                {"params": model.heads.parameters(), "lr": args.lr_head},
            ],
            weight_decay=args.weight_decay,
        )
        total_steps = args.epochs * len(tr_loader)
        warmup_steps = max(int(0.05 * total_steps), 1)

        def lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
            return max(0.05, 0.5 * (1.0 + np.cos(np.pi * progress)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        best_score = -1.0
        history = []

        for epoch in range(1, args.epochs + 1):
            model.train()
            t0 = time.time()
            running_loss = 0.0
            for step, batch in enumerate(tr_loader, 1):
                imgs = batch["image"].to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
                    outs = model(imgs)
                    loss = 0.0
                    for a in DL2_ATTRS:
                        tgt = batch[a].to(device, non_blocking=True)
                        loss = loss + ATTR_LOSS_WEIGHTS[a] * criteria[a](outs[a], tgt)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                running_loss += float(loss.item())

                if step % 250 == 0 or step == len(tr_loader):
                    avg_l = running_loss / step
                    print(f"  Epoch {epoch}/{args.epochs} | step {step}/{len(tr_loader)} | loss={avg_l:.4f} ({time.time()-t0:.1f}s)")

            val_metrics = evaluate_internal(model, va_loader, device, use_amp)
            val_metrics["epoch"] = epoch
            val_metrics["train_loss"] = round(running_loss / len(tr_loader), 5)
            val_metrics["elapsed_s"] = round(time.time() - t0, 1)
            history.append(val_metrics)
            print(f"  [VAL E{epoch}] {json.dumps(val_metrics)}")

            if val_metrics["mean_macro_f1_5attr"] > best_score:
                best_score = val_metrics["mean_macro_f1_5attr"]
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "label_maps": CANONICAL_LABELS,
                        "model_name": "convnext_tiny",
                        "img_size": args.img_size,
                        "best_epoch": epoch,
                        "val_metrics": val_metrics,
                    },
                    best_ckpt_path,
                )
                print(f"  *** Saved BEST checkpoint -> {best_ckpt_path} (mean_f1_5attr={best_score:.5f})")

        (out_dir / "dl2_img_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    if args.skip_extract:
        return

    # MODE 3: Ekstrak embedding 41-dim dari dl2_img_best.pt
    print(f"=== Ekstraksi Embedding Galeri 41-dim dari {best_ckpt_path} ===")
    ckpt = torch.load(str(best_ckpt_path), map_location="cpu", weights_only=False)
    model = DL2ImageEncoder(model_name=ckpt.get("model_name", "convnext_tiny"), pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)

    for sp_name, g_df in [("train", g_train), ("validation", g_val), ("test", g_test)]:
        print(f"  -> Split {sp_name} ({len(g_df):,} gambar)")
        ids, probs = extract_split(
            model, g_df, dl1_dir, eval_tf, device,
            mode="probs", batch_size=args.eval_batch_size,
            num_workers=args.num_workers, use_amp=use_amp,
        )
        p_path = out_dir / f"gallery_dl2_5attr_{sp_name}_embs.npz"
        save_embs_npz(p_path, "product_ids", ids, probs)
        print(f"     Tersimpan: {p_path} | shape={probs.shape}")

        if args.save_logits:
            ids_l, logits = extract_split(
                model, g_df, dl1_dir, eval_tf, device,
                mode="logits", batch_size=args.eval_batch_size,
                num_workers=args.num_workers, use_amp=use_amp,
            )
            l_path = out_dir / f"gallery_dl2_5attr_{sp_name}_logits.npz"
            save_embs_npz(l_path, "product_ids", ids_l, logits)
            print(f"     Tersimpan: {l_path} | shape={logits.shape}")


if __name__ == "__main__":
    main()