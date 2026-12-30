from __future__ import annotations

import argparse
import contextlib
import json
import os
import platform
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torch.utils.data import DataLoader
from torchvision import transforms

try:
    from .dataset import (
        ATTR_COLS,
        IGNORE_INDEX,
        DL1Dataset,
        load_label_maps,
        normalize_text,
    )
    from .metrics import compute_multitask_metrics, format_metrics_table, top_confused_pairs
    from .model import SUPPORTED_BACKBONES, MultiTaskAttributeModel
except ImportError:
    from dataset import (
        ATTR_COLS,
        IGNORE_INDEX,
        DL1Dataset,
        load_label_maps,
        normalize_text,
    )
    from metrics import compute_multitask_metrics, format_metrics_table, top_confused_pairs
    from model import SUPPORTED_BACKBONES, MultiTaskAttributeModel

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


class _DummyScaler:
    def scale(self, loss: torch.Tensor) -> torch.Tensor:
        return loss

    def unscale_(self, optimizer: torch.optim.Optimizer) -> None:
        pass

    def step(self, optimizer: torch.optim.Optimizer) -> None:
        optimizer.step()

    def update(self) -> None:
        pass


def make_grad_scaler(use_amp: bool):
    if not use_amp:
        return _DummyScaler()
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=True)
    return torch.cuda.amp.GradScaler(enabled=True)


def get_autocast_ctx(use_amp: bool):
    if not use_amp:
        return contextlib.nullcontext()
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=True)
    return torch.cuda.amp.autocast(enabled=True)


def build_transforms(img_size: int, is_train: bool, use_aug: bool = True):
    if is_train and use_aug:
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(
                    img_size, scale=(0.8, 1.0), ratio=(0.9, 1.1)
                ),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(
                    brightness=0.1, contrast=0.1, saturation=0.0, hue=0.0
                ),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
                transforms.RandomErasing(
                    p=0.25, scale=(0.02, 0.12), ratio=(0.3, 3.3), value="random"
                ),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def compute_class_weights_from_train(
    train_df: pd.DataFrame,
    label_maps: dict[str, list[str]],
    power: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Hitung bobot kelas strictly dari train.csv saja (tanpa melihat validation)."""
    weights: dict[str, torch.Tensor] = {}
    for attr in ATTR_COLS:
        classes = label_maps[attr]
        cleaned = train_df[attr].map(normalize_text).dropna()
        counts_map = cleaned.value_counts().to_dict()
        counts = np.array([max(int(counts_map.get(c, 0)), 1) for c in classes], dtype=np.float64)
        total = float(counts.sum())
        num_classes = len(classes)
        raw_w = (total / (num_classes * counts)) ** power
        norm_w = raw_w / raw_w.mean()
        weights[attr] = torch.tensor(norm_w, dtype=torch.float32)
    return weights


class MaskedMultiTaskLoss(nn.Module):
    def __init__(
        self,
        loss_type: str = "ce",
        class_weights: dict[str, torch.Tensor] | None = None,
        focal_gamma: float = 2.0,
        ignore_index: int = IGNORE_INDEX,
    ) -> None:
        super().__init__()
        if loss_type not in {"ce", "weighted_ce", "focal"}:
            raise ValueError("loss_type harus salah satu dari: ce, weighted_ce, focal")
        self.loss_type = loss_type
        self.focal_gamma = focal_gamma
        self.ignore_index = ignore_index
        self.class_weights = class_weights or {}

    def _single_attr_loss(
        self, logits: torch.Tensor, targets: torch.Tensor, attr: str
    ) -> tuple[torch.Tensor, bool]:
        logits_fp32 = logits.float()
        valid_mask = targets != self.ignore_index
        if not valid_mask.any():
            return logits_fp32.sum() * 0.0, False

        w = self.class_weights.get(attr)
        if w is not None:
            w = w.to(logits_fp32.device)

        if self.loss_type == "ce":
            return F.cross_entropy(logits_fp32, targets, ignore_index=self.ignore_index), True
        if self.loss_type == "weighted_ce":
            return (
                F.cross_entropy(
                    logits_fp32, targets, weight=w, ignore_index=self.ignore_index
                ),
                True,
            )

        # focal loss (hanya hitung posisi label valid)
        l_valid = logits_fp32[valid_mask]
        t_valid = targets[valid_mask]
        log_probs = F.log_softmax(l_valid, dim=-1)
        probs = log_probs.exp()
        ce = -log_probs.gather(dim=-1, index=t_valid.unsqueeze(1)).squeeze(1)
        pt = probs.gather(dim=-1, index=t_valid.unsqueeze(1)).squeeze(1)
        loss = ((1.0 - pt).clamp(min=0.0) ** self.focal_gamma) * ce
        if w is not None:
            loss = loss * w[t_valid]
        return loss.mean(), True

    def forward(
        self, logits_dict: dict[str, torch.Tensor], targets_dict: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, dict[str, float]]:
        attr_losses: dict[str, float] = {}
        active_tensors: list[torch.Tensor] = []

        for attr in ATTR_COLS:
            loss_val, is_active = self._single_attr_loss(
                logits_dict[attr], targets_dict[attr], attr
            )
            attr_losses[attr] = float(loss_val.detach().item())
            if is_active:
                active_tensors.append(loss_val)

        if not active_tensors:
            first_logits = logits_dict[ATTR_COLS[0]]
            return first_logits.float().sum() * 0.0, attr_losses

        total = sum(active_tensors) / len(active_tensors)
        return total, attr_losses


def train_one_epoch(
    model: MultiTaskAttributeModel,
    loader: DataLoader,
    criterion: MaskedMultiTaskLoss,
    optimizer: torch.optim.Optimizer,
    scaler,
    device: torch.device,
    use_amp: bool,
    grad_clip: float,
    log_every: int,
) -> dict[str, float]:
    model.train()
    running_total = 0.0
    running_attrs = {a: 0.0 for a in ATTR_COLS}
    n_steps = 0

    for step, batch in enumerate(loader, start=1):
        images = batch["image"].to(device, non_blocking=True)
        targets = {a: batch[a].to(device, non_blocking=True) for a in ATTR_COLS}

        optimizer.zero_grad(set_to_none=True)
        with get_autocast_ctx(use_amp):
            logits = model(images)
            loss, attr_losses = criterion(logits, targets)

        scaler.scale(loss).backward()
        if grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], max_norm=grad_clip
            )
        scaler.step(optimizer)
        scaler.update()

        running_total += float(loss.detach().item())
        for a in ATTR_COLS:
            running_attrs[a] += attr_losses[a]
        n_steps += 1

        if log_every > 0 and (step % log_every == 0 or step == len(loader)):
            print(
                f"    step {step:>4}/{len(loader)} | loss={running_total / n_steps:.4f} "
                f"(cat={running_attrs['category'] / n_steps:.3f}, "
                f"col={running_attrs['color'] / n_steps:.3f}, "
                f"pat={running_attrs['pattern'] / n_steps:.3f})",
                flush=True,
            )

    denom = max(n_steps, 1)
    result = {"loss": round(running_total / denom, 6)}
    for a in ATTR_COLS:
        result[f"loss_{a}"] = round(running_attrs[a] / denom, 6)
    return result


@torch.no_grad()
def evaluate(
    model: MultiTaskAttributeModel,
    loader: DataLoader,
    criterion: MaskedMultiTaskLoss,
    label_maps: dict[str, list[str]],
    device: torch.device,
    use_amp: bool,
) -> tuple[float, dict, pd.DataFrame]:
    model.eval()
    total_loss = 0.0
    n_steps = 0

    all_ids: list[str] = []
    all_targets = {a: [] for a in ATTR_COLS}
    all_preds = {a: [] for a in ATTR_COLS}

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        targets = {a: batch[a].to(device, non_blocking=True) for a in ATTR_COLS}

        with get_autocast_ctx(use_amp):
            logits = model(images)
            loss, _ = criterion(logits, targets)

        total_loss += float(loss.detach().item())
        n_steps += 1
        all_ids.extend(batch["image_id"])

        for a in ATTR_COLS:
            all_targets[a].append(targets[a].cpu().numpy())
            all_preds[a].append(logits[a].argmax(dim=-1).cpu().numpy())

    targets_np = {a: np.concatenate(all_targets[a], axis=0) for a in ATTR_COLS}
    preds_np = {a: np.concatenate(all_preds[a], axis=0) for a in ATTR_COLS}
    metrics = compute_multitask_metrics(targets_np, preds_np, label_maps)

    pred_rows = {"image_id": all_ids}
    for a in ATTR_COLS:
        idx_to_label = label_maps[a]
        pred_rows[f"{a}_true"] = [
            idx_to_label[i] if i != IGNORE_INDEX else "" for i in targets_np[a].tolist()
        ]
        pred_rows[f"{a}_pred"] = [idx_to_label[i] for i in preds_np[a].tolist()]
    pred_df = pd.DataFrame(pred_rows)

    return total_loss / max(n_steps, 1), metrics, pred_df


def maybe_subsample(
    df: pd.DataFrame, only_first_shard: bool, max_samples: int, seed: int
) -> tuple[pd.DataFrame, str]:
    method = "full"
    out = df.copy()
    if only_first_shard:
        mask = out["shard"].str.replace("\\", "/", regex=False).str.endswith("000.zip")
        out = out[mask].reset_index(drop=True)
        method = "only_first_shard (000.zip)"
    if max_samples > 0 and max_samples < len(out):
        out = out.sample(n=max_samples, random_state=seed).reset_index(drop=True)
        method = (
            f"{method} + random_sample({max_samples}, seed={seed})"
            if method != "full"
            else f"random_sample({max_samples}, seed={seed})"
        )
    return out, method


def get_hardware_info(device: torch.device) -> dict:
    info = {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "cpu_count": os.cpu_count(),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
    }
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description="Training DL1 Multi-Task Attribute Classifier")
    parser.add_argument("--data-dir", type=str, required=True, help="Path ke DL1_Mahasiswa")
    parser.add_argument("--run-name", type=str, required=True, help="Nama eksperimen")
    parser.add_argument("--output-dir", type=str, default="outputs/dl1_runs")

    parser.add_argument("--backbone", type=str, default="convnext_tiny", choices=SUPPORTED_BACKBONES)
    parser.add_argument("--no-pretrained", action="store_true", help="Nonaktifkan pretrained weights")
    parser.add_argument("--freeze-mode", type=str, default="full", choices=("frozen", "partial", "full"))
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--no-aug", action="store_true")

    parser.add_argument("--loss-type", type=str, default="ce", choices=("ce", "weighted_ce", "focal"))
    parser.add_argument("--class-weight-power", type=float, default=0.5)
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--focal-use-class-weights", action="store_true")

    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--lr-backbone", type=float, default=1e-4)
    parser.add_argument("--lr-head", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--log-every", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)

    # Flag khusus smoke test cepat
    parser.add_argument("--only-first-shard", action="store_true")
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-val-samples", type=int, default=0)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (device.type == "cuda") and (not args.no_amp)

    data_dir = Path(args.data_dir)
    run_dir = Path(args.output_dir) / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    hw_info = get_hardware_info(device)
    print(f"=== DL1 Training: {args.run_name} ===")
    print(f"Hardware  : {hw_info['gpu_name']} | AMP={use_amp} | torch={hw_info['torch_version']}")
    print(f"Data dir  : {data_dir}")
    print(f"Run dir   : {run_dir}")

    # Load CSV & label map
    label_maps = load_label_maps(data_dir / "label.csv")
    num_classes = {a: len(label_maps[a]) for a in ATTR_COLS}
    train_df_full = pd.read_csv(data_dir / "train.csv", dtype=str, keep_default_na=False)
    val_df_full = pd.read_csv(data_dir / "validation.csv", dtype=str, keep_default_na=False)

    train_df, train_sampling = maybe_subsample(
        train_df_full, args.only_first_shard, args.max_train_samples, args.seed
    )
    val_df, val_sampling = maybe_subsample(
        val_df_full, False, args.max_val_samples, args.seed
    )
    print(f"Train rows: {len(train_df):,} ({train_sampling})")
    print(f"Val rows  : {len(val_df):,} ({val_sampling})")

    # Build datasets & loaders
    train_ds = DL1Dataset(
        train_df,
        data_dir=data_dir,
        label_maps=label_maps,
        transform=build_transforms(args.img_size, is_train=True, use_aug=not args.no_aug),
        max_open_zips=128,
    )
    val_ds = DL1Dataset(
        val_df,
        data_dir=data_dir,
        label_maps=label_maps,
        transform=build_transforms(args.img_size, is_train=False, use_aug=False),
        max_open_zips=32,
    )

    gen = torch.Generator()
    gen.manual_seed(args.seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
        worker_init_fn=seed_worker,
        generator=gen,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
        worker_init_fn=seed_worker,
    )

    # Model
    model = MultiTaskAttributeModel(
        num_classes=num_classes,
        backbone_name=args.backbone,
        pretrained=not args.no_pretrained,
        freeze_mode=args.freeze_mode,
        dropout=args.dropout,
    ).to(device)
    trainable_summary = model.get_trainable_summary()
    print(
        f"Model     : {trainable_summary['backbone']} | weights={trainable_summary['weights_name']} | "
        f"freeze={trainable_summary['freeze_mode']} | "
        f"trainable={trainable_summary['trainable_params']:,}/{trainable_summary['total_params']:,} "
        f"({trainable_summary['trainable_pct']}%)"
    )

    # Loss (class weights dihitung strictly dari train_df)
    class_weights = None
    if args.loss_type == "weighted_ce" or (
        args.loss_type == "focal" and args.focal_use_class_weights
    ):
        class_weights = compute_class_weights_from_train(
            train_df, label_maps, power=args.class_weight_power
        )
        print(f"Class weights (power={args.class_weight_power}) aktif untuk: {args.loss_type}")

    criterion = MaskedMultiTaskLoss(
        loss_type=args.loss_type,
        class_weights=class_weights,
        focal_gamma=args.focal_gamma,
    )

    # Optimizer (differential LR)
    backbone_params = [p for p in model.backbone.parameters() if p.requires_grad]
    head_params = [p for p in model.heads.parameters() if p.requires_grad]
    param_groups = []
    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": args.lr_backbone})
    param_groups.append({"params": head_params, "lr": args.lr_head})

    optimizer = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(args.epochs, 1), eta_min=1e-6
    )
    scaler = make_grad_scaler(use_amp)

    best_score = -1.0
    best_epoch = 0
    best_metrics: dict = {}
    history: list[dict] = []

    t_start = time.time()
    for epoch in range(1, args.epochs + 1):
        ep_start = time.time()
        print(f"\n--- Epoch {epoch}/{args.epochs} ---")
        train_stats = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            use_amp=use_amp,
            grad_clip=args.grad_clip,
            log_every=args.log_every,
        )
        val_loss, val_metrics, val_pred_df = evaluate(
            model=model,
            loader=val_loader,
            criterion=criterion,
            label_maps=label_maps,
            device=device,
            use_amp=use_amp,
        )
        scheduler.step()
        ep_sec = time.time() - ep_start
        val_score = val_metrics["mean_macro_f1"]

        print(
            f"Epoch {epoch} selesai dalam {ep_sec:.1f}s | train_loss={train_stats['loss']:.4f} | "
            f"val_loss={val_loss:.4f} | val_mean_macro_f1={val_score:.4f} "
            f"(cat={val_metrics['per_attribute']['category']['macro_f1']:.4f}, "
            f"col={val_metrics['per_attribute']['color']['macro_f1']:.4f}, "
            f"pat={val_metrics['per_attribute']['pattern']['macro_f1']:.4f})",
            flush=True,
        )

        row = {
            "epoch": epoch,
            "epoch_sec": round(ep_sec, 2),
            "train_loss": train_stats["loss"],
            "train_loss_category": train_stats["loss_category"],
            "train_loss_color": train_stats["loss_color"],
            "train_loss_pattern": train_stats["loss_pattern"],
            "val_loss": round(val_loss, 6),
            "val_mean_macro_f1": val_score,
            "val_macro_f1_category": val_metrics["per_attribute"]["category"]["macro_f1"],
            "val_macro_f1_color": val_metrics["per_attribute"]["color"]["macro_f1"],
            "val_macro_f1_pattern": val_metrics["per_attribute"]["pattern"]["macro_f1"],
            "val_mean_accuracy": val_metrics["mean_accuracy"],
            "val_mean_weighted_f1": val_metrics["mean_weighted_f1"],
            "lr_head": optimizer.param_groups[-1]["lr"],
            "lr_backbone": optimizer.param_groups[0]["lr"] if backbone_params else 0.0,
        }
        history.append(row)
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)

        if val_score > best_score:
            best_score = val_score
            best_epoch = epoch
            best_metrics = val_metrics

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": vars(args),
                    "label_maps": label_maps,
                    "best_epoch": best_epoch,
                    "best_val_metrics": best_metrics,
                    "trainable_summary": trainable_summary,
                },
                run_dir / "best_model.pt",
            )
            val_pred_df.to_csv(run_dir / "val_predictions.csv", index=False)
            print(f"  -> Checkpoint terbaik disimpan (epoch {best_epoch}, mean_macro_f1={best_score:.4f})")

    total_sec = time.time() - t_start
    top_confusions = {
        attr: top_confused_pairs(
            best_metrics["per_attribute"][attr]["confusion_matrix"],
            label_maps[attr],
            top_k=5,
        )
        for attr in ATTR_COLS
    }

    summary = {
        "run_name": args.run_name,
        "best_epoch": best_epoch,
        "training_time_sec": round(total_sec, 2),
        "training_time_min": round(total_sec / 60.0, 2),
        "n_train": len(train_df),
        "n_val": len(val_df),
        "train_sampling": train_sampling,
        "val_sampling": val_sampling,
        "hardware": hw_info,
        "args": vars(args),
        "trainable_summary": trainable_summary,
        "best_val_metrics": best_metrics,
        "top_confused_pairs": top_confusions,
    }
    with open(run_dir / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n=== HASIL TERBAIK: {args.run_name} (Epoch {best_epoch}, {total_sec / 60:.2f} menit) ===")
    print(format_metrics_table(best_metrics))
    print(f"Output tersimpan di: {run_dir.resolve()}")


if __name__ == "__main__":
    main()