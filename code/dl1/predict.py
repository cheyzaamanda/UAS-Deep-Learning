from __future__ import annotations

import argparse
import contextlib
import time
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader
from torchvision import transforms

try:
    from .dataset import ATTR_COLS, DL1Dataset
    from .model import MultiTaskAttributeModel
except ImportError:
    from dataset import ATTR_COLS, DL1Dataset
    from model import MultiTaskAttributeModel

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_autocast_ctx(use_amp: bool):
    if not use_amp:
        return contextlib.nullcontext()
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=True)
    return torch.cuda.amp.autocast(enabled=True)


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description="Inferensi Test Set DL1 -> atribut.csv")
    parser.add_argument("--data-dir", type=str, required=True, help="Path ke DL1_Mahasiswa")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path ke best_model.pt")
    parser.add_argument("--output-csv", type=str, default="atribut.csv")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--no-amp", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (device.type == "cuda") and (not args.no_amp)

    data_dir = Path(args.data_dir)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg = ckpt.get("config", {})
    label_maps: dict[str, list[str]] = ckpt["label_maps"]

    backbone_name = cfg.get("backbone", "convnext_tiny")
    dropout = float(cfg.get("dropout", 0.0))
    img_size = int(cfg.get("img_size", 224))
    num_classes = {a: len(label_maps[a]) for a in ATTR_COLS}

    print(f"=== Inferensi DL1 -> {args.output_csv} ===")
    print(f"Device     : {device} | AMP={use_amp}")
    print(f"Checkpoint : {args.checkpoint} (epoch {ckpt.get('best_epoch')})")
    print(f"Backbone   : {backbone_name} | img_size={img_size} | dropout={dropout}")

    model = MultiTaskAttributeModel(
        num_classes=num_classes,
        backbone_name=backbone_name,
        pretrained=False,
        freeze_mode="frozen",
        dropout=dropout,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()

    test_df = pd.read_csv(data_dir / "test.csv", dtype=str, keep_default_na=False)
    template_df = pd.read_csv(
        data_dir / "template_atribut.csv", dtype=str, keep_default_na=False
    )
    test_df["image_id"] = test_df["image_id"].str.strip()
    template_ids = template_df["image_id"].str.strip().tolist()

    tf = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    test_ds = DL1Dataset(test_df, data_dir=data_dir, transform=tf, is_test=True, max_open_zips=32)
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    pred_by_id: dict[str, dict[str, str]] = {}
    for batch in test_loader:
        images = batch["image"].to(device, non_blocking=True)
        with get_autocast_ctx(use_amp):
            logits = model(images)

        batch_preds = {a: logits[a].argmax(dim=-1).cpu().tolist() for a in ATTR_COLS}
        for i, img_id in enumerate(batch["image_id"]):
            img_id_clean = str(img_id).strip()
            pred_by_id[img_id_clean] = {
                a: label_maps[a][batch_preds[a][i]] for a in ATTR_COLS
            }

    rows = []
    for img_id in template_ids:
        if img_id not in pred_by_id:
            raise KeyError(f"image_id '{img_id}' dari template_atribut.csv tidak ditemukan di prediksi.")
        row = {"image_id": img_id}
        for a in ATTR_COLS:
            val = pred_by_id[img_id][a]
            if val not in label_maps[a]:
                raise ValueError(f"Label tidak valid '{val}' untuk atribut '{a}'.")
            row[a] = val
        rows.append(row)

    out_df = pd.DataFrame(rows, columns=["image_id", "category", "color", "pattern"])
    assert len(out_df) == len(template_df), f"Jumlah baris tidak sesuai: {len(out_df)} vs {len(template_df)}"
    assert (out_df.isna() | (out_df == "")).sum().sum() == 0, "Ada sel kosong di hasil prediksi!"

    out_path = Path(args.output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False, encoding="utf-8")

    print(f"\nBerhasil menulis {len(out_df):,} baris ke {out_path.resolve()} dalam {time.time() - t0:.1f}s")
    for a in ATTR_COLS:
        vc = out_df[a].value_counts()
        print(f"  {a:<8}: {len(vc)}/{len(label_maps[a])} label unik muncul | top={vc.head(3).to_dict()} | bottom={vc.tail(2).to_dict()}")


if __name__ == "__main__":
    main()
