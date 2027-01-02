from __future__ import annotations

from pathlib import Path
from typing import Dict

import torch
import torch.nn as nn
from torchvision import models as tv_models

from labels import CANONICAL_LABELS, DL1_ATTRS, DL2_ATTRS


class DL2ImageEncoder(nn.Module):
    """Torchvision ConvNeXt-Tiny multi-task image encoder (5 atribut = 41 probabilitas terkalibrasi)."""

    def __init__(
        self,
        model_name: str = "convnext_tiny",
        pretrained: bool = True,
        label_maps: Dict[str, list[str]] | None = None,
        drop_rate: float = 0.2,
        drop_path_rate: float = 0.1,
    ) -> None:
        super().__init__()
        if model_name != "convnext_tiny":
            raise ValueError(f"Saat ini hanya mendukung 'convnext_tiny' (torchvision), dapat {model_name!r}")

        self.model_name = model_name
        self.label_maps = label_maps or CANONICAL_LABELS
        weights = tv_models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        self.backbone = tv_models.convnext_tiny(
            weights=weights,
            stochastic_depth_prob=drop_path_rate,
        )
        self.feat_dim = int(self.backbone.classifier[2].in_features)  # 768
        self.backbone.classifier[2] = nn.Identity()

        self.dropout = nn.Dropout(p=drop_rate)
        self.heads = nn.ModuleDict(
            {
                attr: nn.Linear(self.feat_dim, len(self.label_maps[attr]))
                for attr in DL2_ATTRS
            }
        )

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        feat = self.dropout(self.backbone(x))
        return {attr: self.heads[attr](feat) for attr in DL2_ATTRS}

    def predict_probs_concat(self, x: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
        feat = self.backbone(x)
        probs = [
            torch.softmax(self.heads[attr](feat) / temperature, dim=-1)
            for attr in DL2_ATTRS
        ]
        return torch.cat(probs, dim=-1)

    def predict_logits_concat(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.backbone(x)
        logits = [self.heads[attr](feat) for attr in DL2_ATTRS]
        return torch.cat(logits, dim=-1)


def _strip_prefix(key: str, prefixes: tuple[str, ...]) -> str:
    for p in prefixes:
        if key.startswith(p):
            return key[len(p):]
    return key


def load_dl1_checkpoint_flexible(
    model: DL2ImageEncoder,
    ckpt_path: str | Path,
    strict_backbone: bool = True,
) -> dict:
    """Muat backbone & head DL1 (torchvision convnext_tiny) dari exp3_best_model.pt dengan verifikasi ketat."""
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict):
        raise ValueError(f"Format checkpoint tidak dikenali: {type(ckpt)}")

    if "model_state_dict" in ckpt:
        sd = ckpt["model_state_dict"]
    elif "state_dict" in ckpt:
        sd = ckpt["state_dict"]
    elif "model" in ckpt and isinstance(ckpt["model"], dict):
        sd = ckpt["model"]
    else:
        sd = ckpt

    cfg = ckpt.get("config", {})
    ck_lmaps = ckpt.get("label_maps", {})
    best_ep = ckpt.get("best_epoch")
    best_f1 = ckpt.get("best_val_metrics", {}).get("mean_macro_f1")
    print(
        f"[DL1 Meta] backbone={cfg.get('backbone')} | img_size={cfg.get('img_size')} | "
        f"best_epoch={best_ep} | best_mean_macro_f1={best_f1}"
    )

    cleaned = {_strip_prefix(k, ("module.",)): v for k, v in sd.items()}
    backbone_sd = model.backbone.state_dict()
    new_backbone_sd: dict[str, torch.Tensor] = {}
    unmatched_ckpt: list[str] = []

    for ck_k, ck_v in cleaned.items():
        if ck_k.startswith(("heads.", "head_category", "head_color", "head_pattern")):
            continue
        cand = _strip_prefix(ck_k, ("backbone.",))
        if cand in backbone_sd and backbone_sd[cand].shape == ck_v.shape:
            new_backbone_sd[cand] = ck_v
        else:
            unmatched_ckpt.append(ck_k)

    missing_keys = [k for k in backbone_sd.keys() if k not in new_backbone_sd]
    model.backbone.load_state_dict(new_backbone_sd, strict=False)

    loaded_heads: list[str] = []
    for attr in DL1_ATTRS:
        w_key = next(
            (k for k, v in cleaned.items() if attr in k and k.endswith(".weight") and v.shape == model.heads[attr].weight.shape),
            None,
        )
        b_key = next(
            (k for k, v in cleaned.items() if attr in k and k.endswith(".bias") and v.shape == model.heads[attr].bias.shape),
            None,
        )
        if w_key and b_key:
            w = cleaned[w_key].clone()
            b = cleaned[b_key].clone()
            if attr in ck_lmaps:
                src_labels = list(ck_lmaps[attr])
                dst_labels = list(model.label_maps[attr])
                if set(src_labels) != set(dst_labels):
                    raise ValueError(f"Mismatch himpunan label '{attr}': DL1={src_labels} vs DL2={dst_labels}")
                if src_labels != dst_labels:
                    src_idx = [src_labels.index(lbl) for lbl in dst_labels]
                    w = w[src_idx]
                    b = b[src_idx]
                    print(f"[DL1 Init] Reorder baris head '{attr}' agar cocok dengan label DL2.")
            model.heads[attr].weight.data.copy_(w)
            model.heads[attr].bias.data.copy_(b)
            loaded_heads.append(attr)

    print(
        f"[DL1 Init] Backbone: {len(new_backbone_sd)}/{len(backbone_sd)} tensor | "
        f"Heads: {loaded_heads} | Missing: {len(missing_keys)} | Unmatched: {len(unmatched_ckpt)}"
    )
    if missing_keys or unmatched_ckpt:
        print("  missing sample  :", missing_keys[:10])
        print("  unmatched sample:", unmatched_ckpt[:10])
    if strict_backbone and len(new_backbone_sd) != len(backbone_sd):
        raise RuntimeError(
            f"Backbone DL1 tidak termuat penuh ({len(new_backbone_sd)}/{len(backbone_sd)}). "
            "Hentikan agar tidak training dari bobot acak!"
        )

    return {
        "ckpt_path": str(ckpt_path),
        "backbone_tensors_loaded": len(new_backbone_sd),
        "backbone_tensors_total": len(backbone_sd),
        "heads_loaded": loaded_heads,
        "missing_keys": missing_keys,
        "unmatched_keys": unmatched_ckpt,
        "dl1_img_size": cfg.get("img_size"),
        "dl1_best_mean_macro_f1": best_f1,
    }