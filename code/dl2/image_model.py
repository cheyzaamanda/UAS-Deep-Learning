from __future__ import annotations

from pathlib import Path
from typing import Dict

import timm
import torch
import torch.nn as nn

from labels import CANONICAL_LABELS, DL1_ATTRS, DL2_ATTRS


class DL2ImageEncoder(nn.Module):
    """ConvNeXt-Tiny multi-task image encoder (5 atribut = 41 probabilitas terkalibrasi)."""

    def __init__(
        self,
        model_name: str = "convnext_tiny",
        pretrained: bool = True,
        label_maps: Dict[str, list[str]] | None = None,
        drop_rate: float = 0.2,
        drop_path_rate: float = 0.1,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.label_maps = label_maps or CANONICAL_LABELS
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0,
            drop_path_rate=drop_path_rate,
        )
        self.feat_dim = int(self.backbone.num_features)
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


def load_dl1_checkpoint_flexible(model: DL2ImageEncoder, ckpt_path: str | Path) -> dict:
    """Inisialisasi backbone (dan head category/color/pattern bila shape cocok) dari DL1 exp3_best_model.pt."""
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict):
        if "model_state_dict" in ckpt:
            sd = ckpt["model_state_dict"]
        elif "state_dict" in ckpt:
            sd = ckpt["state_dict"]
        elif "model" in ckpt and isinstance(ckpt["model"], dict):
            sd = ckpt["model"]
        else:
            sd = ckpt
    else:
        raise ValueError(f"Format checkpoint tidak dikenali: {type(ckpt)}")

    cleaned = {_strip_prefix(k, ("module.",)): v for k, v in sd.items()}
    backbone_sd = model.backbone.state_dict()
    backbone_prefixes = ("backbone.", "encoder.", "net.", "feature_extractor.", "")

    loaded_backbone = 0
    new_backbone_sd = {}
    for ck_k, ck_v in cleaned.items():
        if any(a in ck_k for a in ("heads.", "head_category", "head_color", "head_pattern")):
            continue
        for pref in backbone_prefixes:
            if pref and not ck_k.startswith(pref):
                continue
            cand = ck_k[len(pref):] if pref else ck_k
            if cand in backbone_sd and backbone_sd[cand].shape == ck_v.shape:
                if cand not in new_backbone_sd:
                    new_backbone_sd[cand] = ck_v
                    loaded_backbone += 1
                break

    model.backbone.load_state_dict(new_backbone_sd, strict=False)

    loaded_heads = []
    for attr in DL1_ATTRS:
        head_w_key = None
        head_b_key = None
        for ck_k, ck_v in cleaned.items():
            if attr in ck_k and ck_k.endswith(".weight") and ck_v.shape == model.heads[attr].weight.shape:
                head_w_key = ck_k
            if attr in ck_k and ck_k.endswith(".bias") and ck_v.shape == model.heads[attr].bias.shape:
                head_b_key = ck_k
        if head_w_key and head_b_key:
            model.heads[attr].weight.data.copy_(cleaned[head_w_key])
            model.heads[attr].bias.data.copy_(cleaned[head_b_key])
            loaded_heads.append(attr)

    info = {
        "ckpt_path": str(ckpt_path),
        "backbone_tensors_loaded": loaded_backbone,
        "backbone_tensors_total": len(backbone_sd),
        "heads_loaded": loaded_heads,
    }
    print(
        f"[DL1 Init] Backbone: {loaded_backbone}/{len(backbone_sd)} tensor | "
        f"Heads: {loaded_heads}"
    )
    if loaded_backbone < len(backbone_sd) * 0.8:
        print("[PERINGATAN] Tensor backbone yang cocok <80%. Sampel key checkpoint:", list(cleaned.keys())[:10])
    return info