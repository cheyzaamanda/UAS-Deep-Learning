from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models

try:
    from .dataset import ATTR_COLS
except ImportError:
    from dataset import ATTR_COLS

SUPPORTED_BACKBONES = ("convnext_tiny", "resnet34", "resnet50", "efficientnet_b0")

PARTIAL_UNFREEZE_PREFIXES: dict[str, tuple[str, ...]] = {
    "convnext_tiny": ("features.6", "features.7", "classifier.0"),
    "resnet34": ("layer4",),
    "resnet50": ("layer4",),
    "efficientnet_b0": ("features.7", "features.8"),
}


def build_backbone(backbone_name: str, pretrained: bool = True) -> tuple[nn.Module, int, str]:
    if backbone_name == "convnext_tiny":
        weights = models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        backbone = models.convnext_tiny(weights=weights)
        feat_dim = backbone.classifier[2].in_features
        backbone.classifier[2] = nn.Identity()
        weights_name = str(weights) if weights is not None else "none"
    elif backbone_name == "resnet34":
        weights = models.ResNet34_Weights.DEFAULT if pretrained else None
        backbone = models.resnet34(weights=weights)
        feat_dim = backbone.fc.in_features
        backbone.fc = nn.Identity()
        weights_name = str(weights) if weights is not None else "none"
    elif backbone_name == "resnet50":
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        backbone = models.resnet50(weights=weights)
        feat_dim = backbone.fc.in_features
        backbone.fc = nn.Identity()
        weights_name = str(weights) if weights is not None else "none"
    elif backbone_name == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        backbone = models.efficientnet_b0(weights=weights)
        feat_dim = backbone.classifier[1].in_features
        backbone.classifier = nn.Identity()
        weights_name = str(weights) if weights is not None else "none"
    else:
        raise ValueError(
            f"Backbone '{backbone_name}' tidak didukung. Pilih dari: {SUPPORTED_BACKBONES}"
        )
    return backbone, feat_dim, weights_name


class MultiTaskAttributeModel(nn.Module):
    """1 shared pretrained visual backbone + 3 classification heads (category, color, pattern)."""

    def __init__(
        self,
        num_classes: dict[str, int],
        backbone_name: str = "convnext_tiny",
        pretrained: bool = True,
        freeze_mode: str = "full",
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if freeze_mode not in {"frozen", "partial", "full"}:
            raise ValueError("freeze_mode harus salah satu dari: frozen, partial, full")

        self.backbone_name = backbone_name
        self.freeze_mode = freeze_mode
        self.backbone, self.feat_dim, self.weights_name = build_backbone(
            backbone_name, pretrained=pretrained
        )

        self.heads = nn.ModuleDict()
        for attr in ATTR_COLS:
            if dropout > 0.0:
                self.heads[attr] = nn.Sequential(
                    nn.Dropout(p=dropout),
                    nn.Linear(self.feat_dim, num_classes[attr]),
                )
            else:
                self.heads[attr] = nn.Linear(self.feat_dim, num_classes[attr])

        self._apply_freeze_policy()

    def _apply_freeze_policy(self) -> None:
        if self.freeze_mode == "frozen":
            for p in self.backbone.parameters():
                p.requires_grad = False
        elif self.freeze_mode == "partial":
            prefixes = PARTIAL_UNFREEZE_PREFIXES[self.backbone_name]
            for name, p in self.backbone.named_parameters():
                is_unfrozen = any(name == pref or name.startswith(pref + ".") for pref in prefixes)
                p.requires_grad = is_unfrozen
        else:  # full
            for p in self.backbone.parameters():
                p.requires_grad = True

    def _sync_frozen_batchnorm(self) -> None:
        if self.freeze_mode == "frozen":
            self.backbone.eval()
        elif self.freeze_mode == "partial":
            for mod in self.backbone.modules():
                if isinstance(mod, nn.modules.batchnorm._BatchNorm):
                    params = list(mod.parameters(recurse=False))
                    if params and all(not p.requires_grad for p in params):
                        mod.eval()

    def train(self, mode: bool = True) -> "MultiTaskAttributeModel":
        super().train(mode)
        if mode:
            self._sync_frozen_batchnorm()
        return self

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        features = self.backbone(x)
        return {attr: self.heads[attr](features) for attr in ATTR_COLS}

    def get_trainable_summary(self) -> dict:
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        backbone_total = sum(p.numel() for p in self.backbone.parameters())
        backbone_trainable = sum(
            p.numel() for p in self.backbone.parameters() if p.requires_grad
        )
        head_trainable = sum(p.numel() for p in self.heads.parameters() if p.requires_grad)

        unfrozen_layers = sorted(
            {
                ".".join(name.split(".")[:2])
                for name, p in self.backbone.named_parameters()
                if p.requires_grad
            }
        )
        frozen_layers = sorted(
            {
                ".".join(name.split(".")[:2])
                for name, p in self.backbone.named_parameters()
                if not p.requires_grad
            }
        )
        return {
            "backbone": self.backbone_name,
            "weights_name": self.weights_name,
            "freeze_mode": self.freeze_mode,
            "total_params": total_params,
            "trainable_params": trainable_params,
            "trainable_pct": round(trainable_params / total_params * 100.0, 2)
            if total_params > 0
            else 0.0,
            "backbone_total_params": backbone_total,
            "backbone_trainable_params": backbone_trainable,
            "head_trainable_params": head_trainable,
            "unfrozen_layer_prefixes": unfrozen_layers,
            "frozen_layer_prefixes": frozen_layers,
        }