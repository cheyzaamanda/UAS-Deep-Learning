from __future__ import annotations

import math

import torch
import torch.nn as nn
from transformers import AutoModel


class DL2TextEncoder(nn.Module):
    """Pretrained Transformer text encoder + MLP projection untuk ruang cosine dual-encoder DL2."""

    def __init__(
        self,
        model_name: str = "indobenchmark/indobert-base-p1",
        out_dim: int = 41,
        proj_hidden_dim: int = 256,
        pooling: str = "mean",
        dropout: float = 0.1,
        init_scale: float = 20.0,
        init_bias: float = -7.0,
    ) -> None:
        super().__init__()
        if pooling not in ("mean", "cls_mean"):
            raise ValueError(f"pooling harus 'mean' atau 'cls_mean', dapat {pooling!r}")

        self.model_name = model_name
        self.out_dim = int(out_dim)
        self.pooling = pooling
        self.backbone = AutoModel.from_pretrained(model_name)
        hidden_size = int(self.backbone.config.hidden_size)
        in_dim = hidden_size if pooling == "mean" else hidden_size * 2

        self.dropout = nn.Dropout(p=dropout)
        if proj_hidden_dim > 0:
            self.head = nn.Sequential(
                nn.Linear(in_dim, proj_hidden_dim),
                nn.GELU(),
                nn.Dropout(p=dropout),
                nn.Linear(proj_hidden_dim, self.out_dim),
            )
        else:
            self.head = nn.Linear(in_dim, self.out_dim)

        # Output head sengaja tanpa LayerNorm/ReLU agar bebas bernilai +, 0 (wildcard), dan - (negasi)
        self.log_scale = nn.Parameter(torch.tensor(math.log(init_scale), dtype=torch.float32))
        self.logit_bias = nn.Parameter(torch.tensor(init_bias, dtype=torch.float32))

    def get_scale(self, min_scale: float = 5.0, max_scale: float = 50.0) -> torch.Tensor:
        return self.log_scale.exp().clamp(min=min_scale, max=max_scale)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        hidden = outputs.last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        denom = mask.sum(dim=1).clamp(min=1e-6)
        mean_pool = (hidden * mask).sum(dim=1) / denom

        if self.pooling == "cls_mean":
            pooled = torch.cat([hidden[:, 0], mean_pool], dim=-1)
        else:
            pooled = mean_pool

        return self.head(self.dropout(pooled)).float()