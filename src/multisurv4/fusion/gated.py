"""Scalar gated fusion used by OSCAR."""

import torch
from torch import Tensor, nn


class ReliabilityGatedFusion(nn.Module):
    """Pool observed modality embeddings while retaining checkpoint compatibility."""

    def __init__(self, kind: str = "gated", width: int = 512) -> None:
        super().__init__()
        if kind not in {"gated", "gated_residual"}:
            raise ValueError(f"Unknown fusion kind: {kind}")
        self.kind = kind
        self.score = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 128), nn.Tanh(), nn.Linear(128, 1)
        )
        self.logit_gated_mix = nn.Parameter(torch.tensor(0.0))
        self.norm = nn.LayerNorm(width)

    def forward(self, representations: Tensor, availability: Tensor) -> tuple[Tensor, Tensor]:
        # The OSCAR data contract guarantees an observed clinical modality.
        mask = availability.bool()
        logits = self.score(representations).squeeze(-1).masked_fill(~mask, -torch.inf)
        weights = torch.softmax(logits, dim=1)
        gated = (representations * weights.unsqueeze(-1)).sum(dim=1)
        if self.kind == "gated":
            return self.norm(gated), weights
        hard_max = representations.masked_fill(~mask.unsqueeze(-1), -torch.inf).max(dim=1).values
        mix = torch.sigmoid(self.logit_gated_mix)
        return self.norm(mix * gated + (1.0 - mix) * hard_max), weights
