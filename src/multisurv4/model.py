"""End-to-end four-modality MultiSurv model assembly."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch
from torch import Tensor, nn

from multisurv4.data import MODALITIES
from multisurv4.fusion import MaskedMaxFusion
from multisurv4.heads import DiscreteSurvivalHead


class MultiSurvModel(nn.Module):
    """Encode four modalities, apply hard late max, and predict 30 logits.

    ``modalities`` must map the canonical lower-case names ``clinical``,
    ``mrna``, ``mirna``, and ``cnv`` to tensors with the same batch size.
    ``modality_mask`` has shape ``[B, 4]`` in the order :data:`MODALITIES`.
    """

    def __init__(
        self,
        encoders: Mapping[str, nn.Module],
        *,
        fusion: nn.Module | None = None,
        survival_head: nn.Module | None = None,
        modality_order: Sequence[str] = MODALITIES,
    ) -> None:
        super().__init__()
        order = tuple(modality_order)
        if order != tuple(MODALITIES):
            raise ValueError(f"modality_order must be exactly {MODALITIES}, got {order}.")
        if set(encoders) != set(order):
            raise ValueError(f"encoders must contain exactly {order}.")
        self.modality_order = order
        self.encoders = nn.ModuleDict({name: encoders[name] for name in order})
        self.fusion = fusion if fusion is not None else MaskedMaxFusion()
        self.survival_head = survival_head if survival_head is not None else DiscreteSurvivalHead()

    def encode_modalities(
        self,
        modalities: Mapping[str, Tensor],
        modality_mask: Tensor,
    ) -> Tensor:
        if set(modalities) != set(self.modality_order):
            raise ValueError(f"modalities must contain exactly {self.modality_order}.")
        if modality_mask.ndim != 2 or modality_mask.shape[1] != len(self.modality_order):
            raise ValueError(
                f"modality_mask must have shape [B, {len(self.modality_order)}], "
                f"got {tuple(modality_mask.shape)}."
            )
        representations = [
            self.encoders[name](modalities[name], modality_mask[:, index])
            for index, name in enumerate(self.modality_order)
        ]
        return torch.stack(representations, dim=1)

    def forward(
        self,
        modalities: Mapping[str, Tensor],
        modality_mask: Tensor,
        *,
        return_details: bool = False,
    ) -> Tensor | dict[str, Tensor]:
        tokens = self.encode_modalities(modalities, modality_mask)
        if return_details:
            audit_fusion = MaskedMaxFusion(return_winner=True)
            fused, winner = audit_fusion(tokens, modality_mask)
            logits = self.survival_head(fused)
            return {
                "conditional_survival_logits": logits,
                "modality_tokens": tokens,
                "fused": fused,
                "winner": winner,
            }
        fused = self.fusion(tokens, modality_mask)
        if isinstance(fused, tuple):
            fused = fused[0]
        return self.survival_head(fused)
