"""Mask-aware late fusion for the faithful four-modality MultiSurv baseline."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class MaskedMaxFusion(nn.Module):
    """Element-wise maximum over available modality representations.

    Parameters
    ----------
    return_winner:
        If true, return both the fused representation and the modality index
        that supplied each embedding coordinate. The latter supports the
        notebook's exact late-max contribution audit.

    Input contract
    --------------
    ``tokens`` has shape ``[B, M, D]`` and ``availability_mask`` has shape
    ``[B, M]``. Every patient must have at least one available modality.
    Masked tokens are replaced by negative infinity before the maximum; this
    remains correct even when a future encoder emits negative activations.
    """

    def __init__(self, *, return_winner: bool = False) -> None:
        super().__init__()
        self.return_winner = return_winner

    def forward(
        self,
        tokens: Tensor,
        availability_mask: Tensor,
    ) -> Tensor | tuple[Tensor, Tensor]:
        if tokens.ndim != 3:
            raise ValueError(f"tokens must have shape [B, M, D], got {tuple(tokens.shape)}.")
        mask = torch.as_tensor(availability_mask, device=tokens.device)
        if mask.ndim != 2 or tuple(mask.shape) != tuple(tokens.shape[:2]):
            raise ValueError(
                "availability_mask must match tokens' [B, M] dimensions; "
                f"got mask={tuple(mask.shape)}, tokens={tuple(tokens.shape)}."
            )
        if mask.dtype != torch.bool:
            if not bool(((mask == 0) | (mask == 1)).all().item()):
                raise ValueError("availability_mask may contain only boolean or binary values.")
            mask = mask.bool()
        if bool((~mask.any(dim=1)).any().item()):
            raise ValueError("Every patient must have at least one available modality.")
        if not tokens.is_floating_point():
            raise TypeError("tokens must be floating-point representations.")

        masked_tokens = tokens.masked_fill(~mask.unsqueeze(-1), -torch.inf)
        fused, winner = masked_tokens.max(dim=1)
        if not bool(torch.isfinite(fused).all().item()):
            raise RuntimeError("Masked max fusion produced non-finite output.")
        return (fused, winner) if self.return_winner else fused
