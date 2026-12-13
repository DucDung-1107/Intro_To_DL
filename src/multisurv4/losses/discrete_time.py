"""MultiSurv-style discrete-time survival likelihood."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def make_annual_breaks(max_years: int = 30, *, device: torch.device | None = None) -> Tensor:
    """Return ``[0, 1, ..., max_years]`` for annual intervals in years."""
    if max_years < 1:
        raise ValueError("max_years must be positive.")
    return torch.arange(max_years + 1, dtype=torch.float32, device=device)


def conditional_survival_to_survival_curve(conditional_survival: Tensor) -> Tensor:
    """Convert q_j=P(T>=b_{j+1}|T>=b_j) to S at each interval end."""
    if conditional_survival.ndim != 2:
        raise ValueError("conditional_survival must have shape [batch, intervals].")
    return conditional_survival.cumprod(dim=-1)


class DiscreteTimeSurvivalNLL(nn.Module):
    """Negative log-likelihood for right-censored discrete survival data.

    The model output is interpreted as logits for conditional *survival*, not
    hazard. For an event in interval k, the likelihood is
    ``prod(q[:k]) * (1-q[k])``. A censored subject contributes only intervals
    known (or credited) to have been survived.

    ``censoring="paper_midpoint"`` reproduces MultiSurv's published code: a
    censored patient receives credit for an interval after reaching its
    midpoint. ``censoring="completed_intervals"`` is the conservative standard
    likelihood contribution and is useful as a pre-registered sensitivity run.

    ``paper_normalization=True`` divides the batch-mean per-patient NLL by
    ``2 * n_intervals``, matching the official implementation's mean over its
    concatenated survival/failure matrices. This changes scale, not the optimum.
    """

    def __init__(
        self,
        breaks: Tensor,
        *,
        censoring: str = "paper_midpoint",
        paper_normalization: bool = True,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        breaks = torch.as_tensor(breaks, dtype=torch.float32)
        if breaks.ndim != 1 or breaks.numel() < 2:
            raise ValueError("breaks must be a 1D tensor with at least two edges.")
        if not torch.all(breaks[1:] > breaks[:-1]):
            raise ValueError("breaks must be strictly increasing.")
        if censoring not in {"paper_midpoint", "completed_intervals"}:
            raise ValueError("Unknown censoring rule.")
        if reduction not in {"none", "mean", "sum"}:
            raise ValueError("reduction must be 'none', 'mean', or 'sum'.")

        self.register_buffer("breaks", breaks)
        self.censoring = censoring
        self.paper_normalization = paper_normalization
        self.reduction = reduction

    @property
    def n_intervals(self) -> int:
        return self.breaks.numel() - 1

    def forward(self, conditional_survival_logits: Tensor, time: Tensor, event: Tensor) -> Tensor:
        if conditional_survival_logits.ndim != 2:
            raise ValueError("logits must have shape [batch, intervals].")
        if conditional_survival_logits.shape[1] != self.n_intervals:
            raise ValueError(
                f"Expected {self.n_intervals} output intervals, got "
                f"{conditional_survival_logits.shape[1]}."
            )

        time = torch.as_tensor(time, device=conditional_survival_logits.device).flatten()
        event = torch.as_tensor(event, device=conditional_survival_logits.device).bool().flatten()
        if time.numel() != conditional_survival_logits.shape[0] or event.numel() != time.numel():
            raise ValueError("time and event must have one value per batch row.")
        if not torch.isfinite(time).all() or (time < 0).any():
            raise ValueError("time values must be finite and non-negative.")

        breaks = self.breaks.to(device=time.device, dtype=time.dtype)
        upper = breaks[1:]
        midpoint = breaks[:-1] + (upper - breaks[:-1]) / 2

        # Events survive every interval whose upper edge is <= event time.
        event_survived = time[:, None] >= upper[None, :]
        if self.censoring == "paper_midpoint":
            censored_survived = time[:, None] >= midpoint[None, :]
        else:
            censored_survived = time[:, None] >= upper[None, :]
        survived = torch.where(event[:, None], event_survived, censored_survived)

        # right=True makes an event exactly on an upper edge enter the next
        # left-closed interval, consistent with [lower, upper) intervals.
        event_bin = torch.bucketize(time.contiguous(), upper, right=True)
        failed = torch.zeros_like(conditional_survival_logits, dtype=torch.bool)
        in_horizon = event & (event_bin < self.n_intervals)
        rows = torch.arange(time.numel(), device=time.device)[in_horizon]
        failed[rows, event_bin[in_horizon]] = True

        log_q = F.logsigmoid(conditional_survival_logits)
        log_one_minus_q = F.logsigmoid(-conditional_survival_logits)
        per_patient = -(
            survived.to(log_q.dtype) * log_q + failed.to(log_q.dtype) * log_one_minus_q
        ).sum(dim=1)

        if self.paper_normalization:
            per_patient = per_patient / (2 * self.n_intervals)
        if self.reduction == "none":
            return per_patient
        if self.reduction == "sum":
            return per_patient.sum()
        return per_patient.mean()

