"""Prediction heads for conditional discrete-time survival."""

from __future__ import annotations

from torch import Tensor, nn
from torch.nn import functional as F


class _SingleSampleBatchNorm1d(nn.BatchNorm1d):
    """Use running statistics for a one-patient training minibatch."""

    def forward(self, x: Tensor) -> Tensor:
        if self.training and x.ndim == 2 and x.shape[0] == 1:
            return F.batch_norm(
                x,
                self.running_mean,
                self.running_var,
                self.weight,
                self.bias,
                training=False,
                momentum=0.0,
                eps=self.eps,
            )
        return super().forward(x)


class DiscreteSurvivalHead(nn.Module):
    """Map a fused embedding to conditional-survival logits.

    The head deliberately does not apply sigmoid. Pass its ``[B, K]`` output
    directly to :class:`DiscreteTimeSurvivalNLL`; apply sigmoid followed by a
    cumulative product only when producing survival curves.
    """

    def __init__(
        self,
        input_dim: int = 512,
        hidden_dim: int = 128,
        n_intervals: int = 30,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        for name, value in {
            "input_dim": input_dim,
            "hidden_dim": hidden_dim,
            "n_intervals": n_intervals,
        }.items():
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer, got {value!r}.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {dropout!r}.")
        self.input_dim = input_dim
        self.n_intervals = n_intervals
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            _SingleSampleBatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_intervals),
        )

    def forward(self, fused: Tensor) -> Tensor:
        if fused.ndim != 2 or fused.shape[1] != self.input_dim:
            raise ValueError(
                f"DiscreteSurvivalHead expects [B, {self.input_dim}], got {tuple(fused.shape)}."
            )
        return self.network(fused)
