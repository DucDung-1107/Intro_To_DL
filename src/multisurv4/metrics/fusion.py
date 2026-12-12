"""Exact, fast audits for element-wise hard max fusion."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

from multisurv4.data import MODALITIES
from multisurv4.fusion import MaskedMaxFusion
from multisurv4.metrics.survival import harrell_c_index


def _move_modalities(batch: dict[str, Any], device: torch.device) -> dict[str, Tensor]:
    return {name: tensor.to(device) for name, tensor in batch["modalities"].items()}


@torch.no_grad()
def fast_max_fusion_audit(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    risk_horizon_index: int = 4,
) -> pd.DataFrame:
    """Measure direct coordinate wins and one-pass modality ablation effects.

    Winner share is the fraction of fused coordinates supplied by each
    modality. Ablation removes a modality from the mask before recomputing the
    exact hard maximum. Patients for whom it is the sole available modality are
    left unchanged and excluded from that modality's risk-delta denominator.
    """

    model.eval()
    winner_shares: list[Tensor] = []
    availability: list[Tensor] = []
    times: list[Tensor] = []
    events: list[Tensor] = []
    full_risks: list[Tensor] = []
    ablated_risks: dict[str, list[Tensor]] = {name: [] for name in MODALITIES}
    eligible_masks: dict[str, list[Tensor]] = {name: [] for name in MODALITIES}
    fusion = MaskedMaxFusion()

    for batch in loader:
        mask = batch["modality_mask"].to(device)
        details = model(_move_modalities(batch, device), mask, return_details=True)
        tokens = details["modality_tokens"]
        winner = details["winner"]
        logits = details["conditional_survival_logits"]
        survival = torch.sigmoid(logits).cumprod(dim=1)
        horizon = min(risk_horizon_index, survival.shape[1] - 1)
        full_risk = 1.0 - survival[:, horizon]

        winner_shares.append(
            torch.stack(
                [(winner == index).float().mean(dim=1) for index in range(len(MODALITIES))], dim=1
            ).cpu()
        )
        availability.append(mask.cpu())
        times.append(batch["time"].cpu())
        events.append(batch["event"].cpu())
        full_risks.append(full_risk.cpu())

        for index, modality in enumerate(MODALITIES):
            eligible = mask[:, index] & (mask.sum(dim=1) > 1)
            altered_mask = mask.clone()
            altered_mask[eligible, index] = False
            altered_fused = fusion(tokens, altered_mask)
            altered_logits = model.survival_head(altered_fused)
            altered_survival = torch.sigmoid(altered_logits).cumprod(dim=1)
            altered_risk = 1.0 - altered_survival[:, horizon]
            ablated_risks[modality].append(altered_risk.cpu())
            eligible_masks[modality].append(eligible.cpu())

    if not full_risks:
        raise ValueError("Audit loader is empty.")
    winner_array = torch.cat(winner_shares).numpy()
    availability_array = torch.cat(availability).numpy()
    time_array = torch.cat(times).numpy()
    event_array = torch.cat(events).numpy()
    full_risk_array = torch.cat(full_risks).numpy()
    full_c_index = harrell_c_index(time_array, event_array, full_risk_array)

    rows: list[dict[str, float | int | str]] = []
    for index, modality in enumerate(MODALITIES):
        altered = torch.cat(ablated_risks[modality]).numpy()
        eligible = torch.cat(eligible_masks[modality]).numpy().astype(bool)
        delta = altered[eligible] - full_risk_array[eligible]
        ablated_c_index = harrell_c_index(time_array, event_array, altered)
        rows.append(
            {
                "modality": modality,
                "winner_share": float(winner_array[:, index].mean()),
                "median_patient_winner_share": float(np.median(winner_array[:, index])),
                "availability_fraction": float(availability_array[:, index].mean()),
                "ablation_eligible_patients": int(eligible.sum()),
                "mean_absolute_delta_risk": float(np.abs(delta).mean())
                if len(delta)
                else float("nan"),
                "mean_delta_risk": float(delta.mean()) if len(delta) else float("nan"),
                "full_c_index": full_c_index,
                "ablated_c_index": ablated_c_index,
                "delta_c_index": ablated_c_index - full_c_index,
            }
        )
    return pd.DataFrame(rows)
