"""Reproducible train/evaluate workflows for encoder ablations."""

from __future__ import annotations

import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

from multisurv4.losses import DiscreteTimeSurvivalNLL
from multisurv4.metrics import harrell_c_index


@dataclass(frozen=True)
class TrainingConfig:
    """Optimization settings shared by every matched ablation experiment."""

    max_epochs: int = 300
    patience: int = 30
    learning_rate: float = 1e-4
    weight_decay: float = 0.0
    gradient_clip_norm: float = 1.0
    risk_horizon_index: int = 4
    minimum_delta: float = 1e-5


@dataclass(frozen=True)
class FitSummary:
    best_epoch: int
    best_validation_nll: float
    validation_c_index: float
    epochs_ran: int
    parameter_count: int
    training_seconds: float


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch without forcing unsupported kernels."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def trainable_parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def _move_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        **batch,
        "modalities": {
            name: tensor.to(device=device, non_blocking=True)
            for name, tensor in batch["modalities"].items()
        },
        "modality_mask": batch["modality_mask"].to(device=device, non_blocking=True),
        "time": batch["time"].to(device=device, non_blocking=True),
        "event": batch["event"].to(device=device, non_blocking=True),
    }


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    criterion: DiscreteTimeSurvivalNLL,
    device: torch.device,
    *,
    risk_horizon_index: int = 4,
) -> dict[str, float]:
    """Evaluate NLL and Harrell C-index without modifying model state."""

    model.eval()
    total_loss = 0.0
    total_rows = 0
    times: list[Tensor] = []
    events: list[Tensor] = []
    risks: list[Tensor] = []
    for raw_batch in loader:
        batch = _move_batch(raw_batch, device)
        logits = model(batch["modalities"], batch["modality_mask"])
        loss = criterion(logits, batch["time"], batch["event"])
        batch_size = int(batch["time"].numel())
        total_loss += float(loss.item()) * batch_size
        total_rows += batch_size
        survival = torch.sigmoid(logits).cumprod(dim=1)
        horizon = min(risk_horizon_index, survival.shape[1] - 1)
        times.append(batch["time"].detach().cpu())
        events.append(batch["event"].detach().cpu())
        risks.append((1.0 - survival[:, horizon]).detach().cpu())
    if total_rows == 0:
        raise ValueError("Evaluation loader is empty.")
    time_values = torch.cat(times).numpy()
    event_values = torch.cat(events).numpy()
    risk_values = torch.cat(risks).numpy()
    return {
        "nll": total_loss / total_rows,
        "c_index": harrell_c_index(time_values, event_values, risk_values),
        "n": float(total_rows),
    }


def fit_model(
    model: nn.Module,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    criterion: DiscreteTimeSurvivalNLL,
    device: torch.device,
    *,
    config: TrainingConfig = TrainingConfig(),
    checkpoint_path: str | Path | None = None,
    verbose: bool = False,
) -> tuple[FitSummary, pd.DataFrame]:
    """Fit one candidate, selecting its checkpoint by validation NLL only."""

    if config.max_epochs <= 0 or config.patience <= 0:
        raise ValueError("max_epochs and patience must be positive.")
    model.to(device)
    criterion.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    best_nll = float("inf")
    best_epoch = 0
    best_state: dict[str, Tensor] | None = None
    stale_epochs = 0
    history: list[dict[str, float | int]] = []
    started = time.perf_counter()

    for epoch in range(1, config.max_epochs + 1):
        model.train()
        total_train_loss = 0.0
        total_train_rows = 0
        for raw_batch in train_loader:
            batch = _move_batch(raw_batch, device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch["modalities"], batch["modality_mask"])
            loss = criterion(logits, batch["time"], batch["event"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip_norm)
            optimizer.step()
            batch_size = int(batch["time"].numel())
            total_train_loss += float(loss.item()) * batch_size
            total_train_rows += batch_size
        if total_train_rows == 0:
            raise ValueError("Training loader is empty.")

        validation = evaluate_model(
            model,
            validation_loader,
            criterion,
            device,
            risk_horizon_index=config.risk_horizon_index,
        )
        train_nll = total_train_loss / total_train_rows
        history.append(
            {
                "epoch": epoch,
                "train_nll": train_nll,
                "validation_nll": validation["nll"],
                "validation_c_index": validation["c_index"],
            }
        )
        improved = validation["nll"] < best_nll - config.minimum_delta
        if improved:
            best_nll = validation["nll"]
            best_epoch = epoch
            best_state = {
                name: value.detach().cpu().clone() for name, value in model.state_dict().items()
            }
            stale_epochs = 0
        else:
            stale_epochs += 1
        if verbose:
            marker = " *" if improved else ""
            print(
                f"epoch={epoch:03d} train_nll={train_nll:.6f} "
                f"val_nll={validation['nll']:.6f} "
                f"val_c_index={validation['c_index']:.4f}{marker}",
                flush=True,
            )
        if stale_epochs >= config.patience:
            break

    if best_state is None:
        raise RuntimeError("Training ended without a valid checkpoint.")
    model.load_state_dict(best_state)
    model.to(device)
    final_validation = evaluate_model(
        model,
        validation_loader,
        criterion,
        device,
        risk_horizon_index=config.risk_horizon_index,
    )
    elapsed = time.perf_counter() - started
    summary = FitSummary(
        best_epoch=best_epoch,
        best_validation_nll=best_nll,
        validation_c_index=final_validation["c_index"],
        epochs_ran=len(history),
        parameter_count=trainable_parameter_count(model),
        training_seconds=elapsed,
    )

    if checkpoint_path is not None:
        path = Path(checkpoint_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": best_state,
                "summary": asdict(summary),
                "training_config": asdict(config),
                "selection": "minimum validation NLL; test set untouched",
            },
            path,
        )
    return summary, pd.DataFrame(history)


@torch.no_grad()
def predict_survival(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> pd.DataFrame:
    """Return patient-level labels and interval-end survival probabilities."""

    model.eval()
    rows: list[pd.DataFrame] = []
    for raw_batch in loader:
        patient_ids = list(raw_batch["patient_id"])
        batch = _move_batch(raw_batch, device)
        logits = model(batch["modalities"], batch["modality_mask"])
        survival = torch.sigmoid(logits).cumprod(dim=1).cpu().numpy()
        frame = pd.DataFrame(
            {
                "patient_id": patient_ids,
                "time": batch["time"].cpu().numpy(),
                "event": batch["event"].cpu().numpy().astype(int),
            }
        )
        for interval in range(survival.shape[1]):
            frame[f"S_{interval + 1}y"] = survival[:, interval]
        rows.append(frame)
    if not rows:
        raise ValueError("Prediction loader is empty.")
    return pd.concat(rows, ignore_index=True)
