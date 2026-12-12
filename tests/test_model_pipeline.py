"""End-to-end contract tests for fusion, model assembly, metrics, and training."""

from __future__ import annotations

import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader

from multisurv4.ablation import select_modality_encoders
from multisurv4.data import MODALITIES, MultiModalSurvivalDataset
from multisurv4.encoders import VanillaMLPEncoder
from multisurv4.fusion import MaskedMaxFusion
from multisurv4.heads import DiscreteSurvivalHead
from multisurv4.losses import DiscreteTimeSurvivalNLL
from multisurv4.metrics import (
    fast_max_fusion_audit,
    harrell_c_index,
    integrated_brier_score,
    ipcw_brier_scores,
)
from multisurv4.model import MultiSurvModel
from multisurv4.training import TrainingConfig, fit_model, predict_survival


def test_masked_max_never_selects_unavailable_negative_token() -> None:
    tokens = torch.tensor(
        [
            [[-3.0, -4.0], [100.0, 100.0], [-1.0, -8.0]],
            [[2.0, 1.0], [3.0, 0.0], [4.0, 5.0]],
        ]
    )
    mask = torch.tensor([[True, False, True], [False, True, True]])

    fused, winner = MaskedMaxFusion(return_winner=True)(tokens, mask)

    torch.testing.assert_close(fused, torch.tensor([[-1.0, -4.0], [4.0, 5.0]]))
    assert winner.tolist() == [[2, 0], [2, 2]]


def test_multisurv_model_produces_logits_and_audit_details() -> None:
    encoders = {
        name: VanillaMLPEncoder(3, hidden_dims=(8,), dropout=0.0).eval() for name in MODALITIES
    }
    model = MultiSurvModel(
        encoders,
        survival_head=DiscreteSurvivalHead(n_intervals=3, dropout=0.0),
    ).eval()
    modalities = {name: torch.randn(4, 3) for name in MODALITIES}
    mask = torch.tensor(
        [[1, 1, 1, 1], [1, 0, 1, 1], [1, 1, 0, 0], [0, 1, 1, 0]],
        dtype=torch.bool,
    )

    details = model(modalities, mask, return_details=True)

    assert details["conditional_survival_logits"].shape == (4, 3)
    assert details["modality_tokens"].shape == (4, 4, 512)
    assert details["winner"].shape == (4, 512)
    assert torch.equal(
        details["modality_tokens"][~mask],
        torch.zeros_like(details["modality_tokens"][~mask]),
    )


def test_survival_metrics_have_known_values_without_censoring() -> None:
    c_index = harrell_c_index([1, 2, 3], [1, 1, 1], [3.0, 2.0, 1.0])
    assert c_index == pytest.approx(1.0)

    grid = torch.tensor([1.0, 2.0]).numpy()
    probabilities = torch.tensor([[0.2, 0.1], [0.9, 0.6], [0.8, 0.7]]).numpy()
    scores = ipcw_brier_scores(
        [1, 2, 3],
        [1, 1, 1],
        [1, 2, 3],
        [1, 1, 1],
        probabilities,
        grid,
    )
    assert scores.shape == (2,)
    assert integrated_brier_score(grid, scores) >= 0


def test_selection_uses_matched_validation_nll_not_test_results() -> None:
    rows = []
    experiment_nll = {
        "E0_mlp_control": [0.50, 0.52],
        "E1_clinical_fttransformer": [0.48, 0.49],
        "E2_mrna_pathway_gat": [0.51, 0.54],
        "E3_mirna_latent_transformer": [0.47, 0.50],
        "E4_cnv_chromosome_transformer": [0.53, 0.53],
    }
    for experiment, values in experiment_nll.items():
        for seed, nll in zip((42, 43), values):
            rows.append(
                {
                    "experiment": experiment,
                    "seed": seed,
                    "validation_nll": nll,
                    "validation_c_index": 0.6,
                }
            )

    selection = select_modality_encoders(pd.DataFrame(rows)).set_index("modality")

    assert selection.loc["clinical", "selected_encoder"] == "ClinicalFTTransformer"
    assert selection.loc["mrna", "selected_encoder"] == "VanillaMLPEncoder"
    assert selection.loc["mirna", "selected_encoder"] == "miRNALatentTransformer"
    assert selection.loc["cnv", "selected_encoder"] == "VanillaMLPEncoder"


def _tiny_dataset(patient_ids: list[str]) -> MultiModalSurvivalDataset:
    labels = pd.DataFrame(
        {
            "patient_id": patient_ids,
            "time": [float(index + 1) for index in range(len(patient_ids))],
            "event": [index % 2 for index in range(len(patient_ids))],
        }
    )
    tables = {
        modality: pd.DataFrame(
            {
                "patient_id": patient_ids,
                f"{modality}_0": torch.linspace(0, 1, len(patient_ids)).numpy(),
                f"{modality}_1": torch.linspace(1, 2, len(patient_ids)).numpy(),
            }
        )
        for modality in MODALITIES
    }
    return MultiModalSurvivalDataset(labels, tables)


def test_training_and_prediction_smoke(tmp_path) -> None:
    train_dataset = _tiny_dataset([f"train_{index}" for index in range(8)])
    validation_dataset = _tiny_dataset([f"val_{index}" for index in range(4)])
    encoders = {
        modality: VanillaMLPEncoder(2, hidden_dims=(8,), dropout=0.0) for modality in MODALITIES
    }
    model = MultiSurvModel(
        encoders,
        survival_head=DiscreteSurvivalHead(hidden_dim=8, n_intervals=3, dropout=0.0),
    )
    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=False)
    validation_loader = DataLoader(validation_dataset, batch_size=2, shuffle=False)
    criterion = DiscreteTimeSurvivalNLL(
        torch.tensor([0.0, 1.0, 2.0, 3.0]),
        paper_normalization=False,
    )

    summary, history = fit_model(
        model,
        train_loader,
        validation_loader,
        criterion,
        torch.device("cpu"),
        config=TrainingConfig(max_epochs=2, patience=2, risk_horizon_index=1),
        checkpoint_path=tmp_path / "best.pt",
    )
    predictions = predict_survival(model, validation_loader, torch.device("cpu"))
    audit = fast_max_fusion_audit(model, validation_loader, torch.device("cpu"))

    assert summary.epochs_ran == 2
    assert len(history) == 2
    assert (tmp_path / "best.pt").exists()
    assert predictions.shape == (4, 6)
    assert predictions[["S_1y", "S_2y", "S_3y"]].notna().all().all()
    assert audit["modality"].tolist() == list(MODALITIES)
    assert audit["winner_share"].sum() == pytest.approx(1.0)
