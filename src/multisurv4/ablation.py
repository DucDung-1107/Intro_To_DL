"""Factories and selection rules for isolated encoder ablations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import pandas as pd
from torch import Tensor, nn

from multisurv4.data import MODALITIES
from multisurv4.encoders import (
    ClinicalFTTransformer,
    CNVChromosomeTransformer,
    VanillaMLPEncoder,
    miRNALatentTransformer,
    mRNAPathwayGAT,
)
from multisurv4.model import MultiSurvModel


EXPERIMENT_TO_ADVANCED_MODALITIES: Final[dict[str, tuple[str, ...]]] = {
    "E0_mlp_control": (),
    "E1_clinical_fttransformer": ("clinical",),
    "E2_mrna_pathway_gat": ("mrna",),
    "E3_mirna_latent_transformer": ("mirna",),
    "E4_cnv_chromosome_transformer": ("cnv",),
}

ADVANCED_ENCODER_NAMES: Final[dict[str, str]] = {
    "clinical": "ClinicalFTTransformer",
    "mrna": "mRNAPathwayGAT",
    "mirna": "miRNALatentTransformer",
    "cnv": "CNVChromosomeTransformer",
}


@dataclass(frozen=True)
class EncoderResources:
    """Data-derived metadata required by advanced modality encoders."""

    clinical_cardinalities: tuple[int, ...] | None = None
    mrna_edge_index: Tensor | None = None
    gene_to_pathway: Tensor | None = None
    cnv_chromosome_ids: Tensor | None = None
    cnv_gene_positions: Tensor | None = None


@dataclass(frozen=True)
class EncoderHyperparameters:
    """Compact defaults; keep fixed across the E0--E4 comparison."""

    mlp_hidden_dims: tuple[int, ...] = (512, 512)
    mlp_dropout: float = 0.2
    token_dim: int = 64
    attention_heads: int = 4
    transformer_layers: int = 2
    feedforward_dim: int = 128
    transformer_dropout: float = 0.1
    mirna_latents: int = 32


def build_encoder_set(
    feature_dims: dict[str, int],
    advanced_modalities: tuple[str, ...],
    resources: EncoderResources,
    *,
    hyperparameters: EncoderHyperparameters = EncoderHyperparameters(),
) -> dict[str, nn.Module]:
    """Build four encoders while changing only the requested modalities."""

    if set(feature_dims) != set(MODALITIES):
        raise ValueError(f"feature_dims must contain exactly {MODALITIES}.")
    unknown = set(advanced_modalities) - set(MODALITIES)
    if unknown:
        raise ValueError(f"Unknown advanced modalities: {sorted(unknown)}")
    encoders: dict[str, nn.Module] = {
        modality: VanillaMLPEncoder(
            feature_dims[modality],
            hidden_dims=hyperparameters.mlp_hidden_dims,
            dropout=hyperparameters.mlp_dropout,
        )
        for modality in MODALITIES
    }

    if "clinical" in advanced_modalities:
        if feature_dims["clinical"] != 10:
            raise ValueError("ClinicalFTTransformer requires exactly 10 clinical columns.")
        if resources.clinical_cardinalities is None:
            raise ValueError("clinical_cardinalities are required for the clinical candidate.")
        encoders["clinical"] = ClinicalFTTransformer(
            resources.clinical_cardinalities,
            d_token=hyperparameters.token_dim,
            n_heads=hyperparameters.attention_heads,
            n_layers=hyperparameters.transformer_layers,
            ff_dim=hyperparameters.feedforward_dim,
            dropout=hyperparameters.transformer_dropout,
        )
    if "mrna" in advanced_modalities:
        if feature_dims["mrna"] != mRNAPathwayGAT.NUM_GENES:
            raise ValueError(f"mRNAPathwayGAT requires {mRNAPathwayGAT.NUM_GENES} genes.")
        if resources.mrna_edge_index is None or resources.gene_to_pathway is None:
            raise ValueError("mRNA edge_index and gene_to_pathway are required for E2.")
        encoders["mrna"] = mRNAPathwayGAT(
            resources.mrna_edge_index,
            resources.gene_to_pathway,
            dropout=hyperparameters.transformer_dropout,
        )
    if "mirna" in advanced_modalities:
        if feature_dims["mirna"] != miRNALatentTransformer.NUM_FEATURES:
            raise ValueError(
                f"miRNALatentTransformer requires {miRNALatentTransformer.NUM_FEATURES} features."
            )
        encoders["mirna"] = miRNALatentTransformer(
            d_token=hyperparameters.token_dim,
            num_latents=hyperparameters.mirna_latents,
            n_heads=hyperparameters.attention_heads,
            n_self_layers=hyperparameters.transformer_layers,
            ff_dim=hyperparameters.feedforward_dim,
            dropout=hyperparameters.transformer_dropout,
        )
    if "cnv" in advanced_modalities:
        if resources.cnv_chromosome_ids is None or resources.cnv_gene_positions is None:
            raise ValueError("CNV chromosome IDs and gene positions are required for E4.")
        encoders["cnv"] = CNVChromosomeTransformer(
            feature_dims["cnv"],
            resources.cnv_chromosome_ids,
            resources.cnv_gene_positions,
            d_token=hyperparameters.token_dim,
            n_heads=hyperparameters.attention_heads,
            n_layers=hyperparameters.transformer_layers,
            ff_dim=hyperparameters.feedforward_dim,
            dropout=hyperparameters.transformer_dropout,
        )
    return encoders


def build_ablation_model(
    feature_dims: dict[str, int],
    advanced_modalities: tuple[str, ...],
    resources: EncoderResources,
    *,
    hyperparameters: EncoderHyperparameters = EncoderHyperparameters(),
) -> MultiSurvModel:
    return MultiSurvModel(
        build_encoder_set(
            feature_dims,
            advanced_modalities,
            resources,
            hyperparameters=hyperparameters,
        )
    )


def select_modality_encoders(validation_results: pd.DataFrame) -> pd.DataFrame:
    """Select each advanced encoder only when it beats E0 mean validation NLL.

    This function must receive validation results only. Test metrics are not an
    input and therefore cannot leak into architecture selection.
    """

    required = {"experiment", "seed", "validation_nll", "validation_c_index"}
    if not required.issubset(validation_results.columns):
        raise ValueError(
            f"validation_results is missing {sorted(required - set(validation_results))}."
        )
    baseline = validation_results.loc[validation_results["experiment"] == "E0_mlp_control"]
    if baseline.empty:
        raise ValueError("E0_mlp_control results are required for selection.")
    baseline_by_seed = baseline.set_index("seed")
    rows: list[dict[str, object]] = []
    for experiment, modalities in EXPERIMENT_TO_ADVANCED_MODALITIES.items():
        if not modalities:
            continue
        modality = modalities[0]
        candidate = validation_results.loc[validation_results["experiment"] == experiment]
        if candidate.empty:
            raise ValueError(f"Missing validation results for {experiment}.")
        candidate_by_seed = candidate.set_index("seed")
        shared_seeds = baseline_by_seed.index.intersection(candidate_by_seed.index)
        if shared_seeds.empty:
            raise ValueError(f"No matched seeds between E0 and {experiment}.")
        baseline_nll = baseline_by_seed.loc[shared_seeds, "validation_nll"]
        candidate_nll = candidate_by_seed.loc[shared_seeds, "validation_nll"]
        delta = candidate_nll - baseline_nll
        use_advanced = float(delta.mean()) < 0.0
        rows.append(
            {
                "modality": modality,
                "selected_encoder": (
                    ADVANCED_ENCODER_NAMES[modality] if use_advanced else "VanillaMLPEncoder"
                ),
                "candidate_experiment": experiment,
                "matched_seeds": len(shared_seeds),
                "baseline_mean_validation_nll": float(baseline_nll.mean()),
                "candidate_mean_validation_nll": float(candidate_nll.mean()),
                "mean_paired_delta_nll_candidate_minus_baseline": float(delta.mean()),
                "candidate_mean_validation_c_index": float(
                    candidate_by_seed.loc[shared_seeds, "validation_c_index"].mean()
                ),
                "selection_rule": "advanced iff mean paired validation NLL delta < 0",
            }
        )
    return pd.DataFrame(rows)
