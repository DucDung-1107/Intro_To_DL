"""Model assembly for the OSCAR experiment and its inference service."""

from collections.abc import Collection, Mapping
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from multisurv4.data import MODALITIES
from multisurv4.encoders import (
    ClinicalFTTransformer,
    CNVChromosomeTransformer,
    VanillaMLPEncoder,
    miRNALatentTransformer,
    mRNAPathwayGAT,
)
from multisurv4.fusion import ReliabilityGatedFusion
from multisurv4.heads import DiscreteSurvivalHead


CLINICAL_CARDINALITIES = (33, 2, 8, 3, 3, 3, 3, 3, 20)
FEATURE_WIDTHS = {"clinical": 10, "mrna": 1000, "mirna": 1881, "cnv": 2000}


@dataclass(frozen=True)
class EncoderResources:
    """Graph and chromosome tensors aligned with the training feature panels."""

    mrna_edge_index: Tensor
    gene_to_pathway: Tensor
    cnv_chromosome_ids: Tensor
    cnv_gene_positions: Tensor


class ClinicalParquetOrderAdapter(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = ClinicalFTTransformer(
            CLINICAL_CARDINALITIES, d_token=64, n_heads=4, n_layers=2, ff_dim=128, dropout=0.1
        )

    def forward(self, values: Tensor, availability: Tensor) -> Tensor:
        # Prepared data stores nine one-based categories, followed by age.
        transformed = torch.cat((values[:, -1:], values[:, :9] - 1.0), dim=1)
        return self.encoder(transformed, availability)


def build_encoders(
    advanced: Collection[str], resources: EncoderResources, feature_widths: Mapping[str, int]
) -> dict[str, nn.Module]:
    # Construct the MLPs before replacing branches to preserve the seeded
    # weight-initialisation order of the original benchmark.
    encoders = {
        name: VanillaMLPEncoder(feature_widths[name], hidden_dims=(512, 512), dropout=0.2)
        for name in MODALITIES
    }
    if "clinical" in advanced:
        encoders["clinical"] = ClinicalParquetOrderAdapter()
    if "mrna" in advanced:
        encoders["mrna"] = mRNAPathwayGAT(
            resources.mrna_edge_index, resources.gene_to_pathway, node_dim=32,
            gat_hidden_dim=32, gat_out_dim=64, heads=4, attention_hidden_dim=32, dropout=0.1,
        )
    if "mirna" in advanced:
        encoders["mirna"] = miRNALatentTransformer(
            d_token=64, num_latents=32, n_heads=4, n_self_layers=2, ff_dim=128, dropout=0.1,
        )
    if "cnv" in advanced:
        encoders["cnv"] = CNVChromosomeTransformer(
            feature_widths["cnv"], resources.cnv_chromosome_ids, resources.cnv_gene_positions,
            num_copy_states=3, copy_state_min=0, d_token=64, n_heads=4,
            n_layers=2, ff_dim=128, dropout=0.1, attention_scope="chromosome",
        )
    return encoders


class GatedSurvivalModel(nn.Module):
    def __init__(
        self, advanced: Collection[str], resources: EncoderResources,
        feature_widths: Mapping[str, int], fusion_kind: str = "gated",
    ) -> None:
        super().__init__()
        self.encoders = nn.ModuleDict(build_encoders(advanced, resources, feature_widths))
        self.fusion = ReliabilityGatedFusion(fusion_kind)
        self.survival_head = DiscreteSurvivalHead()

    def _encode(self, name: str, values: Tensor, availability: Tensor) -> Tensor:
        return self.encoders[name](values, availability)

    def forward(
        self, modalities: Mapping[str, Tensor], modality_mask: Tensor, return_details: bool = False
    ) -> Tensor | dict[str, Tensor]:
        representations = torch.stack([
            self._encode(name, modalities[name], modality_mask[:, i])
            for i, name in enumerate(MODALITIES)
        ], dim=1)
        embedding, weights = self.fusion(representations, modality_mask)
        logits = self.survival_head(embedding)
        if return_details:
            return {"conditional_survival_logits": logits, "embedding": embedding,
                    "weights": weights, "representations": representations}
        return logits
