"""Model assembly for the OSCAR experiment and its inference service."""

from collections.abc import Collection, Mapping

import torch
from torch import Tensor, nn

from multisurv4.data import MODALITIES
from multisurv4.encoders.oscar import (
    CLINICAL_CARDINALITIES,
    FEATURE_WIDTHS,
    ClinicalParquetOrderAdapter,
    EncoderResources,
    build_encoders,
)
from multisurv4.fusion import ReliabilityGatedFusion
from multisurv4.heads import DiscreteSurvivalHead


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
