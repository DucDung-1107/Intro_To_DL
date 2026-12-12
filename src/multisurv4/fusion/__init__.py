"""Mask-aware late and inter-fusion implementations."""

from multisurv4.fusion.gated import ReliabilityGatedFusion
from multisurv4.fusion.max import MaskedMaxFusion

__all__ = ["MaskedMaxFusion", "ReliabilityGatedFusion"]
