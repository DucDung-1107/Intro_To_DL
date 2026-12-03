"""Real OSCAR inference service for the frozen selected model artifacts.

Input files are one-row CSV/TSV tables in the exact processed feature schema
released with the project.  The service intentionally rejects raw/unmapped
omics values: accepting a different preprocessing contract would make a
patient-level prediction scientifically invalid.
"""
from __future__ import annotations

import io
import os
import sys
from pathlib import Path
from typing import Annotated

import joblib
import numpy as np
import pandas as pd
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from torch import nn

ROOT = Path(os.environ.get("OSCAR_ROOT", Path(__file__).resolve().parents[1]))
ARTIFACTS = ROOT / "oscar-inference-artifacts" / "mosaic_encoder_ablation"
DATA = ROOT / "oscar-processed-data" / "multisurv_paper_compatible" / "full_dataset"
PACKAGE_ROOT = ARTIFACTS.parent / "mosaic_embedded"
sys.path.insert(0, str(PACKAGE_ROOT))

from multisurv4.data import MODALITIES
from multisurv4.encoders import (  # noqa: E402
    CNVChromosomeTransformer,
    ClinicalFTTransformer,
    mRNAPathwayGAT,
    miRNALatentTransformer,
)
from multisurv4.heads import DiscreteSurvivalHead  # noqa: E402

FEATURE_FILES = {"clinical": "clinical.parquet", "mrna": "mRNA.parquet", "mirna": "miRNA.parquet", "cnv": "CNV.parquet"}
DISPLAY = {"clinical": "clinical", "mrna": "mRNA", "mirna": "miRNA", "cnv": "CNV"}


class ClinicalParquetOrderAdapter(nn.Module):
    """Reproduce the training-time clinical column adapter exactly."""
    def __init__(self) -> None:
        super().__init__()
        self.encoder = ClinicalFTTransformer((33, 2, 8, 3, 3, 3, 3, 3, 20), d_token=64, n_heads=4, n_layers=2, ff_dim=128, dropout=.1)

    def forward(self, x: torch.Tensor, available: torch.Tensor) -> torch.Tensor:
        return self.encoder(torch.cat((x[:, -1:], x[:, :9] - 1.0), dim=1), available)


class ReliabilityGatedFusion(nn.Module):
    def __init__(self, width: int = 512) -> None:
        super().__init__()
        self.score = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 128), nn.Tanh(), nn.Linear(128, 1))
        self.logit_gated_mix = nn.Parameter(torch.tensor(0.0))  # checkpoint compatibility; unused by selected gated model
        self.norm = nn.LayerNorm(width)

    def forward(self, representations: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.score(representations).squeeze(-1).masked_fill(~mask.bool(), -torch.inf)
        weights = torch.softmax(logits, dim=1)
        return self.norm((representations * weights.unsqueeze(-1)).sum(dim=1)), weights


class OSCARModel(nn.Module):
    def __init__(self, resources: Path) -> None:
        super().__init__()
        edge = torch.load(resources / "mrna_edge_index.pt", map_location="cpu", weights_only=True)
        pathways = torch.load(resources / "gene_to_pathway.pt", map_location="cpu", weights_only=True)
        cnv = pd.read_csv(resources / "cnv_gene_metadata.csv")
        self.encoders = nn.ModuleDict({
            "clinical": ClinicalParquetOrderAdapter(),
            "mrna": mRNAPathwayGAT(edge, pathways, node_dim=32, gat_hidden_dim=32, gat_out_dim=64, heads=4, attention_hidden_dim=32, dropout=.1),
            "mirna": miRNALatentTransformer(d_token=64, num_latents=32, n_heads=4, n_self_layers=2, ff_dim=128, dropout=.1),
            "cnv": CNVChromosomeTransformer(2000, torch.tensor(cnv.chromosome_id.to_numpy()), torch.tensor(cnv.gene_position.to_numpy()), num_copy_states=3, copy_state_min=0, d_token=64, n_heads=4, n_layers=2, ff_dim=128, dropout=.1, attention_scope="chromosome"),
        })
        self.fusion = ReliabilityGatedFusion()
        self.survival_head = DiscreteSurvivalHead()

    def forward(self, modalities: dict[str, torch.Tensor], mask: torch.Tensor) -> dict[str, torch.Tensor]:
        representations = torch.stack([self.encoders[name](modalities[name], mask[:, i]) for i, name in enumerate(MODALITIES)], dim=1)
        embedding, weights = self.fusion(representations, mask)
        return {"logits": self.survival_head(embedding), "embedding": embedding, "weights": weights}


def read_row(upload: UploadFile, modality: str, expected: list[str]) -> np.ndarray:
    if not upload.filename:
        raise ValueError(f"{DISPLAY[modality]} file is required.")
    raw = upload.file.read()
    if not raw:
        raise ValueError(f"{DISPLAY[modality]} file is empty.")
    separator = "\t" if upload.filename.lower().endswith(".tsv") else ","
    frame = pd.read_csv(io.BytesIO(raw), sep=separator)
    if len(frame) != 1:
        raise ValueError(f"{DISPLAY[modality]} must contain exactly one patient row; received {len(frame)} rows.")
    identifier_columns = {"patient_id", "submitter_id", "sample_id"}
    frame = frame.drop(columns=[x for x in frame.columns if x.lower() in identifier_columns], errors="ignore")
    missing = [x for x in expected if x not in frame.columns]
    extra = [x for x in frame.columns if x not in expected]
    if missing or extra:
        detail = []
        if missing: detail.append(f"missing {len(missing)} required feature IDs (e.g. {missing[:3]})")
        if extra: detail.append(f"contains {len(extra)} unknown feature IDs (e.g. {extra[:3]})")
        raise ValueError(f"{DISPLAY[modality]} schema mismatch: {'; '.join(detail)}.")
    values = pd.to_numeric(frame.loc[:, expected].iloc[0], errors="coerce").to_numpy(dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError(f"{DISPLAY[modality]} contains missing, non-numeric, or infinite values.")
    if modality == "cnv" and (not np.equal(values, np.round(values)).all() or np.any((values < 0) | (values > 2))):
        raise ValueError("CNV states must be integer values in the processed range 0, 1, or 2.")
    return values


class Engine:
    def __init__(self) -> None:
        self.columns = {m: pd.read_parquet(DATA / file).columns.astype(str).tolist() for m, file in FEATURE_FILES.items()}
        self.model = OSCARModel(ARTIFACTS / "resource_cache")
        checkpoint = torch.load(ARTIFACTS / "full" / "gated_fusion" / "gated" / "seed_42" / "best.pt", map_location="cpu", weights_only=False)
        self.model.load_state_dict(checkpoint["state_dict"], strict=True)
        self.model.eval()
        # The neural checkpoint is independently deployable.  The optional RSF
        # stack is loaded only where scikit-survival is available (the Windows
        # CPython 3.13 runner used for development has no compatible ecos wheel).
        self.neural_weight = 1.0
        self.rsf = None
        try:
            self.rsf = joblib.load(ARTIFACTS / "full" / "gated_rsf_stack" / "seed_42" / "rsf.joblib")
            self.neural_weight = float(pd.read_csv(ARTIFACTS / "full" / "rsf_blend_selected_weight_by_seed.csv").query("seed == 42").neural_weight.iloc[0])
        except ModuleNotFoundError:
            pass

    def predict(self, rows: dict[str, np.ndarray]) -> dict:
        tensors = {m: torch.from_numpy(np.array(rows[m], dtype=np.float32, copy=True)).unsqueeze(0) for m in MODALITIES}
        mask = torch.ones((1, 4), dtype=torch.bool)
        # PyG sparse buffers use version counters internally; ``no_grad`` is
        # safe here while ``inference_mode`` is not compatible with them.
        with torch.no_grad():
            output = self.model(tensors, mask)
            neural = torch.sigmoid(output["logits"]).cumprod(dim=1).cpu().numpy()[0]
            embedding = output["embedding"].cpu().numpy()
            weights = output["weights"].cpu().numpy()[0]
        curve = neural
        if self.rsf is not None:
            rsf_functions = self.rsf.predict_survival_function(embedding)
            rsf = np.asarray([fn(float(year)) for year in range(1, 31)], dtype=float)
            curve = self.neural_weight * neural + (1 - self.neural_weight) * rsf
        curve = np.minimum.accumulate(np.clip(curve, 0.0, 1.0))
        return {
            "years": list(range(1, 31)), "survival": [round(float(v), 6) for v in curve],
            "one_year": round(float(curve[0]), 6), "three_year": round(float(curve[2]), 6), "five_year": round(float(curve[4]), 6),
            "risk_score": round(float(1.0 - curve[4]), 6),
            "modality_attribution": {DISPLAY[m]: round(float(weights[i]), 6) for i, m in enumerate(MODALITIES)},
            "model": "frozen selected gated neural–RSF ensemble (seed 42)" if self.rsf is not None else "frozen selected gated neural model (seed 42)", "neural_blend_weight": self.neural_weight,
        }


engine = Engine()
app = FastAPI(title="OSCAR inference API", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.get("/health")
def health() -> dict:
    return {"status": "ready", "modalities": {DISPLAY[m]: len(engine.columns[m]) for m in MODALITIES}}


@app.get("/schema/{modality}")
def schema(modality: str) -> dict:
    if modality not in MODALITIES:
        raise HTTPException(404, "Use clinical, mrna, mirna, or cnv.")
    return {"modality": modality, "features": engine.columns[modality]}


@app.post("/predict")
def predict(
    clinical: Annotated[UploadFile, File(...)],
    mrna: Annotated[UploadFile, File(...)],
    mirna: Annotated[UploadFile, File(...)],
    cnv: Annotated[UploadFile, File(...)],
) -> dict:
    uploads = {"clinical": clinical, "mrna": mrna, "mirna": mirna, "cnv": cnv}
    try:
        rows = {m: read_row(uploads[m], m, engine.columns[m]) for m in MODALITIES}
        return engine.predict(rows)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(status_code=500, detail=f"Inference failed safely: {error}") from error
