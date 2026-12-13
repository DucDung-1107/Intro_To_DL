"""Real OSCAR inference service for the frozen selected model artifacts.

Input files are one-row CSV/TSV tables in the exact processed feature schema
released with the project.  The service intentionally rejects raw/unmapped
omics values: accepting a different preprocessing contract would make a
patient-level prediction scientifically invalid.
"""
from __future__ import annotations

import io
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import joblib
import numpy as np
import pandas as pd
import torch
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from multisurv4.data import MODALITIES
from multisurv4.oscar import EncoderResources, FEATURE_WIDTHS, GatedSurvivalModel

FEATURE_FILES = {"clinical": "clinical.parquet", "mrna": "mRNA.parquet", "mirna": "miRNA.parquet", "cnv": "CNV.parquet"}
DISPLAY = {"clinical": "clinical", "mrna": "mRNA", "mirna": "miRNA", "cnv": "CNV"}


def load_model(resources: Path) -> GatedSurvivalModel:
    edge = torch.load(resources / "mrna_edge_index.pt", map_location="cpu", weights_only=True)
    pathways = torch.load(resources / "gene_to_pathway.pt", map_location="cpu", weights_only=True)
    cnv = pd.read_csv(resources / "cnv_gene_metadata.csv")
    encoder_resources = EncoderResources(
        edge, pathways, torch.as_tensor(cnv.chromosome_id.to_numpy()),
        torch.as_tensor(cnv.gene_position.to_numpy()),
    )
    return GatedSurvivalModel(MODALITIES, encoder_resources, FEATURE_WIDTHS)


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
    def __init__(self, artifacts: Path, data: Path) -> None:
        from pyarrow.parquet import read_schema

        self.columns = {}
        for modality, filename in FEATURE_FILES.items():
            schema = read_schema(data / filename)
            index_columns = (schema.pandas_metadata or {}).get("index_columns", [])
            self.columns[modality] = [name for name in schema.names if name not in index_columns]
        self.model = load_model(artifacts / "resource_cache")
        results = artifacts / "full"
        checkpoint = torch.load(results / "gated_fusion" / "gated" / "seed_42" / "best.pt", map_location="cpu", weights_only=True)
        self.model.load_state_dict(checkpoint["state_dict"], strict=True)
        self.model.eval()
        # The neural checkpoint is independently deployable.  The optional RSF
        # stack is loaded only where scikit-survival is available (the Windows
        # CPython 3.13 runner used for development has no compatible ecos wheel).
        self.neural_weight = 1.0
        self.rsf = None
        try:
            forest = joblib.load(results / "gated_rsf_stack" / "seed_42" / "rsf.joblib")
        except (FileNotFoundError, ModuleNotFoundError):
            pass
        else:
            self.neural_weight = float(pd.read_csv(results / "rsf_blend_selected_weight_by_seed.csv").query("seed == 42").neural_weight.iloc[0])
            self.rsf = forest

    def predict(self, rows: dict[str, np.ndarray]) -> dict:
        tensors = {m: torch.from_numpy(np.array(rows[m], dtype=np.float32, copy=True)).unsqueeze(0) for m in MODALITIES}
        mask = torch.ones((1, 4), dtype=torch.bool)
        # PyG sparse buffers use version counters internally; ``no_grad`` is
        # safe here while ``inference_mode`` is not compatible with them.
        with torch.no_grad():
            output = self.model(tensors, mask, return_details=True)
            neural = torch.sigmoid(output["conditional_survival_logits"]).cumprod(dim=1).cpu().numpy()[0]
            embedding = output["embedding"].cpu().numpy()
            weights = output["weights"].cpu().numpy()[0]
        curve = neural
        if self.rsf is not None:
            (fn,) = self.rsf.predict_survival_function(embedding)
            positions = np.searchsorted(fn.x, np.arange(1, 31), side="right") - 1
            rsf = np.ones(30, dtype=float)
            valid = positions >= 0
            rsf[valid] = fn.y[positions[valid]]
            curve = self.neural_weight * neural + (1 - self.neural_weight) * rsf
        curve = np.minimum.accumulate(np.clip(curve, 0.0, 1.0))
        return {
            "years": list(range(1, 31)), "survival": [round(float(v), 6) for v in curve],
            "one_year": round(float(curve[0]), 6), "three_year": round(float(curve[2]), 6), "five_year": round(float(curve[4]), 6),
            "risk_score": round(float(1.0 - curve[4]), 6),
            "modality_attribution": {DISPLAY[m]: round(float(weights[i]), 6) for i, m in enumerate(MODALITIES)},
            "model": "frozen selected gated neural–RSF ensemble (seed 42)" if self.rsf is not None else "frozen selected gated neural model (seed 42)", "neural_blend_weight": self.neural_weight,
        }


@asynccontextmanager
async def lifespan(app: FastAPI):
    configured_root = os.environ.get("OSCAR_ROOT")
    root = Path(configured_root) if configured_root else Path(__file__).resolve().parents[2]
    artifacts = Path(os.environ.get(
        "OSCAR_ARTIFACTS", root / "oscar-inference-artifacts" / "mosaic_encoder_ablation"))
    data = Path(os.environ.get(
        "OSCAR_DATA", root / "oscar-processed-data" / "multisurv_paper_compatible" / "full_dataset"))
    app.state.engine = Engine(artifacts, data)
    yield


app = FastAPI(title="OSCAR inference API", version="1.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.get("/health")
def health(request: Request) -> dict:
    engine = request.app.state.engine
    return {"status": "ready", "modalities": {DISPLAY[m]: len(engine.columns[m]) for m in MODALITIES}}


@app.get("/schema/{modality}")
def schema(modality: str, request: Request) -> dict:
    if modality not in MODALITIES:
        raise HTTPException(404, "Use clinical, mrna, mirna, or cnv.")
    return {"modality": modality, "features": request.app.state.engine.columns[modality]}


@app.post("/predict")
def predict(
    request: Request,
    clinical: Annotated[UploadFile, File(...)],
    mrna: Annotated[UploadFile, File(...)],
    mirna: Annotated[UploadFile, File(...)],
    cnv: Annotated[UploadFile, File(...)],
) -> dict:
    engine = request.app.state.engine
    uploads = {"clinical": clinical, "mrna": mrna, "mirna": mirna, "cnv": cnv}
    try:
        rows = {m: read_row(uploads[m], m, engine.columns[m]) for m in MODALITIES}
        return engine.predict(rows)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
