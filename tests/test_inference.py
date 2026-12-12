"""Exercise the API with a real neural checkpoint and synthetic assay rows."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pandas as pd
import torch
from fastapi.testclient import TestClient

from multisurv4.oscar import FEATURE_WIDTHS


ROOT = Path(__file__).resolve().parents[1]


def test_inference_mounts_checkpoint_and_validates_processed_rows(tmp_path, monkeypatch):
    torch.manual_seed(42)
    spec = spec_from_file_location("oscar_inference_test", ROOT / "services/inference/app.py")
    service = module_from_spec(spec)
    spec.loader.exec_module(service)

    artifacts = tmp_path / "models"
    resources = artifacts / "resource_cache"
    resources.mkdir(parents=True)
    torch.save(torch.tensor([[0, 1], [1, 0]]), resources / "mrna_edge_index.pt")
    torch.save(torch.ones(1000, 1), resources / "gene_to_pathway.pt")
    pd.DataFrame({"chromosome_id": [1] * 2000, "gene_position": range(2000)}).to_csv(
        resources / "cnv_gene_metadata.csv", index=False
    )
    model = service.load_model(resources)
    checkpoint = artifacts / "full/gated_fusion/gated/seed_42/best.pt"
    checkpoint.parent.mkdir(parents=True)
    torch.save({"state_dict": model.state_dict()}, checkpoint)
    del model

    data = tmp_path / "data"
    data.mkdir()
    uploads = {}
    for modality, width in FEATURE_WIDTHS.items():
        values = [1.0] * 9 + [0.5] if modality == "clinical" else [0] * width
        frame = pd.DataFrame([values], columns=[f"feature_{i}" for i in range(width)])
        frame.index = pd.Index(["synthetic-patient"], name="patient_id")
        frame.to_parquet(data / service.FEATURE_FILES[modality])
        uploads[modality] = (f"{modality}.csv", frame.to_csv(), "text/csv")
    monkeypatch.setenv("OSCAR_ARTIFACTS", str(artifacts))
    monkeypatch.setenv("OSCAR_DATA", str(data))

    with TestClient(service.app) as client:
        assert client.get("/health").json()["status"] == "ready"
        assert len(client.get("/schema/clinical").json()["features"]) == 10
        response = client.post("/predict", files=uploads)
        assert response.status_code == 200, response.text
        prediction = response.json()
        curve = prediction["survival"]
        assert len(curve) == 30 and all(0.0 <= x <= 1.0 for x in curve)
        assert all(a >= b for a, b in zip(curve, curve[1:]))
        assert prediction["neural_blend_weight"] == 1.0
        uploads["cnv"] = ("cnv.csv", "unknown_gene\n1\n", "text/csv")
        assert client.post("/predict", files=uploads).status_code == 422
