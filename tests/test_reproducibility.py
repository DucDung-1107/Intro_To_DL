import base64
import io
import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path

import nbformat
import torch

from multisurv4.data import MODALITIES
from multisurv4.encoders import (
    CNVChromosomeTransformer,
    VanillaMLPEncoder,
    miRNALatentTransformer,
    mRNAPathwayGAT,
)
from multisurv4.fusion import ReliabilityGatedFusion
from multisurv4.heads import DiscreteSurvivalHead
from multisurv4.oscar import (
    ClinicalParquetOrderAdapter,
    EncoderResources,
    FEATURE_WIDTHS,
    GatedSurvivalModel,
)


ROOT = Path(__file__).resolve().parents[1]


def embedded_files(notebook):
    setup = "".join(notebook["cells"][2]["source"])
    payload, = re.findall(r"(?m)^PACKAGE_B64 = '([^']+)'$", setup)
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(payload))) as archive:
        return {name: archive.read(name) for name in archive.namelist()}


def test_generated_notebook_packages_current_source(tmp_path):
    destination = tmp_path / "official.ipynb"
    subprocess.run([sys.executable, str(ROOT / "scripts/build_official_notebook.py"),
                    "--output", str(destination)], cwd=tmp_path, check=True)
    raw = json.loads(destination.read_text())
    notebook = nbformat.read(destination, as_version=4)
    nbformat.validate(notebook)
    files = embedded_files(raw)
    assert set(files) == {
        path.relative_to(ROOT / "src").as_posix()
        for path in (ROOT / "src/multisurv4").rglob("*.py")
    }
    for path, data in files.items():
        assert data == (ROOT / "src" / path).read_bytes()
    for i, cell in enumerate(notebook.cells):
        if cell.cell_type == "code":
            assert cell.outputs == [] and cell.execution_count is None
            compile(cell.source, f"generated cell {i}", "exec")


def test_shared_gate_matches_historical_notebook_and_checkpoint_keys():
    snapshot = json.loads((ROOT / "notebooks/oscar_official.ipynb").read_text())
    source = "".join(snapshot["cells"][20]["source"])
    legacy_class = source.split("\nclass ReliabilityGatedFusion(", 1)[1].split(
        "\nclass GatedMosaicSurvival(", 1)[0]
    scope = {"torch": torch, "nn": torch.nn, "FUSION_CANDIDATES": ("gated", "gated_residual")}
    exec(compile("class ReliabilityGatedFusion(" + legacy_class, "<historical gate>", "exec"), scope)
    x = torch.arange(40, dtype=torch.float32).reshape(2, 4, 5)
    mask = torch.tensor([[True, False, True, True], [True, False, False, False]])
    for mode in ("gated", "gated_residual"):
        historical = scope["ReliabilityGatedFusion"](mode, width=5).eval()
        shared = ReliabilityGatedFusion(mode, width=5).eval()
        shared.load_state_dict(historical.state_dict(), strict=True)
        expected, expected_weights = historical(x, mask)
        observed, weights = shared(x, mask)
        torch.testing.assert_close(observed, expected, rtol=0, atol=0)
        torch.testing.assert_close(weights, expected_weights, rtol=0, atol=0)
        assert torch.count_nonzero(weights[~mask]) == 0


def test_gated_model_preserves_seeded_parameters_and_checkpoint_schema():
    notebook = json.loads((ROOT / "notebooks/oscar_official.ipynb").read_text())
    body = "".join(notebook["cells"][20]["source"])
    legacy_class = body[body.index("class GatedMosaicSurvival"):body.index("def build_gated_model")]
    resources = EncoderResources(
        torch.tensor([[0, 1], [1, 0]]),
        torch.ones(1000, 1),
        torch.ones(2000, dtype=torch.long),
        torch.arange(2000),
    )
    scope = {
        "nn": torch.nn,
        "torch": torch,
        "MODALITIES": MODALITIES,
        "actual_shapes": FEATURE_WIDTHS,
        "VanillaMLPEncoder": VanillaMLPEncoder,
        "ClinicalParquetOrderAdapter": ClinicalParquetOrderAdapter,
        "mRNAPathwayGAT": mRNAPathwayGAT,
        "miRNALatentTransformer": miRNALatentTransformer,
        "CNVChromosomeTransformer": CNVChromosomeTransformer,
        "ReliabilityGatedFusion": ReliabilityGatedFusion,
        "DiscreteSurvivalHead": DiscreteSurvivalHead,
        **vars(resources),
    }
    exec(compile(legacy_class, "<historical model>", "exec"), scope)
    torch.manual_seed(42)
    old = scope["GatedMosaicSurvival"](MODALITIES, "gated")
    torch.manual_seed(42)
    new = GatedSurvivalModel(MODALITIES, resources, FEATURE_WIDTHS)
    old_state = old.state_dict()
    new_state = new.state_dict()
    assert tuple(new_state) == tuple(old_state)
    for key in old_state:
        torch.testing.assert_close(new_state[key], old_state[key], rtol=0, atol=0)
    new.load_state_dict(old_state, strict=True)
