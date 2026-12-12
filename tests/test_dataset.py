import pandas as pd
import pytest
import torch

from multisurv4.data.dataset import MODALITIES, MultiModalSurvivalDataset


def _tables() -> dict[str, pd.DataFrame]:
    return {
        name: pd.DataFrame(
            {"patient_id": ["p1", "p2"], f"{name}_0": [1.0, 2.0], f"{name}_1": [3.0, 4.0]}
        )
        for name in MODALITIES
    }


def test_missing_modality_is_zero_filled_and_masked() -> None:
    labels = pd.DataFrame(
        {"patient_id": ["p1", "p2"], "time": [2.0, 3.0], "event": [1, 0]}
    )
    tables = _tables()
    tables["mirna"] = tables["mirna"].query("patient_id == 'p1'")
    dataset = MultiModalSurvivalDataset(labels, tables)

    sample = dataset[1]
    assert sample["patient_id"] == "p2"
    assert sample["modality_mask"].tolist() == [True, True, False, True]
    assert torch.equal(sample["modalities"]["mirna"], torch.zeros(2))
    assert sample["event"].item() is False


def test_nan_in_present_row_is_rejected_at_access() -> None:
    labels = pd.DataFrame({"patient_id": ["p1"], "time": [2.0], "event": [1]})
    tables = {name: table.query("patient_id == 'p1'") for name, table in _tables().items()}
    tables["cnv"].loc[:, "cnv_0"] = float("nan")
    dataset = MultiModalSurvivalDataset(labels, tables)
    with pytest.raises(ValueError, match="impute using train-only rules"):
        _ = dataset[0]

