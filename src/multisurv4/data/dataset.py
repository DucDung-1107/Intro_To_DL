"""Patient-aligned multimodal survival dataset.

All preprocessing parameters must be fitted on the training split before the
tables are passed here. A row that is absent from a modality table represents a
missing *entire modality*. NaNs within a present row are rejected because they
must be handled by a modality-specific preprocessing pipeline.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import Tensor
from torch.utils.data import Dataset

MODALITIES = ("clinical", "mrna", "mirna", "cnv")
TableLike = pd.DataFrame | str | Path


def _read_table(source: TableLike) -> pd.DataFrame:
    if isinstance(source, pd.DataFrame):
        return source.copy()

    path = Path(source)
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix in {".csv", ".tsv"}:
        return pd.read_csv(path, sep="\t" if suffix == ".tsv" else ",")
    raise ValueError(f"Unsupported table format for {path}; use CSV, TSV, or Parquet.")


def _index_by_patient(table: pd.DataFrame, patient_id_col: str) -> pd.DataFrame:
    if patient_id_col in table.columns:
        table = table.set_index(patient_id_col)
    if table.index.name is None:
        table.index.name = patient_id_col
    table.index = table.index.map(str)
    if table.index.has_duplicates:
        duplicate = table.index[table.index.duplicated()].unique().tolist()[:5]
        raise ValueError(f"Duplicate patient IDs found: {duplicate}")
    return table


class MultiModalSurvivalDataset(Dataset[dict[str, Any]]):
    """Load aligned Clinical, mRNA, miRNA, and CNV vectors by patient.

    Parameters
    ----------
    labels:
        One row per patient with patient ID, observed time, and event indicator.
    modality_tables:
        Mapping from each modality name to a numeric feature table. Patients may
        be absent from a table. Columns must already be preprocessed features.
    patient_ids:
        Optional ordered subset, typically the IDs for one fixed data split.
    modality_transforms:
        Optional per-modality tensor transforms. Fit any state on training data
        only; the dataset intentionally does not fit scalers or feature selectors.
    modality_dropout:
        Training-only probability of hiding one available modality. This is
        disabled by default and never drops the last available modality.

    Returns
    -------
    A sample dictionary with nested ``modalities``, a boolean ``modality_mask``
    ordered as ``MODALITIES``, ``time``, ``event``, and ``patient_id``. PyTorch's
    default DataLoader collation can batch this structure directly.
    """

    def __init__(
        self,
        labels: TableLike,
        modality_tables: Mapping[str, TableLike],
        *,
        patient_ids: Sequence[str] | None = None,
        patient_id_col: str = "patient_id",
        time_col: str = "time",
        event_col: str = "event",
        modality_transforms: Mapping[str, Callable[[Tensor], Tensor]] | None = None,
        modality_dropout: float = 0.0,
        seed: int = 0,
    ) -> None:
        super().__init__()
        if set(modality_tables) != set(MODALITIES):
            raise ValueError(f"modality_tables must contain exactly {MODALITIES}")
        if not 0.0 <= modality_dropout < 1.0:
            raise ValueError("modality_dropout must be in [0, 1).")

        labels_df = _index_by_patient(_read_table(labels), patient_id_col)
        missing_label_cols = {time_col, event_col} - set(labels_df.columns)
        if missing_label_cols:
            raise ValueError(f"Missing label columns: {sorted(missing_label_cols)}")

        labels_df = labels_df[[time_col, event_col]].copy()
        labels_df[time_col] = pd.to_numeric(labels_df[time_col], errors="raise")
        labels_df[event_col] = pd.to_numeric(labels_df[event_col], errors="raise")
        if labels_df.isna().any().any():
            raise ValueError("Survival labels cannot contain missing values.")
        if (~np.isfinite(labels_df[time_col].to_numpy())).any() or (labels_df[time_col] < 0).any():
            raise ValueError("Observed times must be finite and non-negative.")
        if not labels_df[event_col].isin([0, 1]).all():
            raise ValueError("Event indicators must be binary (0=censored, 1=event).")

        if patient_ids is None:
            ids = labels_df.index.tolist()
        else:
            ids = [str(patient_id) for patient_id in patient_ids]
            unknown = sorted(set(ids) - set(labels_df.index))
            if unknown:
                raise KeyError(f"Patient IDs missing from labels: {unknown[:5]}")
        if len(ids) != len(set(ids)):
            raise ValueError("patient_ids contains duplicates.")

        self.labels = labels_df
        self.patient_ids = ids
        self.time_col = time_col
        self.event_col = event_col
        self.modality_dropout = modality_dropout
        self.rng = np.random.default_rng(seed)
        self.transforms = dict(modality_transforms or {})
        unknown_transforms = set(self.transforms) - set(MODALITIES)
        if unknown_transforms:
            raise ValueError(f"Unknown transform modalities: {sorted(unknown_transforms)}")

        self.tables: dict[str, pd.DataFrame] = {}
        self.feature_dims: dict[str, int] = {}
        self.feature_names: dict[str, tuple[str, ...]] = {}
        for modality in MODALITIES:
            table = _index_by_patient(_read_table(modality_tables[modality]), patient_id_col)
            if table.shape[1] == 0:
                raise ValueError(f"{modality} has no feature columns.")
            try:
                table = table.astype(np.float32)
            except (TypeError, ValueError) as error:
                raise TypeError(f"{modality} contains non-numeric features.") from error
            self.tables[modality] = table
            self.feature_dims[modality] = table.shape[1]
            self.feature_names[modality] = tuple(map(str, table.columns))

        availability = np.column_stack(
            [self.labels.index.isin(self.tables[m].index) for m in MODALITIES]
        )
        availability_by_id = pd.DataFrame(
            availability, index=self.labels.index, columns=MODALITIES
        ).loc[self.patient_ids]
        if (~availability_by_id.any(axis=1)).any():
            bad = availability_by_id.index[~availability_by_id.any(axis=1)].tolist()[:5]
            raise ValueError(f"Patients with no available modality: {bad}")

    def __len__(self) -> int:
        return len(self.patient_ids)

    def __getitem__(self, index: int) -> dict[str, Any]:
        patient_id = self.patient_ids[index]
        values: dict[str, Tensor] = {}
        available: list[bool] = []

        for modality in MODALITIES:
            table = self.tables[modality]
            is_available = patient_id in table.index
            available.append(is_available)
            if is_available:
                array = table.loc[patient_id].to_numpy(dtype=np.float32, copy=True)
                if not np.isfinite(array).all():
                    raise ValueError(
                        f"{modality} row for {patient_id} has NaN/inf; impute using train-only rules."
                    )
                tensor = torch.from_numpy(array)
            else:
                tensor = torch.zeros(self.feature_dims[modality], dtype=torch.float32)
            if modality in self.transforms:
                tensor = self.transforms[modality](tensor)
                if not is_available:
                    # Preserve the missing-modality contract even for transforms
                    # whose zero input maps to a non-zero output.
                    tensor = torch.zeros_like(tensor)
            values[modality] = tensor

        mask = torch.tensor(available, dtype=torch.bool)
        if self.modality_dropout > 0 and mask.sum() > 1 and self.rng.random() < self.modality_dropout:
            candidates = torch.flatnonzero(mask).numpy()
            dropped = int(self.rng.choice(candidates))
            modality = MODALITIES[dropped]
            mask[dropped] = False
            values[modality] = torch.zeros_like(values[modality])

        label = self.labels.loc[patient_id]
        return {
            "patient_id": patient_id,
            "modalities": values,
            "modality_mask": mask,
            "time": torch.tensor(float(label[self.time_col]), dtype=torch.float32),
            "event": torch.tensor(bool(label[self.event_col]), dtype=torch.bool),
        }
