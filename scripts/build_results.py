"""Rebuild the pooled test comparison from persisted notebook tables."""
from __future__ import annotations

import io
import json
from pathlib import Path

import pandas as pd

if __package__:
    from .report_assets import extract_plots, literature, write_table
else:
    from report_assets import extract_plots, literature, write_table


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report/model_metrics_pooled_comparison.csv"
MAIN = ("C_index", "Ctd", "IBS_paper", "INBLL_paper")
EXTRA = ("C_native", "C_index_5y", "IBS_annual", "test_nll")
METRICS = (*MAIN, *EXTRA)
BASELINE = "notebooks/baselines/Train_MultiSurv_Paper_Faithful.ipynb"
COX = "notebooks/baselines/cox.ipynb"
INTERFUSION = "notebooks/ablations/interfusion.ipynb"
ENCODER = "notebooks/ablations/encoders.ipynb"
OFFICIAL = "notebooks/oscar_official.ipynb"
TREE_REFERENCE = "notebooks/baselines/survival_trees_reference.ipynb"
TREE_MIMIR = "notebooks/baselines/survival_trees_mimir.ipynb"
SEEDS = (42, 43, 44)

COLUMNS = [
    "source_notebook", "result_origin", "model", "cancer_type", "split",
    "statistic", "seed", "n", "deaths", *MAIN, "metric_grid_start_y",
    "metric_grid_end_y", *[f"{m}_{b}" for m in MAIN for b in ("lo", "hi")],
    *[f"{m}_sd" for m in MAIN], "reason", "protocol", "neural_weight",
    *EXTRA, *[f"{m}_{b}" for m in EXTRA for b in ("lo", "hi", "sd")],
    "source_file", "input_modalities",
]


def displayed_table(source: str, cell: int, required: set[str]) -> pd.DataFrame:
    notebook = json.loads((ROOT / source).read_text(encoding="utf-8-sig"))
    for output in notebook["cells"][cell]["outputs"]:
        html = "".join(output.get("data", {}).get("text/html", []))
        if "<table" not in html:
            continue
        for table in pd.read_html(io.StringIO(html)):
            if required <= set(table.columns):
                return table
    raise ValueError(f"No saved table in {source}, cell index {cell}: {sorted(required)}")


def rows(source: str, protocol: str, frame: pd.DataFrame) -> list[dict]:
    frame = frame.rename(columns={"events": "deaths", "IBS_annual_1to5": "IBS_annual",
                                  "IBS_annual_1to5_lo": "IBS_annual_lo",
                                  "IBS_annual_1to5_hi": "IBS_annual_hi"})
    if not (frame["n"].eq(1092) & frame["deaths"].eq(354)).all():
        raise ValueError(f"Unexpected pooled cohort in {source}")
    return frame.assign(
        source_notebook=source, result_origin="saved_notebook_output",
        protocol=protocol, split="test", cancer_type="Pooled",
        statistic="point_estimate",
    ).to_dict("records")


def seed_rows(source: str, protocol: str, detail: pd.DataFrame, summary: pd.DataFrame) -> list[dict]:
    if set(detail.model) != set(summary.model) or not detail.groupby("model")["seed"].apply(
        lambda s: tuple(sorted(s)) == SEEDS
    ).all():
        raise ValueError(f"Incomplete or duplicate seeds in {source}")
    grouped = detail.groupby("model")
    mean_rows = []
    for item in summary.to_dict("records"):
        model = item["model"]
        block = grouped.get_group(model)
        record = {"model": model, "n": block["n"].iloc[0], "deaths": block["deaths"].iloc[0]}
        for metric in METRICS:
            mean = item.get(f"{metric}_mean")
            if mean is None:
                continue
            if metric in block and abs(mean - block[metric].mean()) > 1.1e-6:
                raise ValueError(f"Mismatch in saved {model} mean for {metric}")
            record[metric] = mean
            record[f"{metric}_sd"] = item.get(
                f"{metric}_std", block[metric].std() if metric in block else None)
        for key in ("metric_grid_start_y", "metric_grid_end_y"):
            if key in block and block[key].nunique() == 1:
                record[key] = block[key].iloc[0]
        mean_rows.append(record)
    combined = rows(source, protocol, pd.DataFrame(mean_rows))
    for record in combined:
        record.update(statistic="mean_over_3_test_seeds", seed="42,43,44")
    per_seed = rows(source, protocol, detail)
    for record in per_seed:
        record["seed"] = str(int(record["seed"]))
    return combined + per_seed


def main() -> None:
    output = []
    baseline = displayed_table(BASELINE, 5, {"cancer_type", *MAIN})
    output.extend(rows(BASELINE, "paper_strict_4modality", baseline.loc[
        baseline.cancer_type.eq("Pooled")].assign(model="MultiSurv_4M_paper_faithful")))

    for source, cell, protocol in [(COX, 2, "classical_cox"),
                                    (INTERFUSION, 4, "tokenized_interfusion_v5")]:
        frame = displayed_table(source, cell, {"model", "cancer_type", *MAIN})
        output.extend(rows(source, protocol, frame.loc[frame.cancer_type.eq("Pooled")]))

    for source, cell, protocol in [(TREE_REFERENCE, 22, "tree_reference_no_imputation"),
                                    (TREE_MIMIR, 16, "tree_v4_2_mimir_inference_imputation")]:
        frame = displayed_table(source, cell, {"model", "C_native", "Ctd", "IBS_paper"})
        output.extend(rows(source, protocol, frame))

    for source, protocol, detail_cell, summary_cell, identifier, marker in [
        (ENCODER, "encoder_ablation_hardmax", 21, 23, "experiment", "test_nll_mean"),
        (OFFICIAL, "official_oscar_gated_rsf", 28, 29, "model", "Ctd_mean"),
    ]:
        detail = displayed_table(source, detail_cell, {identifier, "seed", "cohort_type", "Ctd"})
        summary = displayed_table(source, summary_cell, {identifier, marker, "Ctd_mean"})
        output.extend(seed_rows(
            source, protocol,
            detail.loc[detail.cohort_type.eq("pooled")].rename(columns={identifier: "model"}),
            summary.rename(columns={identifier: "model"}),
        ))

    # Keep the earlier transcript-supplied comparisons identifiable. Their
    # notebooks contain code but no persisted numerical output.
    supplemental = [
        ("max", .7755, .7758, .1613, .4806, .7516, .7977, .7525, .7981, .1505, .1766, .4559, .5109),
        ("masked_max", .7816, .7818, .1579, .4734, .7568, .8034, .7578, .8038, .1444, .1751, .4395, .5220),
        ("mean", .7767, .7765, .1591, .4786, .7512, .7984, .7515, .7983, .1470, .1743, .4487, .5184),
        ("concat", .7399, .7398, .3325, 1.0265, .7147, .7651, .7147, .7655, .3061, .3667, .9313, 1.1256),
        ("gated", .7860, .7868, .1612, .4848, .7618, .8083, .7625, .8090, .1491, .1768, .4546, .5263),
        ("attention", .7828, .7834, .1577, .4756, .7581, .8039, .7599, .8051, .1453, .1725, .4427, .5234),
        ("MultiSurv_4M_Max_Control", .7466, .7477, .1570, .4729, *(None,) * 8),
        ("MultiSurv_4M_Max_plus_DACMVA", .7323, .7342, .1801, .5336, *(None,) * 8),
    ]
    columns = ["model", *MAIN, *[f"{m}_{b}" for m in MAIN for b in ("lo", "hi")]]
    for i, item in enumerate(supplemental):
        source = ("notebooks/ablations/late_fusion.ipynb" if i < 6
                  else "notebooks/imputation/dacmva.ipynb")
        frame = pd.DataFrame([item], columns=columns).assign(
            n=1092, deaths=354, metric_grid_start_y=0.0, metric_grid_end_y=15.3877)
        record, = rows(source, "late_fusion_alternatives" if i < 6 else "dacmva", frame)
        record["result_origin"] = "user_supplied_table"
        output.append(record)

    output.extend(literature(ROOT))
    table = pd.DataFrame(output, columns=COLUMNS)
    table = table.astype({"n": "Int64", "deaths": "Int64"})
    write_table(OUT.parent, table, MAIN)
    extract_plots(ROOT, {
        BASELINE: [("multisurv", 11, 0)],
        TREE_REFERENCE: [("permutation", 27, 3)],
        ENCODER: [("training", 18, 0), ("encoders", 22, 0)],
        INTERFUSION: [("gates", 4, 4), ("control", 4, 6),
                      ("finetuned", 4, 9), ("scratch", 4, 12)],
    })
    table = table.sort_values(["protocol", "statistic", "model", "seed"])
    table.to_csv(OUT, index=False, float_format="%.6f")
    print(f"Wrote {len(table)} pooled results to {OUT}")


if __name__ == "__main__":
    main()
