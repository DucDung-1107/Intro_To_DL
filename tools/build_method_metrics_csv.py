"""Create one pooled-test metric table from the saved notebook outputs.

Only results already present in notebooks (or explicitly supplied in the current
conversation where a notebook has no saved output) are included.  Unrun notebooks
are intentionally absent rather than filled with speculative values.
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "model_metrics_pooled_comparison.csv"

COLUMNS = [
    "source_notebook", "result_origin", "model", "cancer_type", "split", "statistic", "seed",
    "n", "deaths", "C_index", "Ctd", "IBS_paper", "INBLL_paper",
    "metric_grid_start_y", "metric_grid_end_y",
    "C_index_lo", "C_index_hi", "Ctd_lo", "Ctd_hi",
    "IBS_paper_lo", "IBS_paper_hi", "INBLL_paper_lo", "INBLL_paper_hi",
    "C_index_sd", "Ctd_sd", "IBS_paper_sd", "INBLL_paper_sd", "reason",
]


def row(source: str, origin: str, model: str, **values: object) -> dict[str, object]:
    result = {column: None for column in COLUMNS}
    result.update({
        "source_notebook": source,
        "result_origin": origin,
        "model": model,
        "cancer_type": "Pooled",
        "split": "test",
        "statistic": "point_estimate",
        "n": 1092,
        "deaths": 354,
    })
    result.update(values)
    return result


def notebook(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rsf_rows() -> list[dict[str, object]]:
    """Read the complete displayed pooled RSF/GBSA table from its HTML output."""
    path = ROOT / "src" / "introdl-rsf-gbsa.ipynb"
    for cell in notebook(path)["cells"]:
        for output in cell.get("outputs", []):
            html = output.get("data", {}).get("text/html")
            if not html:
                continue
            if isinstance(html, list):
                html = "".join(html)
            try:
                table = pd.read_html(io.StringIO(html))[0]
            except (ValueError, ImportError):
                continue
            if not {"model", "n", "C_index", "Ctd", "IBS_paper", "INBLL_paper"}.issubset(table.columns):
                continue
            if "unimodal_clinical__RSF" not in set(table["model"].astype(str)):
                continue
            rows: list[dict[str, object]] = []
            for _, item in table.iterrows():
                def interval(metric: str) -> tuple[object, object]:
                    low, high = item.get(f"{metric}_lo"), item.get(f"{metric}_hi")
                    return (low, high) if pd.notna(low) and pd.notna(high) else (None, None)
                cindex_lo, cindex_hi = interval("C_index")
                ctd_lo, ctd_hi = interval("Ctd")
                ibs_lo, ibs_hi = interval("IBS_paper")
                inbll_lo, inbll_hi = interval("INBLL_paper")
                values = {
                    "n": item.get("n"), "deaths": item.get("events"),
                    "C_index": item.get("C_index"), "Ctd": item.get("Ctd"),
                    "IBS_paper": item.get("IBS_paper"), "INBLL_paper": item.get("INBLL_paper"),
                    "C_index_lo": cindex_lo, "C_index_hi": cindex_hi,
                    "Ctd_lo": ctd_lo, "Ctd_hi": ctd_hi,
                    "IBS_paper_lo": ibs_lo, "IBS_paper_hi": ibs_hi,
                    "INBLL_paper_lo": inbll_lo, "INBLL_paper_hi": inbll_hi,
                    "reason": item.get("reason"),
                }
                rows.append(row("src/introdl-rsf-gbsa.ipynb", "saved_notebook_output", str(item["model"]), **values))
            return rows
    raise RuntimeError("Could not find the pooled RSF/GBSA table in src/introdl-rsf-gbsa.ipynb")


def main() -> None:
    rows: list[dict[str, object]] = []

    # Saved output in src/introdl-elastic.ipynb.  These rows have 1,000 bootstrap CIs.
    rows.extend([
        row("src/introdl-elastic.ipynb", "saved_notebook_output", "Cox_PH", C_index=.7945, Ctd=.7943,
            IBS_paper=.1430, INBLL_paper=.4367, metric_grid_start_y=0.0, metric_grid_end_y=15.3877,
            C_index_lo=.7719, C_index_hi=.8155, Ctd_lo=.7721, Ctd_hi=.8156,
            IBS_paper_lo=.1308, IBS_paper_hi=.1584, INBLL_paper_lo=.4038, INBLL_paper_hi=.4768),
        row("src/introdl-elastic.ipynb", "saved_notebook_output", "Elastic_Net_Cox", C_index=.8000, Ctd=.7999,
            IBS_paper=.1419, INBLL_paper=.4334, metric_grid_start_y=0.0, metric_grid_end_y=15.3877,
            C_index_lo=.7774, C_index_hi=.8215, Ctd_lo=.7776, Ctd_hi=.8215,
            IBS_paper_lo=.1314, IBS_paper_hi=.1563, INBLL_paper_lo=.4072, INBLL_paper_hi=.4677),
    ])

    # Fusion and DACMVA notebooks currently contain no persisted display output.
    # These are the exact point estimates supplied by the user in this conversation.
    fusion = [
        ("max", .7755, .7758, .1613, .4806, .7516, .7977, .7525, .7981, .1505, .1734, .4559, .5109),
        ("masked_max", .7816, .7818, .1579, .4734, .7568, .8034, .7578, .8038, .1444, .1751, .4395, .5220),
        ("mean", .7767, .7765, .1591, .4786, .7512, .7984, .7515, .7983, .1470, .1743, .4487, .5184),
        ("concat", .7399, .7398, .3325, 1.0265, .7147, .7651, .7147, .7655, .3061, .3667, .9313, 1.1256),
        ("gated", .7860, .7868, .1612, .4848, .7618, .8083, .7625, .8090, .1491, .1768, .4546, .5263),
        ("attention", .7828, .7834, .1577, .4756, .7581, .8039, .7599, .8051, .1453, .1725, .4427, .5234),
    ]
    for values in fusion:
        model, cindex, ctd, ibs, inbll, cilo, cihi, ctdlo, ctdhi, ibslo, ibshi, inblllo, inbllhi = values
        rows.append(row("src/Train_MultiSurv_Fusion_Alternatives.ipynb", "user_supplied_table", model,
                        C_index=cindex, Ctd=ctd, IBS_paper=ibs, INBLL_paper=inbll,
                        metric_grid_start_y=0.0, metric_grid_end_y=15.3877,
                        C_index_lo=cilo, C_index_hi=cihi, Ctd_lo=ctdlo, Ctd_hi=ctdhi,
                        IBS_paper_lo=ibslo, IBS_paper_hi=ibshi, INBLL_paper_lo=inblllo,
                        INBLL_paper_hi=inbllhi))
    rows.extend([
        row("src/Train_DACMVA_CNV_to_mRNA_Survival.ipynb", "user_supplied_table", "MultiSurv_4M_Max_Control",
            C_index=.7466, Ctd=.7477, IBS_paper=.1570, INBLL_paper=.4729,
            metric_grid_start_y=0.0, metric_grid_end_y=15.3877),
        row("src/Train_DACMVA_CNV_to_mRNA_Survival.ipynb", "user_supplied_table", "MultiSurv_4M_Max_plus_DACMVA",
            C_index=.7323, Ctd=.7342, IBS_paper=.1801, INBLL_paper=.5336,
            metric_grid_start_y=0.0, metric_grid_end_y=15.3877),
    ])

    # The saved encoder-ablation output reports held-out metrics averaged over seeds 42,43,44.
    encoder = [
        ("E0_mlp_control", .739313, .742248, .180862, .532056, .006948, .007816, .005148, .013891),
        ("E1_clinical_fttransformer", .772514, .777439, .157717, .477103, .006684, .004924, .005518, .021441),
        ("E2_mrna_pathway_gat", .743889, .744573, .171390, .506912, .010547, .011099, .007813, .021957),
        ("E3_mirna_latent_transformer", .759895, .761156, .159639, .480343, .003285, .003350, .004670, .013752),
        ("E4_cnv_chromosome_transformer", .744574, .747945, .164696, .489000, .004921, .005917, .004512, .016258),
        ("E5_frozen_combination", .792126, .795860, .143612, .438861, .008588, .008737, .004809, .008416),
    ]
    for values in encoder:
        model, cindex, ctd, ibs, inbll, cisd, ctdsd, ibssd, inbllsd = values
        rows.append(row("src/encoder-ablation.ipynb", "saved_notebook_output", model,
                        statistic="mean_over_3_test_seeds", seed="42,43,44", C_index=cindex, Ctd=ctd,
                        IBS_paper=ibs, INBLL_paper=inbll, metric_grid_start_y=0.0, metric_grid_end_y=15.3877,
                        C_index_sd=cisd, Ctd_sd=ctdsd, IBS_paper_sd=ibssd, INBLL_paper_sd=inbllsd))

    rows.extend(rsf_rows())
    result = pd.DataFrame(rows, columns=COLUMNS)
    result["Ctd_sort"] = pd.to_numeric(result["Ctd"], errors="coerce")
    result = result.sort_values(["Ctd_sort", "IBS_paper"], ascending=[False, True], na_position="last").drop(columns="Ctd_sort")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUT, index=False, float_format="%.6f")
    print(f"Wrote {len(result)} pooled result rows to {OUT}")
    print(result[["model", "C_index", "Ctd", "IBS_paper", "INBLL_paper", "source_notebook"]].head(12).to_string(index=False))


if __name__ == "__main__":
    main()
