# Run this after V3 training in the SAME kernel.
# Requires: baseline, finetuned, scratch (optional), idx, labels, tensor_batch, mmask,
# MODALITIES, OUT_V3, and the Inter-Fusion Model class to already exist.
import subprocess, sys
for _pkg in ("pycox", "lifelines"):
    try:
        __import__(_pkg)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "-q", "install", _pkg])

import scipy.integrate
if not hasattr(scipy.integrate, "simps"):
    scipy.integrate.simps = lambda y, x=None, dx=1., axis=-1, even=None: scipy.integrate.simpson(y, x=x, dx=dx, axis=axis)

from pycox.evaluation import EvalSurv
from lifelines.utils import concordance_index
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
import matplotlib.pyplot as plt

TEST_IDS=np.asarray(idx["test"])
TEST=labels.iloc[TEST_IDS].copy()

def predict_survival(net, inter=False):
    net.eval(); pieces=[]
    with torch.no_grad():
        for start in range(0, len(TEST_IDS), 512):
            take=TEST_IDS[start:start+512]
            q=net(tensor_batch(take), mmask(take)) if inter else net(tensor_batch(take))
            pieces.append(q.cpu())
    return torch.cumprod(torch.cat(pieces), 1).numpy()

def paper_grid(d):
    lo, hi=float(d.time.min()), float(d.time.max())
    if hi <= lo or hi > 30: raise ValueError("Invalid test-time range for the 30-year model.")
    return np.linspace(lo, hi, 100)[:-25]

def score(d):
    surv=d[[f"S_{j}y" for j in range(1,31)]].to_numpy().T
    ev=EvalSurv(pd.DataFrame(surv,index=np.arange(1.,31.)), d.time.to_numpy(), d.event.to_numpy(), censor_surv="km")
    grid=paper_grid(d)
    return {
        "n":len(d), "deaths":int(d.event.sum()),
        "C_index":concordance_index(d.time.to_numpy(), d["S_1y"].to_numpy(), d.event.to_numpy()),
        "Ctd":ev.concordance_td("adj_antolini"),
        "IBS_paper":ev.integrated_brier_score(grid),
        "INBLL_paper":ev.integrated_nbll(grid),
        "metric_grid_start_y":grid[0], "metric_grid_end_y":grid[-1],
    }

def bootstrap(d, n=1000, seed=42):
    if len(d)<20 or d.event.sum()<2:
        return {f"{k}_{q}":np.nan for k in ("C_index","Ctd","IBS_paper","INBLL_paper") for q in ("lo","hi")}
    rng=np.random.default_rng(seed); values=[]
    for _ in range(n):
        sample=d.iloc[rng.integers(0,len(d),len(d))]
        try: values.append(score(sample))
        except (ValueError, ZeroDivisionError, AssertionError): pass
    if len(values)<100: return {}
    return {f"{k}_{q}":np.quantile([v[k] for v in values],[.025,.975])[j]
            for k in ("C_index","Ctd","IBS_paper","INBLL_paper") for j,q in enumerate(("lo","hi"))}

MODELS=[("baseline", baseline, False), ("interfusion_finetuned", finetuned, True)]
if globals().get("scratch") is not None: MODELS.append(("interfusion_from_scratch", scratch, True))
all_rows=[]

for name, model_, inter in MODELS:
    d=TEST.copy(); surv=predict_survival(model_,inter)
    for j in range(30): d[f"S_{j+1}y"]=surv[:,j]
    d.reset_index().to_csv(OUT_V3/f"{name}_test_predictions_all_patients.csv",index=False)
    for cancer, subset in [("Pooled",d)]+list(d.groupby("project_id")):
        if len(subset)>=20 and subset.event.sum()>=2:
            row={"model":name,"cancer_type":cancer,**score(subset),**bootstrap(subset,seed=42)}
        else:
            row={"model":name,"cancer_type":cancer,"n":len(subset),"deaths":int(subset.event.sum()),
                 "reason":"<20 test patients or <2 deaths (metric undefined/unstable)"}
        all_rows.append(row)

results=pd.DataFrame(all_rows)
results.to_csv(OUT_V3/"full_test_metrics_by_model_and_cancer_95CI.csv",index=False)
display(results.loc[results.cancer_type.eq("Pooled")].round(4))
display(results.round(3))

# Test-only paper-style pooled KM and risk stratification plots.
fig,axes=plt.subplots(1,len(MODELS),figsize=(6*len(MODELS),4),squeeze=False)
for ax,(name,model_,inter) in zip(axes.ravel(),MODELS):
    surv=predict_survival(model_,inter); risk=1-surv[:,0]; high=risk>np.median(risk)
    for label,mask,color in [("Low risk",~high,"#0072B2"),("High risk",high,"#D55E00")]:
        km=KaplanMeierFitter(); km.fit(TEST.time.to_numpy()[mask],TEST.event.to_numpy()[mask],label=label)
        km.plot_survival_function(ax=ax,color=color,ci_show=False)
    p=logrank_test(TEST.time.to_numpy()[high],TEST.time.to_numpy()[~high],TEST.event.to_numpy()[high],TEST.event.to_numpy()[~high]).p_value
    ax.set(title=f"{name}\nlog-rank p={p:.2e}",xlabel="Years after diagnosis",ylabel="Kaplan–Meier survival",xlim=(0,20),ylim=(0,1.03))
fig.tight_layout(); fig.savefig(OUT_V3/"test_risk_stratification_all_models.png",dpi=180,bbox_inches="tight"); plt.show()
print("Saved complete evaluation to",OUT_V3)

