"""Baselines for the paper's ML section (Model 2 vs simple rules), on the 2020-2024 test storms.

Stage 1 baseline (any damage?): FEMA-style "hit" rule - a pair is predicted damaged if modeled county wind
  >= 17.5 m/s (tropical-storm force). Wind speed is also used as a ranking score for ROC-AUC / PR-AUC.
Stage 2 baseline (share lost, if damaged): one national number - the average share lost among damaged
  training pairs (2000-2019; total loss / total value). Scored on damaged test pairs only.
Baseline EAL: hit rule x one national loss ratio per hit (sum of losses / sum of value over all training hits,
  zero-loss hits included) x 2024 value at risk, for the 46 test storms, / 5 seasons, priced on FEMA's value at
  risk. This is a FEMA-style flat loss ratio built from our data.
Model 2 numbers come from the same code as final_models/model2_fema_like_glm.py.
Out: baseline_stage1.csv, baseline_stage2.csv, baseline_eal.csv (next to this script).
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, average_precision_score, precision_score, recall_score, f1_score, confusion_matrix

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE if (HERE / "model2_fema_like_glm.py").exists() else HERE.parent))
import model2_fema_like_glm as m2

TS_WIND = 17.5
df, cty = m2.load()
df = m2.add_knn(df, {"prop_hur_knn": ("prop_hur", "bldg_value"), "crop_hur_knn": ("crop_hur", "farm_timber_value"),
                     "people_hur_knn": ("people_hur", "population")}, "model2")
train, test = (df.year <= 2019).to_numpy(), (df.year >= 2020).to_numpy()
fema = {"property": cty.fema_hrcn_bldg, "crop": cty.fema_hrcn_ag, "people": cty.fema_hrcn_people}


def stages(df, fit, target, features, exposure="bldg_value", beta=1.0, size_only=None, cap=1.0):
    """The two stages of m2.two_part, returned separately: P(any damage), share lost if damaged."""
    e = df[exposure].to_numpy(float)
    usable = e > 0
    ratio = np.where(usable, df[target].to_numpy(float) / np.where(e > 0, e, 1), 0.0)
    fit = fit & usable
    X = df[features].to_numpy(float)
    mean, sd = X[fit].mean(axis=0), X[fit].std(axis=0)
    X1 = np.column_stack([np.ones(len(X)), (X - mean) / np.where(sd > 0, sd, 1)])
    pen = np.r_[0.0, np.ones(len(features))]
    keep = np.ones(X1.shape[1], bool)
    for f_ in (size_only or []):
        keep[1 + list(features).index(f_)] = False
    bc = np.zeros(X1.shape[1])
    bc[keep] = m2.fit_logistic(X1[fit][:, keep], (ratio[fit] > 0).astype(float), pen[keep])
    pos = fit & (ratio > 0)
    storm = df.storm_id.to_numpy()[pos]
    eb = e[pos] ** beta
    w = eb / pd.Series(eb).groupby(storm).transform("sum").to_numpy()
    bs = m2.fit_gamma(X1[pos], ratio[pos], w, pen)
    p = 1 / (1 + np.exp(-np.clip(X1 @ bc, -30, 30)))
    s = np.minimum(np.exp(np.clip(X1 @ bs, -40, 10)), cap)
    return p, s


def m2_stages(cat, d, fit):
    if cat == "property":
        a = stages(d, fit, "prop_hur_knn", m2.A, **m2.KW); b = stages(d, fit, "prop_hur_knn", m2.B, **m2.KW)
        return (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
    if cat == "crop":
        return stages(d, fit, "crop_hur_knn", m2.CROP, exposure="farm_timber_value", cap=10.0, **m2.KW)
    return stages(d, fit, "people_hur_knn", m2.LAT, exposure="population")


s1, s2, ealr = [], [], []
wind = df.wind_ms.to_numpy(float)
for cat, (fn, expo, label, nested) in m2.SETUP.items():
    mult = m2.VSL_2023 if cat == "people" else 1.0
    e = df[expo].to_numpy(float)
    rec = df[label].to_numpy(float)
    ratio = np.where(e > 0, rec / np.where(e > 0, e, 1), 0.0)
    y = (rec[test] > 0).astype(int)

    # ---------------- stage 1
    p2, sh2 = m2_stages(cat, df, train)
    for name, score, yhat in (("Model 2 stage 1 (logistic, P > 0.5)", p2[test], (p2[test] > 0.5).astype(int)),
                              ("Baseline: wind >= 17.5 m/s", wind[test], (wind[test] >= TS_WIND).astype(int))):
        tn, fp, fn_, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
        s1.append({"category": cat, "model": name, "positives": int(y.sum()), "base rate": y.mean(),
                   "ROC-AUC": roc_auc_score(y, score), "PR-AUC": average_precision_score(y, score),
                   "precision": precision_score(y, yhat, zero_division=0), "recall": recall_score(y, yhat, zero_division=0),
                   "F1": f1_score(y, yhat, zero_division=0), "predicted damaged": int(yhat.sum()), "TP": tp, "FP": fp, "FN": fn_})

    # ---------------- stage 2 (damaged test pairs only)
    dmg_tr = train & (ratio > 0) & (e > 0)
    dmg_te = test & (ratio > 0) & (e > 0)
    const = rec[dmg_tr].sum() / e[dmg_tr].sum()      # national average share lost among damaged training pairs
    actual = ratio[dmg_te]
    for name, pred in (("Model 2 stage 2 (gamma GLM)", sh2[dmg_te]), ("Baseline: national average share lost", np.full(dmg_te.sum(), const))):
        lr = np.log(pred / actual)
        s2.append({"category": cat, "model": name, "damaged test pairs": int(dmg_te.sum()),
                   "baseline share": const if "Baseline" in name else np.nan,
                   "Spearman rank corr": spearmanr(pred, actual).statistic if np.std(pred) > 0 else 0.0,
                   "typical miss (x)": float(np.exp(np.median(np.abs(lr)))),
                   "within 3x (%)": float(np.mean(np.abs(lr) <= np.log(3)) * 100),
                   "pred $ / recorded $": (pred * e[dmg_te]).sum() / (actual * e[dmg_te]).sum()})

    # ---------------- baseline EAL (test storms, 2024 values, / 5, on FEMA value at risk)
    hit_tr = train & (wind >= TS_WIND) & (e > 0)
    hlr = rec[hit_tr].sum() / e[hit_tr].sum()
    e24 = df[m2.EXPO_24[expo]].to_numpy(float)
    d_base = np.where(wind >= TS_WIND, hlr, 0.0) * e24
    base = pd.Series(d_base[test]).groupby(df.fips.to_numpy()[test]).sum() / 5
    base_f = m2.on_fema_value(base, cty, cat) * mult
    # Model 2 test-years EAL (same as extra_metrics.py)
    _, tf = m2.fit_split(df, fn, expo, label + "_knn", nested, train)
    new = df.copy(); new[expo], new["population"] = df[m2.EXPO_24[expo]], df.population_2024
    new["log_pop"] = np.log(np.maximum(new.population, 1))
    sh = m2.predict_on(fn, df, train, new) * e24 * tf[df.tier.to_numpy()]
    m2e = m2.on_fema_value(pd.Series(sh[test]).groupby(df.fips.to_numpy()[test]).sum() / 5, cty, cat) * mult
    rec_t = (pd.Series(rec[test]).groupby(df.fips.to_numpy()[test]).sum() / 5 * mult).reindex(cty.index).fillna(0)
    size = m2.groups(cty)["county size"]
    for grp, ix in [("all", cty.index)] + [(g, cty.index[size == g]) for g in m2.POP_LAB]:
        ealr.append({"category": cat, "group": grp, "loss ratio per hit (baseline)": hlr,
                     "FEMA $M/yr": fema[cat][ix].sum() / 1e6, "recorded 2020-24 $M/yr": rec_t[ix].sum() / 1e6,
                     "baseline EAL $M/yr": base_f[ix].sum() / 1e6, "Model 2 EAL $M/yr": m2e[ix].sum() / 1e6})
    print(cat, "done", flush=True)

pd.set_option("display.width", 260, "display.max_columns", 30)
for name, rows in (("baseline_stage1", s1), ("baseline_stage2", s2), ("baseline_eal", ealr)):
    t = pd.DataFrame(rows)
    t.round(5).to_csv(HERE / f"{name}.csv", index=False)
    print(t.round(3).to_string(index=False))
