"""Extra results for the paper, written to final_models/extra/ (original outputs untouched).
Run from the project folder: python3 final_models/extra/extra_metrics.py  (needs numpy, pandas, scipy, scikit-learn)

1. Test-years EAL: Model 2 (fit on 2000-2019) applied to the 2020-2024 test storms on 2024 values, / 5 seasons,
   priced on FEMA's value at risk; compared with FEMA and with recorded 2020-2024 damage.
2. Classification metrics for the "any damage" step on test pairs: ROC-AUC, PR-AUC, precision, recall, F1,
   confusion matrix, for Model 2 (stage-1 probability) and Model 1 (county history rate).
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, precision_score, recall_score, f1_score, confusion_matrix

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))   # final_models/
import model2_fema_like_glm as m2

df, cty = m2.load()
df = m2.add_knn(df, {"prop_hur_knn": ("prop_hur", "bldg_value"), "crop_hur_knn": ("crop_hur", "farm_timber_value"),
                     "people_hur_knn": ("people_hur", "population")}, "model2")
train, test = (df.year <= 2019).to_numpy(), (df.year >= 2020).to_numpy()
fema = {"property": cty.fema_hrcn_bldg, "crop": cty.fema_hrcn_ag, "people": cty.fema_hrcn_people}


def chance(df, fit, target, features, exposure="bldg_value", beta=1.0, size_only=None, rows=None, cap=1.0):
    """Stage 1 of m2.two_part only: P(any damage), same fitting code."""
    e = df[exposure].to_numpy(float)
    usable = e > 0 if rows is None else (e > 0) & rows
    ratio = np.where(usable, df[target].to_numpy(float) / np.where(e > 0, e, 1), 0.0)
    fit = fit & usable
    X = df[features].to_numpy(float)
    mean, sd = X[fit].mean(axis=0), X[fit].std(axis=0)
    X1 = np.column_stack([np.ones(len(X)), (X - mean) / np.where(sd > 0, sd, 1)])
    pen = np.r_[0.0, np.ones(len(features))]
    keep = np.ones(X1.shape[1], bool)
    for f_ in (size_only or []):
        keep[1 + list(features).index(f_)] = False
    b = np.zeros(X1.shape[1])
    b[keep] = m2.fit_logistic(X1[fit][:, keep], (ratio[fit] > 0).astype(float), pen[keep])
    return np.where(usable, 1 / (1 + np.exp(-np.clip(X1 @ b, -30, 30))), 0.0)


CH = {"property": lambda d, f: (chance(d, f, "prop_hur_knn", m2.A, **m2.KW) + chance(d, f, "prop_hur_knn", m2.B, **m2.KW)) / 2,
      "crop": lambda d, f: chance(d, f, "crop_hur_knn", m2.CROP, exposure="farm_timber_value", **m2.KW),
      "people": lambda d, f: chance(d, f, "people_hur_knn", m2.LAT, exposure="population")}
M1LAB = {"property": ("prop_hur", "bldg_value"), "crop": ("crop_hur", "farm_timber_value"), "people": ("people_hur", "population")}

eal_rows, cls_rows = [], []
for cat, (fn, expo, label, nested) in m2.SETUP.items():
    mult = m2.VSL_2023 if cat == "people" else 1.0
    pred, tf = m2.fit_split(df, fn, expo, label + "_knn", nested, train)

    # ---- 1. test-years EAL (2020-2024 storms, 2024 values, / 5), on FEMA value at risk
    new = df.copy()
    new[expo], new["population"] = df[m2.EXPO_24[expo]], df.population_2024
    new["log_pop"] = np.log(np.maximum(new.population, 1))
    share = m2.predict_on(fn, df, train, new)
    d = share * df[m2.EXPO_24[expo]].to_numpy(float) * tf[df.tier.to_numpy()]
    all_eal = pd.Series(d).groupby(df.fips.to_numpy()).sum() / 25
    tst_eal = pd.Series(d[test]).groupby(df.fips.to_numpy()[test]).sum() / 5
    all_f = m2.on_fema_value(all_eal, cty, cat) * mult
    tst_f = m2.on_fema_value(tst_eal, cty, cat) * mult
    rec_t = (pd.Series(df[label].to_numpy(float)[test]).groupby(df.fips.to_numpy()[test]).sum() / 5 * mult).reindex(cty.index).fillna(0)
    for dim, g_ in m2.groups(cty).items():
        for g, ix in pd.Series(cty.index, index=cty.index).groupby(g_.to_numpy()):
            i = ix.index
            eal_rows.append({"category": cat, "by": dim, "group": g, "FEMA $M/yr": fema[cat][i].sum() / 1e6,
                             "ours test-years $M/yr": tst_f[i].sum() / 1e6, "ours all-years $M/yr": all_f[i].sum() / 1e6,
                             "recorded 2020-24 $M/yr": rec_t[i].sum() / 1e6})

    # ---- 2. classification on test pairs (positive = any recorded damage)
    y = (df[label].to_numpy(float)[test] > 0).astype(int)
    p2 = CH[cat](df, train)[test]
    lab1, ex1 = M1LAB[cat]
    tr = df[train]
    rate = tr.assign(r=tr[lab1] / tr[ex1].replace(0, np.nan)).groupby("fips").r.sum() / 20
    p1 = df.fips[test].map(rate).fillna(0).to_numpy()
    for name, score, thr in (("Model 2 (stage-1 probability)", p2, 0.5), ("Model 1 (county history rate)", p1, 0.0)):
        yhat = (score > thr).astype(int)
        tn, fp, fn_, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
        cls_rows.append({"category": cat, "model": name, "test pairs": len(y), "positives": int(y.sum()),
                         "base rate": y.mean(), "ROC-AUC": roc_auc_score(y, score), "PR-AUC": average_precision_score(y, score),
                         "threshold": thr, "precision": precision_score(y, yhat, zero_division=0),
                         "recall": recall_score(y, yhat, zero_division=0), "F1": f1_score(y, yhat, zero_division=0),
                         "accuracy": (tp + tn) / len(y), "TP": tp, "FP": fp, "FN": fn_, "TN": tn})
    # combined Model 2 prediction as score, to check against the saved AUC
    cls_rows.append({"category": cat, "model": "Model 2 (expected loss as score)", "test pairs": len(y), "positives": int(y.sum()),
                     "base rate": y.mean(), "ROC-AUC": roc_auc_score(y, pred[test]), "PR-AUC": average_precision_score(y, pred[test])})
    print(cat, "done", flush=True)

pd.set_option("display.width", 250, "display.max_columns", 30)
e = pd.DataFrame(eal_rows); c = pd.DataFrame(cls_rows)
e.round(2).to_csv(HERE / "model2_test_years_eal_vs_fema.csv", index=False)
c.round(4).to_csv(HERE / "classification_metrics_test_2020_2024.csv", index=False)
print(e[e.by == "all"].round(1).to_string(index=False))
print(e[e.by != "all"].round(1).to_string(index=False))
print(c.round(3).to_string(index=False))
