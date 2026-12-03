"""Round 10: trial-and-error tuning of ML models on the standalone dataset (2026-11-25).

    python3 sandbox/round10.py screen [sec]    # every config on fold repeat 0 (cached) -> results/round10_screen.csv
    python3 sandbox/round10.py confirm [sec]   # best per family on repeats 1-2, + storm bootstrap -> results/round10_final.csv
    python3 sandbox/round10.py chart           # results/round10_summary.png

Data: data/hurricane_model_dataset.csv (make_dataset.py): the 2,560 counties within 500 km of a 2000-2024 storm
(all affected counties included), 97,179 storm x county pairs. Same stratified storm folds (fold_all_r0-r2).
Trained on KNN-filled property labels, scored on RECORDED property damage of held-out storms.

Honest-tuning rule: configs are SCREENED on repeat 0 only (D2, all pairs). The best config of each family is then
re-run on repeats 1 and 2 (new fold assignments of the same storms) and reported on all 3 repeats with a storm
bootstrap, paired against Y4 (round 8 best) and K12 (current). Screening and confirming reuse the same storms, so
gains of the size of the noise should be treated as ties.

Families
  B   baselines: K12, Y4
  L   LightGBM, one Tweedie model on loss ratio (+ total recalibration): power x leaves x min rows x inputs
  X   XGBoost, one Tweedie model on loss ratio (+ recal): power x depth x min child weight
  H   hybrid (Y4 shape): tuned XGBoost chance x gamma GLM size, averaged with the wind/surge/rain GLMs
  S   all-tree two-part: tuned XGBoost chance x LightGBM gamma size (with / without the wind/surge/rain average)
  E   ensembles: equal averages of screened winners (no refit)
"""
import itertools
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from lib import TIERS, capped, fit_logistic, two_part
from round8 import LAT, RAW, RICH, DIRECTION, by_type, design, lat_member, recalibrate, size_glm, storm_weights
from round9 import make_c, metrics

HERE = Path(__file__).resolve().parent
OUT = HERE / "data" / "round10"
SEED, N_BOOT = 42, int(os.environ.get("N_BOOT", 1000))
TARGET = "prop_usd_imp"


def load_dataset():
    return pd.read_csv(HERE / "data" / "hurricane_model_dataset.csv", dtype={"fips": str})


def ratio(df):
    return df[TARGET].to_numpy(float) / df.bldg_value.to_numpy(float)


# ---------------------------------------------------------------- model pieces
def xgb_chance(df, fit, depth=3, n=300, mcw=10, lr=0.05, feats=RICH):
    import xgboost as xgb
    m = xgb.XGBClassifier(n_estimators=n, max_depth=depth, learning_rate=lr, subsample=0.8, colsample_bytree=0.8,
                          min_child_weight=mcw, n_jobs=2, random_state=SEED, eval_metric="logloss")
    X = df[feats].to_numpy(float)
    m.fit(X[fit], (df[TARGET].to_numpy()[fit] > 0).astype(int))
    return m.predict_proba(X)[:, 1]


def lgb_size(df, fit, leaves=7, min_rows=50, feats=LAT):
    """LightGBM gamma regression on the loss ratio of damaged rows, storms weighted equally."""
    import lightgbm as lgb
    y = ratio(df); pos = fit & (y > 0)
    w = storm_weights(df, pos)
    m = lgb.LGBMRegressor(objective="gamma", learning_rate=0.05, n_estimators=300, num_leaves=leaves,
                          min_child_samples=min_rows, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                          random_state=SEED, verbose=-1, n_jobs=2, monotone_constraints=[DIRECTION.get(c, 0) for c in feats])
    m.fit(df.loc[pos, feats], y[pos], sample_weight=w / w.mean())
    return m.predict(df[feats])


def k12(df, fit):
    return np.minimum((lat_member(df, fit) + by_type(df, fit)) / 2, 1.0)


def hybrid(depth=3, n=300, mcw=10, lr=0.05, feats=RICH):
    def f(df, fit):
        a = np.minimum(xgb_chance(df, fit, depth, n, mcw, lr, feats) * size_glm(df, fit), 1.0)
        return np.minimum((a + by_type(df, fit)) / 2, 1.0)
    return f


def tree_two_part(leaves=7, min_rows=50, avg=True, depth=3, mcw=10):
    def f(df, fit):
        a = np.minimum(xgb_chance(df, fit, depth, 300, mcw) * lgb_size(df, fit, leaves, min_rows), 1.0)
        return np.minimum((a + by_type(df, fit)) / 2, 1.0) if avg else a
    return f


def lgb_tweedie(power=1.5, leaves=7, min_rows=50, feats=RAW):
    import lightgbm as lgb

    def f(df, fit):
        w = storm_weights(df, fit)
        m = lgb.LGBMRegressor(objective="tweedie", tweedie_variance_power=power, learning_rate=0.05, n_estimators=300,
                              num_leaves=leaves, min_child_samples=min_rows, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.8, reg_lambda=1.0, random_state=SEED, verbose=-1, n_jobs=2,
                              monotone_constraints=[DIRECTION.get(c, 0) for c in feats])
        m.fit(df.loc[fit, feats], ratio(df)[fit], sample_weight=w / w.mean())
        return np.minimum(recalibrate(df, fit, m.predict(df[feats]), TARGET), 1.0)
    return f


def xgb_tweedie(power=1.5, depth=3, mcw=10, feats=RICH):
    import xgboost as xgb

    def f(df, fit):
        w = storm_weights(df, fit)
        m = xgb.XGBRegressor(objective="reg:tweedie", tweedie_variance_power=power, n_estimators=300, max_depth=depth,
                             learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, min_child_weight=mcw, n_jobs=2,
                             random_state=SEED)
        X = df[feats].to_numpy(float)
        m.fit(X[fit], ratio(df)[fit], sample_weight=w / w.mean())
        return np.minimum(recalibrate(df, fit, m.predict(X), TARGET), 1.0)
    return f


CONFIGS = {"B|K12 (current)": k12, "B|Y4 (round 8 best)": hybrid()}
for p, lv, mr, fs in itertools.product([1.2, 1.35, 1.5], [7, 15, 31], [100, 400], ["raw", "rich"]):
    CONFIGS[f"L|LightGBM Tweedie p={p} leaves={lv} min_rows={mr} inputs={fs}"] = lgb_tweedie(p, lv, mr, RAW if fs == "raw" else RICH)
for p, dp, mc in itertools.product([1.3, 1.5], [3, 5], [10, 50, 1, 0.1, 0.01]):   # small mcw: loss-ratio hessians are tiny
    CONFIGS[f"X|XGBoost Tweedie p={p} depth={dp} mcw={mc}"] = xgb_tweedie(p, dp, mc)
for dp, n, mc in itertools.product([2, 3, 4, 6], [200, 500], [10, 50]):
    CONFIGS[f"H|Hybrid: XGBoost depth={dp} trees={n} mcw={mc}"] = hybrid(dp, n, mc)
for lv, mr, avg in itertools.product([7, 15], [30, 100], [True, False]):
    CONFIGS[f"S|Tree two-part: LightGBM size leaves={lv} min_rows={mr}{' + by-type avg' if avg else ''}"] = tree_two_part(lv, mr, avg)


def slug(name):
    return "c" + str(abs(hash(name)) % 10**10) if False else name.split("|")[0] + "_" + "".join(ch for ch in name.split("|")[1] if ch.isalnum())[:60]


def fit_repeat(df, name, fn, r):
    f = OUT / f"{slug(name)}_r{r}.npy"
    if f.exists():
        return np.load(f)
    e, fold, pred = df.bldg_value.to_numpy(float), df[f"fold_all_r{r}"].to_numpy(), np.zeros(len(df))
    for k in range(5):
        held, fit = fold == k, fold != k
        pred[held] = (fn(df, fit) * e)[held]
    np.save(f, pred)
    return pred


def score_point(C, sets, pred):
    out = {}
    for s, m in sets.items():
        pt = metrics(C[s], pred[m], np.ones(C[s]["ns"]))
        out.update({f"{k}_{s}": v for k, v in pt.items()})
    return out


def run_screen(budget):
    df = load_dataset()
    OUT.mkdir(parents=True, exist_ok=True)
    sets = {"all": np.ones(len(df), bool), "range": (df.min_dist_km <= 300).to_numpy()}
    C = {s: make_c(df, m) for s, m in sets.items()}
    t0, rows, preds = time.time(), [], {}
    for name, fn in CONFIGS.items():
        if not (OUT / f"{slug(name)}_r0.npy").exists() and time.time() - t0 > budget:
            print(f"time budget used; run again (next: {name})"); return
        t = time.time()
        preds[name] = fit_repeat(df, name, fn, 0)
        if time.time() - t > 0.5:
            print(f"  {name}: {time.time() - t:.0f}s", flush=True)
    # ensembles of the screened winners (no refit)
    base = pd.DataFrame([{"family": n.split("|")[0], "config": n.split("|")[1], **score_point(C, sets, p)} for n, p in preds.items()])
    win = {fam: g.sort_values("d2_all", ascending=False).iloc[0].config for fam, g in base[base.family != "B"].groupby("family")}
    get = lambda fam: preds[f"{fam}|{win[fam]}"]
    ens = {"E|Average: best L + best H": (get("L") + get("H")) / 2,
           "E|Average: best L + best X + best H": (get("L") + get("X") + get("H")) / 3,
           "E|Average: best H + best S": (get("H") + get("S")) / 2,
           "E|Average: best L + best X + best H + best S": (get("L") + get("X") + get("H") + get("S")) / 4,
           "E|Average: K12 + best L": (preds["B|K12 (current)"] + get("L")) / 2}
    for n, p in ens.items():
        preds[n] = p
    out = pd.DataFrame([{"family": n.split("|")[0], "config": n.split("|")[1], **score_point(C, sets, p)} for n, p in preds.items()])
    out = out.sort_values(["family", "d2_all"], ascending=[True, False])
    out.round(4).to_csv(HERE / "results" / "round10_screen.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 70)
    cols = ["config", "d2_all", "d2_range", "mae_eal_all", "gini_all", "pr_auc_all", "bias_all", "bias_ts_all", "bias_c12_all", "bias_c3_all"]
    for fam, g in out.groupby("family", sort=False):
        print(f"\n== {fam} ({len(g)} configs) =="); print(g[cols].head(5).round(3).to_string(index=False))


def run_confirm(budget):
    df = load_dataset()
    sc = pd.read_csv(HERE / "results" / "round10_screen.csv")
    pick = ["B|K12 (current)", "B|Y4 (round 8 best)"]
    for fam in ["L", "X", "H", "S"]:
        pick.append(f"{fam}|{sc[sc.family == fam].iloc[0].config}")
    best_e = sc[sc.family == "E"].iloc[0].config
    t0 = time.time()
    preds = {}
    for name in pick:
        reps = []
        for r in range(3):
            if not (OUT / f"{slug(name)}_r{r}.npy").exists() and time.time() - t0 > budget:
                print(f"time budget used; run again (next: {name} r{r})"); return
            reps.append(fit_repeat(df, name, CONFIGS[name], r))
            print(f"  {name} r{r}", flush=True)
        preds[name] = np.mean(reps, axis=0)
    parts = [p.strip() for p in best_e.replace("Average:", "").split("+")]
    keymap = {"K12": "B|K12 (current)", "best L": pick[2], "best X": pick[3], "best H": pick[4], "best S": pick[5]}
    preds[f"E|{best_e}"] = np.mean([preds[keymap[p]] for p in parts], axis=0)

    sets = {"all": np.ones(len(df), bool), "range": (df.min_dist_km <= 300).to_numpy()}
    C = {s: make_c(df, m) for s, m in sets.items()}
    rng = np.random.default_rng(SEED)
    draws = {s: [np.bincount(rng.integers(0, c["ns"], c["ns"]), minlength=c["ns"]).astype(float) for _ in range(N_BOOT)] for s, c in C.items()}
    boot = {}
    for n, p in preds.items():
        for s, m in sets.items():
            f = OUT / f"boot_{slug(n)}_{s}_{N_BOOT}.csv"
            if f.exists():
                boot[(n, s)] = pd.read_csv(f); continue
            if time.time() - t0 > budget:
                print(f"time budget used; run again (bootstrap next: {n} {s})"); return
            boot[(n, s)] = pd.DataFrame([metrics(C[s], p[m], w) for w in draws[s]]); boot[(n, s)].to_csv(f, index=False)
    better = {"d2": 1, "mae_eal": -1, "gini": 1, "pr_auc": 1}
    rows = []
    for n, p in preds.items():
        for s, m in sets.items():
            pt = metrics(C[s], p[m], np.ones(C[s]["ns"]))
            row = {"family": n.split("|")[0], "model": n.split("|")[1], "scored_on": s, **pt}
            for ref in ["B|Y4 (round 8 best)", "B|K12 (current)"]:
                tag = "Y4" if "Y4" in ref else "K12"
                for k in better:
                    d = boot[(n, s)][k] - boot[(ref, s)][k]; lo, hi = d.quantile(.025), d.quantile(.975)
                    row[f"{k}_vs_{tag}"] = ("better" if np.sign(d.median()) == better[k] else "worse") if (lo > 0 or hi < 0) else "tie"
                    row[f"{k}_vs_{tag}_95ci"] = f"{lo:+.3f} to {hi:+.3f}"
            for k in better:
                row[f"{k}_95ci"] = f"{boot[(n, s)][k].quantile(.025):.3f} to {boot[(n, s)][k].quantile(.975):.3f}"
            rows.append(row)
    out = pd.DataFrame(rows)
    out.round(4).to_csv(HERE / "results" / "round10_final.csv", index=False)
    pd.set_option("display.width", 260); pd.set_option("display.max_colwidth", 62)
    show = ["model", "scored_on", "d2", "mae_eal", "gini", "pr_auc", "bias", "bias_ts", "bias_c12", "bias_c3"] + [f"{k}_vs_Y4" for k in better]
    print(out[show].round(3).to_string(index=False))


if __name__ == "__main__":
    budget = float(sys.argv[2]) if len(sys.argv) > 2 else 1e9
    if sys.argv[1] == "screen":
        run_screen(budget)
    elif sys.argv[1] == "confirm":
        run_confirm(budget)


def run_chart():
    """results/round10_summary.png: each confirmed model's D2, MAE county EAL and PR-AUC with 95% storm-bootstrap intervals."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fin = pd.read_csv(HERE / "results" / "round10_final.csv")
    fin = fin[fin.scored_on == "all"].reset_index(drop=True)
    names = [f"{r.family}|{r.model}" for r in fin.itertuples()]
    short = {"B": "", "L": "", "X": "", "H": "Hybrid tuned: ", "S": "Tree two-part: ", "E": "Ensemble: "}
    labels = [short[n.split("|")[0]] + n.split("|")[1].replace("Tree two-part: ", "").replace("Hybrid: ", "") for n in names]
    fig, axes = plt.subplots(1, 3, figsize=(15, 0.45 * len(names) + 1.8), sharey=True)
    for ax, (k, lab) in zip(axes, [("d2", "Tweedie D² (higher better)"), ("mae_eal", "MAE county EAL, \\$M/yr (lower better)"),
                                   ("pr_auc", "PR-AUC, any damage (higher better)")]):
        for i, n in enumerate(names):
            b = pd.read_csv(OUT / f"boot_{slug(n)}_all_{N_BOOT}.csv")[k]
            lo, hi = b.quantile([.025, .975]); pt = fin.loc[i, k]
            col = "#2a6fdb" if n.startswith("E|") else ("#555555" if n.startswith("B|") else "#999999")
            ax.plot([lo, hi], [i, i], color=col, lw=2); ax.plot(pt, i, "o", color=col, ms=5)
            ax.text(pt, i - 0.25, f" {pt:.3f}" if k != "mae_eal" else f" {pt:.2f}", fontsize=7, color="#333333", ha="center")
        ref = fin.loc[names.index("B|Y4 (round 8 best)"), k]
        ax.axvline(ref, color="black", lw=0.8, ls="--"); ax.set_title(lab, fontsize=9); ax.tick_params(labelsize=8)
    axes[0].set_yticks(range(len(names))); axes[0].set_yticklabels(labels, fontsize=8); axes[0].invert_yaxis()
    fig.suptitle("Round 10: best tuned model of each family, all 194 storms held out (3 x 5-fold); dashed line = Y4", fontsize=11)
    fig.tight_layout(); fig.savefig(HERE / "results" / "round10_summary.png", dpi=150)


if __name__ == "__main__" and sys.argv[1] == "chart":
    run_chart()
