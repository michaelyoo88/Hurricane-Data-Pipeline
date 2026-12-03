"""Round 9: train only on relevant counties / storm-county pairs (2026-11-25).

    python3 sandbox/round9.py fit            # held-out predictions -> data/round9/*.npz
    python3 sandbox/round9.py score [sec]    # bootstrap in chunks (cached); rerun until the table prints

Question (team suggestion, 2026-11-18): counties far from hurricanes are easy $0s that may skew training and
inflate scores. Does training only on relevant rows, and predicting $0 for the rest, help?

Training filters (applied to the TRAINING storms of each fold only; nothing from a held-out storm is used):
  F0  all storm x county pairs within 500 km (current)
  F1  within 300 km of the storm center
  F2  within 200 km
  F3  tropical-storm wind or more at the county (17.5+ m/s)
  F4  counties with recorded or KNN-imputed property damage in the training storms (all their pairs)
  F5  F4 OR within 300 km
  F6  F4 AND within 300 km
Two prediction rules for the excluded pairs: "model" = the trained model still predicts them;
"zero" = they get $0 (the drop rule). For F4-F6 a held-out county counts as damaged only from training storms.
Models: K12 (current) and Y4 (best, round 8). Trained on KNN-filled labels, scored on RECORDED damage,
3 x 5-fold over all 194 storms (fold_all_r*), predictions averaged over repeats.

Scored on two sets, each with its own null (one loss ratio from the training rows of that set):
  all      every pair within 500 km (97,179); county EAL over 2,560 counties
  range    pairs within 300 km (51,804; 97% of damaged pairs, 100% of recorded $)
D2 is reported only for the "model" rule: Tweedie deviance is infinite for a pair that recorded damage but gets
exactly $0, so the "zero" rule's D2 is meaningless (shown hugely negative in the CSV). Use MAE / Gini / bias there.
Metrics as round 8 (D2, MAE county EAL, Gini, PR-AUC, bias by tier), plus a county confusion matrix for the
in-range counties at cutoff 0.5 (county chance = 1 - prod(1 - chance per storm)).
Out: results/round9_metrics.csv, round9_county_confusion.csv, round9_summary.png
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from lib import TIERS, fit_logistic
from round8 import LAT, RICH, by_type, chance_tree, design, gini, lat_member, pr_auc, prep, row_dev, size_glm

HERE = Path(__file__).resolve().parent
OUT = HERE / "data" / "round9"
SEED, YEARS = 42, 25
N_BOOT = int(os.environ.get("N_BOOT", 1000))
FILTERS = ["F0", "F1", "F2", "F3", "F4", "F5", "F6"]
FNAME = {"F0": "all within 500 km (current)", "F1": "within 300 km", "F2": "within 200 km", "F3": "17.5+ m/s wind",
         "F4": "damaged counties (recorded or KNN)", "F5": "damaged counties OR within 300 km",
         "F6": "damaged counties AND within 300 km"}


def keep_mask(df, flt, fit):
    d, w = df.min_dist_km.to_numpy(), df.wind_ms.to_numpy()
    damaged = df.fips.isin(df.fips[fit & (df.prop_usd_imp > 0).to_numpy()].unique()).to_numpy()
    return {"F0": np.ones(len(df), bool), "F1": d <= 300, "F2": d <= 200, "F3": w >= 17.5, "F4": damaged,
            "F5": damaged | (d <= 300), "F6": damaged & (d <= 300)}[flt]


def chance_logit(df, fit):
    X1 = design(df, fit, LAT)
    b = fit_logistic(X1[fit], (df.prop_usd_imp.to_numpy()[fit] > 0).astype(float), np.r_[0.0, np.ones(len(LAT))])
    return 1 / (1 + np.exp(-np.clip(X1 @ b, -30, 30)))


def k12(df, fit):
    return np.minimum((lat_member(df, fit) + by_type(df, fit)) / 2, 1.0), chance_logit(df, fit)


def y4(df, fit):
    p = chance_tree(df, fit, "xgb", RICH)
    hyb = np.minimum(p * size_glm(df, fit), 1.0)
    return np.minimum((hyb + by_type(df, fit)) / 2, 1.0), p


MODELS = {"K12": k12, "Y4": y4}


def run_fit(only=None):
    df = prep()
    OUT.mkdir(parents=True, exist_ok=True)
    e = df.bldg_value.to_numpy(float)
    for mname, fn in MODELS.items():
        for flt in FILTERS:
            tag = f"{mname}_{flt}"
            if (only and tag not in only) or (OUT / f"{tag}.npz").exists():
                continue
            t = time.time()
            pm, pz, ch, chz = (np.zeros((3, len(df))) for _ in range(4))
            for r in range(3):
                fold = df[f"fold_all_r{r}"].to_numpy()
                for k in range(5):
                    held, fit = fold == k, fold != k
                    keep = keep_mask(df, flt, fit)
                    ratio, chance = fn(df, fit & keep)
                    pm[r, held], ch[r, held] = (ratio * e)[held], chance[held]
                    pz[r, held], chz[r, held] = np.where(keep, ratio * e, 0)[held], np.where(keep, chance, 0)[held]
            np.savez_compressed(OUT / f"{tag}.npz", model=pm.mean(0), zero=pz.mean(0), chance=ch.mean(0), chance_zero=chz.mean(0))
            print(f"{tag}: {time.time() - t:.0f}s", flush=True)


def make_c(df, rows):
    """Arrays the metric function needs, for a subset of rows, with that subset's own null model."""
    sub = df[rows]
    rec, e = sub.prop_usd.to_numpy(float), sub.bldg_value.to_numpy(float)
    null = np.zeros(len(sub))
    for r in range(3):
        fold = sub[f"fold_all_r{r}"].to_numpy()
        for k in range(5):
            held, fit = fold == k, fold != k
            null[held] += rec[fit].sum() / e[fit].sum() * e[held] / 3
    s_codes, storms = pd.factorize(sub.storm_id)
    c_codes, counties = pd.factorize(sub.fips)
    rec_eal = np.bincount(c_codes, weights=rec, minlength=len(counties)) / YEARS
    return {"s": s_codes, "ns": len(storms), "c": c_codes, "nc": len(counties), "rec": rec, "y": rec / 1e6, "e": e,
            "any": (rec > 0).astype(float), "dev_null": row_dev(rec / 1e6, null / 1e6), "big": rec_eal >= 1e6,
            "tier": sub.storm_strength.map({t: i for i, t in enumerate(TIERS)}).to_numpy(), "storms": storms}


def metrics(c, pred, ws):
    w = ws[c["s"]]
    out = {"d2": 1 - np.sum(w * row_dev(c["y"], pred / 1e6)) / np.sum(w * c["dev_null"]),
           "bias": np.sum(w * pred) / np.sum(w * c["rec"])}
    for t, nm in enumerate(("bias_ts", "bias_c12", "bias_c3")):
        m = c["tier"] == t
        out[nm] = np.sum((w * pred)[m]) / np.sum((w * c["rec"])[m])
    pe = np.bincount(c["c"], weights=w * pred, minlength=c["nc"]) / YEARS
    re = np.bincount(c["c"], weights=w * c["rec"], minlength=c["nc"]) / YEARS
    out["mae_eal"] = np.mean(np.abs(pe - re)) / 1e6
    out["gini"] = gini(re, pe)
    out["pr_auc"] = pr_auc(c["any"], pred / c["e"], w)
    return out


def county_confusion(df, rows, chance):
    """County level, in-range counties: any recorded damage 2000-2024 vs county chance >= 0.5."""
    sub = df[rows].assign(ch=np.minimum(chance[rows], 1 - 1e-12), dmg=(df.prop_usd[rows] > 0))
    g = sub.groupby("fips").agg(dmg=("dmg", "any"), log_no=("ch", lambda p: np.log1p(-p).sum()))
    f, y = (1 - np.exp(g.log_no)) >= 0.5, g.dmg
    tp, fn, fp, tn = int((f & y).sum()), int((~f & y).sum()), int((f & ~y).sum()), int((~f & ~y).sum())
    return {"counties": len(g), "damage_rate": y.mean(), "true_pos": tp, "false_neg": fn, "false_pos": fp, "true_neg": tn,
            "accuracy": (tp + tn) / len(g), "naive_accuracy": max(y.mean(), 1 - y.mean()),
            "recall": tp / (tp + fn), "precision": tp / max(tp + fp, 1)}


def run_score(budget=1e9):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = prep()
    sets = {"all": np.ones(len(df), bool), "range": (df.min_dist_km <= 300).to_numpy()}
    C = {s: make_c(df, m) for s, m in sets.items()}
    preds = {}
    for mname in MODELS:
        for flt in FILTERS:
            f = OUT / f"{mname}_{flt}.npz"
            if not f.exists():
                continue
            z = np.load(f)
            for rule in (["model"] if flt == "F0" else ["model", "zero"]):
                preds[(mname, flt, rule)] = (z[rule], z["chance" if rule == "model" else "chance_zero"])
    rng = np.random.default_rng(SEED)
    draws = {s: [np.bincount(rng.integers(0, c["ns"], c["ns"]), minlength=c["ns"]).astype(float) for _ in range(N_BOOT)]
             for s, c in C.items()}
    boot, t0 = {}, time.time()
    for key, (p, _) in preds.items():
        for s, m in sets.items():
            f = OUT / f"boot_{'_'.join(key)}_{s}_{N_BOOT}.csv"
            if f.exists():
                boot[key + (s,)] = pd.read_csv(f); continue
            if time.time() - t0 > budget:
                print(f"time budget used; run again (next: {key} {s})"); return
            b = pd.DataFrame([metrics(C[s], p[m], w) for w in draws[s]])
            b.to_csv(f, index=False); boot[key + (s,)] = b
            print(f"  bootstrapped {key} {s}", flush=True)
    keys4, better = ["d2", "mae_eal", "gini", "pr_auc"], {"d2": 1, "mae_eal": -1, "gini": 1, "pr_auc": 1}
    rows, conf = [], []
    for (mname, flt, rule), (p, ch) in preds.items():
        for s, m in sets.items():
            pt, b, ref = metrics(C[s], p[m], np.ones(C[s]["ns"])), boot[(mname, flt, rule, s)], boot[(mname, "F0", "model", s)]
            row = {"model": mname, "filter": flt, "train_on": FNAME[flt], "excluded_pairs": rule, "scored_on": s, **pt}
            for k in keys4:
                d = b[k] - ref[k]; lo, hi = d.quantile(.025), d.quantile(.975)
                row[f"{k}_vs_F0_95ci"] = f"{lo:+.3f} to {hi:+.3f}"
                row[f"{k}_vs_F0"] = ("better" if np.sign(d.median()) == better[k] else "worse") if (lo > 0 or hi < 0) else "tie"
            rows.append(row)
        conf.append({"model": mname, "filter": flt, "excluded_pairs": rule, **county_confusion(df, sets["range"], ch)})
    out = pd.DataFrame(rows)
    out.round(4).to_csv(HERE / "results" / "round9_metrics.csv", index=False)
    cf = pd.DataFrame(conf)
    cf.round(4).to_csv(HERE / "results" / "round9_county_confusion.csv", index=False)

    # chart: D2 and MAE vs current training (F0), each filter, zero rule, both models, both scoring sets
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.6), sharey=True)
    labs = [f"{FNAME[f]}" for f in FILTERS[1:]]
    TD2, TMAE = "Tweedie D², model predicts all pairs", "MAE county EAL, \\$M/yr, excluded pairs = \\$0"
    for ax, (k, s) in zip(axes, [("d2", "all"), ("d2", "range"), ("mae_eal", "all"), ("mae_eal", "range")]):
        for j, (mname, col, off) in enumerate([("K12", "#888888", -0.15), ("Y4", "#2a6fdb", 0.15)]):
            for i, flt in enumerate(FILTERS[1:]):
                rule = "model" if k == "d2" else "zero"     # D2 is undefined when a pair with damage gets exactly $0
                d = boot[(mname, flt, rule, s)][k] - boot[(mname, "F0", "model", s)][k]
                lo, mid, hi = d.quantile([.025, .5, .975])
                ax.plot([lo, hi], [i + off] * 2, color=col, lw=2); ax.plot(mid, i + off, "o", color=col, ms=4,
                                                                        label=mname if i == 0 else None)
        ax.axvline(0, color="black", lw=0.8)
        ax.set_title((TD2 if k == 'd2' else TMAE) + "\nscored on "
                     f"{'all pairs within 500 km' if s == 'all' else 'pairs within 300 km'}", fontsize=9)
        ax.tick_params(labelsize=8); ax.set_xlabel("difference vs training on all pairs (95%)", fontsize=8)
    axes[0].set_yticks(range(len(labs))); axes[0].set_yticklabels(labs, fontsize=8); axes[0].invert_yaxis()
    axes[0].legend(fontsize=8, loc="lower left")
    fig.suptitle("Round 9: training only on relevant pairs vs training on all pairs within 500 km (D² higher better, MAE lower better)", fontsize=11)
    fig.tight_layout(); fig.savefig(HERE / "results" / "round9_summary.png", dpi=150)

    pd.set_option("display.width", 260); pd.set_option("display.max_colwidth", 40)
    show = ["model", "filter", "excluded_pairs", "scored_on", "d2", "mae_eal", "gini", "pr_auc", "bias", "bias_ts", "bias_c12",
            "bias_c3"] + [f"{k}_vs_F0" for k in keys4]
    print(out[show].round(3).to_string(index=False))
    print(cf.round(3).to_string(index=False))


if __name__ == "__main__":
    if sys.argv[1] == "fit":
        run_fit(sys.argv[2:] or None)
    else:
        run_score(float(sys.argv[2]) if len(sys.argv) > 2 else 1e9)
