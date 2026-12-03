"""Round 11, model 2/3: explainable two-part GLM, unbiased across storm tiers and county sizes (2026-11-28).

    python3 sandbox/round11_explain.py run      # fixed variants + nested pipeline -> results/round11_explain*.csv
    python3 sandbox/round11_explain.py curves   # final model fitted on all storms: coefficients + damage curves

Structure = K12 (only GLMs, every coefficient readable): average of
  A  chance of damage (logistic) x share lost if damaged (gamma), total property
  B  the same two-part model fitted separately to wind, surge (coastal counties only) and rain damage, summed.
Every variant below is physically motivated and fixed in advance:
  beta      within-storm weight exposure^beta (round 11 step 3: 0.5 lets small counties shape the curve)
  log_pop   county population (small counties lose 1.73x the share at the same storm and wind)
  cap       wind held flat above cap m/s (50 = K12; majors were 0.6x, so test 60 and 70)
  dur       hours of strong wind (log) also in member A (the strongest input in every tree model)
  pdef      storm's minimum central pressure deficit (surge / size proxy for giants)
  stall     hours within 100 km (log) and forward speed (slow storms rain more) in member B
Honest testing: NESTED. Inside each outer fold (3 repeats x 5 folds, whole storms held out), the training storms
are split into 5 inner storm folds (stratified by tier and damage). Inner held-out predictions choose the variant
(rule below) and learn one multiplier per storm tier, shrunk toward 1; then the chosen variant is refitted on all
training storms, applied to the held-out storms, and multiplied by its tier factor. Nothing sees test storms.
Selection rule (fixed in advance): among variants whose inner D2 is within 0.02 of the best inner D2, pick the
lowest mean |log(pred / recorded)| over the 3 storm tiers and 4 county-size groups.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from lib import TIERS, two_part
from round8 import row_dev

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RES = HERE / "results"
SEED, YEARS, KAPPA, D2_SLACK = 42, 25, 5.0, 0.02
POP_EDGES, POP_LAB = [-1, 1e4, 5e4, 2.5e5, 1e9], ["<10k", "10-50k", "50-250k", "250k+"]


def load():
    df = pd.read_csv(HERE / "data" / "hurricane_model_dataset.csv", dtype={"fips": str})
    sc = pd.read_csv(ROOT / "final" / "storm_county.csv", dtype={"fips": str},
                     usecols=["storm_id", "fips", "month", "hours_within_100km", "rmax_km_at_min"])
    st = pd.read_csv(ROOT / "final" / "storms.csv", usecols=["storm_id", "min_pmin_mb"])
    df = df.merge(sc, on=["storm_id", "fips"], how="left").merge(st, on="storm_id", how="left")
    df["log_pop"] = np.log(np.maximum(df.population, 1))
    df["pdef"] = (1013 - df.min_pmin_mb).clip(lower=0).fillna(0)
    df["log_h100"] = np.log1p(df.hours_within_100km.fillna(0))
    for cap in (55, 60, 70):
        df[f"wind_cap{cap}"] = df.wind_ms.clip(upper=cap)
        df[f"wind_excess_cap{cap}"] = df.wind_excess.clip(upper=cap - 17.5)
        df[f"coastal_x_wind_cap{cap}"] = df.coastal * df[f"wind_excess_cap{cap}"]
    df["tier"] = df.storm_strength.map({t: i for i, t in enumerate(TIERS)}).to_numpy()
    df["pg"] = pd.cut(df.population, POP_EDGES, labels=POP_LAB).astype(str)
    return df


def feats(cap=50, a_extra=(), b_extra=()):
    t = "" if cap == 50 else str(cap)
    A = [f"wind_cap{t}", f"coastal_x_wind_cap{t}", "log_dist_km", "coastal", "pop_lat"] + list(a_extra)
    B = [f"wind_cap{t}", f"wind_excess_cap{t}", f"coastal_x_wind_cap{t}", "log_wind_exposure", "log_dist_km",
         "coastal", "log_density"] + list(b_extra)
    return A, B


def model(beta=1.0, cap=50, a_extra=(), b_extra=(), size_only=None):
    A, B = feats(cap, a_extra, b_extra)
    so = list(size_only or [])

    def f(df, fit):
        kw = {"beta": beta, "size_only": so or None}
        a = two_part(df, fit, "prop_usd_imp", features=A, **kw)
        b = two_part(df, fit, "prop_wind_usd_imp", features=B, **kw) \
            + two_part(df, fit, "prop_surge_usd", features=B, rows=(df.coastal == 1).to_numpy(), **kw) \
            + two_part(df, fit, "prop_rain_usd", features=B, **kw)
        return np.minimum((a + b) / 2, 1.0)
    f.spec = {"beta": beta, "cap": cap, "A": A, "B": B, "size_only": so}
    return f


FIX = ("log_pop",)
VARIANTS = {
    "V0 K12 (current)": model(),
    "V1 small-county fix (beta 0.5 + log pop)": model(0.5, 50, FIX, FIX),
    "V2 V1 + cap 60": model(0.5, 60, FIX, FIX),
    "V3 V1 + cap 70": model(0.5, 70, FIX, FIX),
    "V4 V1 + duration in A": model(0.5, 50, FIX + ("log_wind_exposure",), FIX),
    "V5 V1 + pressure deficit": model(0.5, 50, FIX + ("pdef",), FIX + ("pdef",)),
    "V6 V1 + stall (rain) in B": model(0.5, 50, FIX, FIX + ("log_h100", "log_fwd_speed")),
    "V7 V1 + cap 60 + duration + pressure + stall": model(0.5, 60, FIX + ("log_wind_exposure", "pdef"),
                                                        FIX + ("pdef", "log_h100", "log_fwd_speed")),
    "V8 V3 with log pop in share-lost step only": model(0.5, 70, FIX, FIX, size_only=FIX),
    "V9 V8 + duration in A": model(0.5, 70, FIX + ("log_wind_exposure",), FIX, size_only=FIX),
    "V10 V8 + stall (rain) in B": model(0.5, 70, FIX, FIX + ("log_h100", "log_fwd_speed"), size_only=FIX),
    "V11 V8 with cap 60": model(0.5, 60, FIX, FIX, size_only=FIX),
    "V12 V8 with cap 55": model(0.5, 55, FIX, FIX, size_only=FIX),
}
# storm-level minimum pressure is the storm's lifetime minimum (often far at sea), one value per storm: it
# overfits storms (large counties 2x in round 11 run 1). Kept for reporting, never eligible for selection.
CANDIDATES = [n for n in VARIANTS if "pressure" not in n]


def inner_folds(df, fit, k=5, seed=SEED):
    """Assign the training storms to k inner folds, stratified by tier and recorded damage."""
    s = df[fit].groupby("storm_id").agg(tier=("tier", "first"), rec=("prop_usd", "sum"))
    rng = np.random.default_rng(seed)
    out = {}
    for _, g in s.sort_values("rec", ascending=False).groupby("tier"):
        off = rng.integers(k)
        for i, sid in enumerate(g.index):
            out[sid] = (i + off) % k
    return df.storm_id.map(out).fillna(-1).to_numpy()


def bias_terms(rec, pred, tier, pg):
    out = []
    for t in range(3):
        m = tier == t
        out.append(np.log(max(pred[m].sum(), 1) / max(rec[m].sum(), 1)))
    for lab in POP_LAB:
        m = pg == lab
        out.append(np.log(max(pred[m].sum(), 1) / max(rec[m].sum(), 1)))
    return np.array(out)


def d2(rec, pred, e, fitmask_for_null):
    y = rec / 1e6
    null = rec[fitmask_for_null].sum() / e[fitmask_for_null].sum() * e / 1e6
    return 1 - row_dev(y, pred / 1e6).sum() / row_dev(y, null).sum()


def tier_factors(rec, pred, tier, sid):
    f = np.ones(3)
    for t in range(3):
        m = tier == t
        n = len(np.unique(sid[m]))
        if pred[m].sum() > 0 and n:
            f[t] = (rec[m].sum() / pred[m].sum()) ** (n / (n + KAPPA))
    return f


def run(argv):
    import time
    budget = float(argv[0]) if argv else 150
    df = load()
    e, rec, tier, pg, sid = (df.bldg_value.to_numpy(float), df.prop_usd.to_numpy(float), df.tier.to_numpy(),
                             df.pg.to_numpy(), df.storm_id.to_numpy())
    out_dir = HERE / "data" / "round11"
    names = list(VARIANTS)
    t0 = time.time()
    for r in range(3):
        f = out_dir / f"explain3_r{r}.npz"
        if f.exists():
            continue
        if time.time() - t0 > budget:
            print("time budget used; run again"); return
        fold = df[f"fold_all_r{r}"].to_numpy()
        fixed = np.zeros((len(names), len(df))); nested = np.zeros(len(df)); nested_nocal = np.zeros(len(df))
        cal = np.zeros((len(names), len(df)))
        log = []
        for k in range(5):
            held, fit = fold == k, fold != k
            inner = inner_folds(df, fit, seed=SEED + 10 * r + k)
            ioof = np.zeros((len(names), len(df)))
            for j in range(5):
                ih, ifit = fit & (inner == j), fit & (inner != j)
                for v, n in enumerate(names):
                    ioof[v, ih] = (VARIANTS[n](df, ifit) * e)[ih]
            d2s = np.array([d2(rec[fit], ioof[v, fit], e[fit], np.ones(fit.sum(), bool)) for v in range(len(names))])
            bt = np.array([np.mean(np.abs(bias_terms(rec[fit], ioof[v, fit], tier[fit], pg[fit]))) for v in range(len(names))])
            elig = np.array([n in CANDIDATES for n in names])
            ok = elig & (d2s >= d2s[elig].max() - D2_SLACK)
            best = int(np.argmin(np.where(ok, bt, np.inf)))
            tf = tier_factors(rec[fit], ioof[best, fit], tier[fit], sid[fit])
            for v, n in enumerate(names):
                fixed[v, held] = (VARIANTS[n](df, fit) * e)[held]
                tfv = tier_factors(rec[fit], ioof[v, fit], tier[fit], sid[fit])
                cal[v, held] = fixed[v, held] * tfv[tier[held]]
            nested_nocal[held] = fixed[best, held]
            nested[held] = fixed[best, held] * tf[tier[held]]
            log.append({"repeat": r, "fold": k, "chosen": names[best], "tier_factor_TS": tf[0], "tier_factor_C12": tf[1],
                        "tier_factor_C3": tf[2], **{f"inner_d2_{v}": d2s[v] for v in range(len(names))},
                        **{f"inner_bias_{v}": bt[v] for v in range(len(names))}})
        np.savez_compressed(f, fixed=fixed, cal=cal, nested=nested, nested_nocal=nested_nocal)
        pd.DataFrame(log).to_csv(out_dir / f"explain3_log_r{r}.csv", index=False)
        print(f"repeat {r}: {time.time() - t0:.0f}s", flush=True)
    score(df)


def decile_calibration(pred, rec):
    q = pd.qcut(pd.Series(pred).rank(method="first"), 10, labels=False)
    g = pd.DataFrame({"q": q, "p": pred, "r": rec}).groupby("q").sum()
    return (g.p / g.r).to_numpy()


def score(df):
    import round11 as R
    out_dir = HERE / "data" / "round11"
    Z = [np.load(out_dir / f"explain3_r{r}.npz") for r in range(3)]
    preds = {n: np.mean([z["fixed"][v] for z in Z], 0) for v, n in enumerate(VARIANTS)}
    for v, n in enumerate(VARIANTS):
        if n.split()[0] in ("V3", "V8", "V9", "V10", "V11", "V12"):
            preds[n.split()[0] + " x nested tier factor"] = np.mean([z["cal"][v] for z in Z], 0)
    preds["N1 nested: chosen variant"] = np.mean([z["nested_nocal"] for z in Z], 0)
    preds["N2 nested: chosen variant x tier factor"] = np.mean([z["nested"] for z in Z], 0)
    preds["Y4 (round 8)"] = R.heldout("B_Y4round8best")
    preds["Ensemble (round 10)"] = np.mean([R.heldout(n) for n in R.ENS], 0)
    rec = df.prop_usd.to_numpy(float)
    grp = df.pg.to_numpy()
    rng = np.random.default_rng(SEED)
    sc = pd.DataFrame([{"model": n, **R.score_all(df, p, rec, grp, rng)} for n, p in preds.items()])
    pr = R.paired(df, preds, "V0 K12 (current)", np.random.default_rng(SEED))
    dec = pd.DataFrame({n: decile_calibration(p, rec) for n, p in preds.items()}).T
    dec.columns = [f"dec{i + 1}" for i in range(10)]
    wb = pd.cut(df.wind_ms, [0, 17.5, 33, 43, 50, 60, 99], labels=["<17.5", "17.5-33", "33-43", "43-50", "50-60", "60+"])
    band = pd.DataFrame({n: pd.Series(p).groupby(wb.to_numpy()).sum() / pd.Series(rec).groupby(wb.to_numpy()).sum()
                         for n, p in preds.items()}).T
    band.columns = [f"band_{c}" for c in band.columns]
    out = sc.merge(pr, on="model").merge(dec, left_on="model", right_index=True).merge(band, left_on="model", right_index=True)
    out.round(4).to_csv(RES / "round11_explain.csv", index=False)
    logs = pd.concat([pd.read_csv(out_dir / f"explain3_log_r{r}.csv") for r in range(3)])
    logs.to_csv(RES / "round11_explain_nested_log.csv", index=False)
    pd.set_option("display.width", 260); pd.set_option("display.max_colwidth", 44)
    print(out[["model", "d2_all", "d2_range", "gini_all", "pr_auc_all", "mae_eal_all", "storm_sd_log_ratio", "bias_all",
               "bias_ts_all", "bias_c12_all", "bias_c3_all"]].round(3).to_string(index=False))
    print(out[["model"] + [f"bias_pop{l}" for l in POP_LAB] + ["bias_pop<10k_lo", "bias_pop<10k_hi"]].round(2).to_string(index=False))
    print(out[["model", "d2_vs_V0_lo", "d2_vs_V0_hi", "bias<10k_vs_V0_lo", "bias<10k_vs_V0_hi", "bias<50k_vs_V0_lo",
               "bias<50k_vs_V0_hi"]].round(3).to_string(index=False))
    print(out[["model"] + [f"dec{i}" for i in (1, 5, 8, 9, 10)] + list(band.columns)].round(2).to_string(index=False))
    print(logs.chosen.value_counts().to_string())
    print(logs[["tier_factor_TS", "tier_factor_C12", "tier_factor_C3"]].describe().loc[["mean", "min", "max"]].round(2))


FINAL = "V12 V8 with cap 55"


def predict_on(fn, df, fit, new):
    """Fit `fn` on df[fit], predict share lost for the rows of `new` (appended, never fitted on)."""
    allr = pd.concat([df, new], ignore_index=True)
    fit2 = np.r_[fit, np.zeros(len(new), bool)]
    return fn(allr, fit2)[len(df):]


def final(argv):
    """Final explainable model on all storms: tier factors, coefficients, damage curves, county EAL (2024 exposure)."""
    from lib import two_part
    df = load()
    fn = VARIANTS[FINAL]
    v = list(VARIANTS).index(FINAL)
    rec, tier, sid = df.prop_usd.to_numpy(float), df.tier.to_numpy(), df.storm_id.to_numpy()
    oof = np.mean([np.load(HERE / "data" / "round11" / f"explain3_r{r}.npz")["fixed"][v] for r in range(3)], 0)
    tf = tier_factors(rec, oof, tier, sid)
    allfit = np.ones(len(df), bool)
    # coefficients (standardized inputs) of every member
    spec = fn.spec
    co = []
    for member, tgt, F, rows in [("A total", "prop_usd_imp", spec["A"], None), ("B wind", "prop_wind_usd_imp", spec["B"], None),
                                 ("B surge", "prop_surge_usd", spec["B"], (df.coastal == 1).to_numpy()),
                                 ("B rain", "prop_rain_usd", spec["B"], None)]:
        _, c = two_part(df, allfit, tgt, features=F, rows=rows, beta=spec["beta"], size_only=spec["size_only"], details=True)
        co.append(c.assign(member=member))
    co = pd.concat(co)[["member", "feature", "chance", "size"]]
    co.round(4).to_csv(RES / "round11_explain_coefficients.csv", index=False)
    # damage curves: share lost vs county wind, coastal/inland x county size (other inputs at damaged-row medians)
    base = df[df.prop_usd > 0].median(numeric_only=True)
    rows = []
    for coastal in (0, 1):
        for pop in (5e3, 2e4, 1e5, 1e6):
            for w in range(18, 76, 4):
                r = base.copy()
                r["wind_ms"], r["coastal"], r["population"] = w, coastal, pop
                r["wind_excess"] = max(w - 17.5, 0)
                for cap, t in ((50, ""), (55, "55"), (60, "60"), (70, "70")):
                    r[f"wind_cap{t}"] = min(w, cap); r[f"wind_excess_cap{t}"] = min(max(w - 17.5, 0), cap - 17.5)
                    r[f"coastal_x_wind_cap{t}"] = coastal * r[f"wind_excess_cap{t}"]
                r["log_pop"], r["bldg_value"] = np.log(pop), 1.0
                rows.append(r)
    grid = pd.DataFrame(rows)
    for col in df.columns:
        if col not in grid:
            grid[col] = df[col].iloc[0] if df[col].dtype == object else 0
    grid["share_lost"] = predict_on(fn, df, allfit, grid[df.columns])
    cv = grid[["coastal", "population", "wind_ms", "share_lost"]]
    cv.to_csv(RES / "round11_explain_curves.csv", index=False)
    # county EAL: every 2000-2024 storm on 2024 exposure, x tier factor, / 25 seasons
    new = df.copy()
    new["population"], new["bldg_value"] = df.population_2024, df.bldg_value_2024
    new["log_pop"] = np.log(np.maximum(new.population, 1))
    share = predict_on(fn, df, allfit, new)
    dollars = share * df.bldg_value_2024.to_numpy(float) * tf[tier]
    # wind part (like-for-like with FEMA's hurricane = wind): split each pair by the B members' wind share
    sp = fn.spec; kw = {"beta": sp["beta"], "size_only": sp["size_only"] or None}
    def member(tgt, rows=None):
        return predict_on(lambda d, f: two_part(d, f, tgt, features=sp["B"], rows=None if rows is None else (d.coastal == 1).to_numpy(), **kw), df, allfit, new)
    bw, bs, br = member("prop_wind_usd_imp"), member("prop_surge_usd", True), member("prop_rain_usd")
    wshare = np.divide(bw, bw + bs + br, out=np.ones_like(bw), where=(bw + bs + br) > 0)
    eal = (pd.DataFrame({"fips": df.fips, "pred": dollars, "wind": dollars * wshare, "rec": rec,
                         "recw": df.prop_wind_usd.to_numpy(float)}).groupby("fips").sum() / YEARS) \
        .rename(columns={"pred": "property_eal_usd", "wind": "property_wind_eal_usd", "rec": "recorded_eal_usd_that_year",
                         "recw": "recorded_wind_eal_usd_that_year"}).reset_index()
    eal.round(0).to_csv(RES / "round11_explain_eal_by_county.csv", index=False)
    pd.Series(tf, index=TIERS).to_csv(RES / "round11_explain_tier_factors.csv", header=["factor"])
    print("tier factors (all storms, shrunk):", dict(zip(TIERS, tf.round(3))))
    print(co.round(3).to_string(index=False))
    piv = cv[cv.wind_ms.isin([22, 30, 38, 46, 58, 70])].pivot_table(index=["coastal", "population"], columns="wind_ms", values="share_lost")
    print((piv * 100).round(3).to_string())
    print(f"property EAL (2024 exposure): ${eal.property_eal_usd.sum() / 1e9:.2f}B/yr (wind part ${eal.property_wind_eal_usd.sum() / 1e9:.2f}B); "
          f"recorded average ${eal.recorded_eal_usd_that_year.sum() / 1e9:.2f}B/yr (wind ${eal.recorded_wind_eal_usd_that_year.sum() / 1e9:.2f}B)")


if __name__ == "__main__":
    {"run": run, "score": lambda a: score(load()), "final": final}[sys.argv[1]](sys.argv[2:])
