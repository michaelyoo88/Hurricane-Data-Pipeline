"""Round 13: how far from the storm to keep counties (2026-11-29).

    python3 sandbox/round13.py run [sec]   # held-out predictions per radius (cached, rerun until done)
    python3 sandbox/round13.py score       # -> results/round13_radius.csv
    python3 sandbox/round13.py eal         # table EAL 1975-2025 per radius -> results/round13_radius_eal.csv
    python3 sandbox/round13.py chart       # -> results/round13_radius.png

For each radius R in 100-500 km, models are TRAINED only on storm x county pairs with min_dist_km <= R and predict
$0 beyond R. Every version is scored on the SAME pairs, so the numbers compare:
  "all"   = every pair within 500 km (what a smaller radius misses counts against it); D2 on this set is not
            usable below 500 km: a pair beyond R is predicted exactly $0, and any recorded loss there sends the
            deviance to infinity. Bias, Gini and the share of recorded loss inside R are used instead.
  "near"  = pairs within 100 km, where every version predicts (fit quality alone)
Models (final versions from rounds 11-12, unchanged otherwise): property V12 x nested tier factor; crop C3 x nested
tier factor; people = group-file two-part GLM (K12 inputs); and the round-12 frequency x severity table for all three.
Same storm folds (3 x 5), same nested inner folds and category multipliers as before.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RES, OUT = HERE / "results", HERE / "data" / "round13"
OUT.mkdir(parents=True, exist_ok=True)
RADII = [100, 200, 300, 400, 500]
SEED = 42


def load():
    import round11_crop as C
    df = C.load_crop()                                       # round-11 features + crop labels (best, noaa, rma)
    df["best_usd"] = df.best_usd.clip(lower=0)
    df["band"] = np.clip(np.searchsorted([0, 17.5, 25, 33, 43, 50, 999], df.wind_ms.to_numpy(), side="right") - 1, 0, 5)
    df["small"] = (df.population < 5e4).astype(int)
    df["coastal"] = df.coastal.astype(int)
    df["hit"] = (df.wind_ms >= 17.5).astype(int)
    return df


def models():
    import round11_explain as X, round11_crop as C, round12 as R12
    from lib import two_part
    v12 = X.VARIANTS[X.FINAL]
    c3 = C.crop_fn(*C.CVARIANTS[C.CFINAL])
    people = lambda df, fit: two_part(df, fit, "people_equiv", ["wind_cap", "coastal_x_wind_cap", "log_dist_km", "coastal", "pop_lat"],
                                      exposure="population", cap=1.0)

    def table(train_col, expo, split):
        def f(df, fit):
            t = R12.severity(df, fit, train_col, expo, split)
            return R12.lookup(t, df.band.to_numpy(), df.tier.to_numpy(), df.coastal.to_numpy(), df.small.to_numpy(), split)
        return f
    # name: (fn, exposure, label used for the category factor, nested category factor?)
    return {"property|GLM (V12)": (v12, "bldg_value", "prop_usd", True),
            "property|table": (table("prop_usd_imp", "bldg_value", True), "bldg_value", None, False),
            "crop|GLM (C3)": (c3, "farm_timber_value", "best_usd", True),
            "crop|table": (table("best_usd", "farm_timber_value", True), "farm_timber_value", None, False),
            "people|GLM (K12)": (people, "population", None, False),
            "people|table": (table("people_equiv", "population", False), "population", None, False)}


def run(argv):
    import round11_explain as X
    budget = float(argv[0]) if argv else 150
    df = load()
    tier, sid, dist = df.tier.to_numpy(), df.storm_id.to_numpy(), df.min_dist_km.to_numpy()
    t0 = time.time()
    for name, (fn, expo, cal_label, nested) in models().items():
        e = df[expo].to_numpy(float)
        for R in RADII:
            for r in range(3):
                f = OUT / f"{name.replace('|', '_').replace(' ', '').replace('(', '').replace(')', '')}_R{R}_r{r}.npy"
                if f.exists():
                    continue
                if time.time() - t0 > budget:
                    print(f"time budget used; run again (next: {name} R{R} r{r})"); return
                keep = dist <= R
                fold = df[f"fold_all_r{r}"].to_numpy()
                pred = np.zeros(len(df))
                for k in range(5):
                    held, fit = fold == k, (fold != k) & keep
                    p = fn(df, fit) * e
                    if nested:
                        inner, ioof = X.inner_folds(df, fit, seed=SEED + 10 * r + k), np.zeros(len(df))
                        for j in range(5):
                            ih, ifit = fit & (inner == j), fit & (inner != j)
                            ioof[ih] = (fn(df, ifit) * e)[ih]
                        rec = df[cal_label].to_numpy(float)
                        tf = X.tier_factors(rec[fit], ioof[fit], tier[fit], sid[fit])
                        p = p * tf[tier]
                    pred[held & keep] = p[held & keep]
                np.save(f, pred)
                print(f"  {name} R{R} r{r}: {time.time() - t0:.0f}s", flush=True)
    print("all done")


def preds(df):
    out = {}
    for name in models():
        for R in RADII:
            stem = f"{name.replace('|', '_').replace(' ', '').replace('(', '').replace(')', '')}_R{R}"
            out[(name, R)] = np.mean([np.load(OUT / f"{stem}_r{r}.npy") for r in range(3)], axis=0)
    return out


def score(argv):
    import round12 as R12
    df = load()
    P = preds(df)
    rec_col = {"property": "prop_usd", "crop": "best_usd", "people": "people_equiv"}
    expo = {"property": "bldg_value", "crop": "farm_timber_value", "people": "population"}
    mult = {"property": 1.0, "crop": 1.0, "people": R12.VSL_2023}
    near = (df.min_dist_km <= 100).to_numpy()
    rows = []
    for (name, R), p in P.items():
        cat, model = name.split("|")
        rec = df[rec_col[cat]].to_numpy(float) * mult[cat]
        p = p * mult[cat]
        keep = (df.min_dist_km <= R).to_numpy()
        a = R12.score(df, p, rec, expo[cat])
        n = R12.score(df[near].reset_index(drop=True), p[near], rec[near], expo[cat])
        rows.append({"category": cat, "model": model, "radius_km": R, "pairs_trained": int(keep.sum()),
                     "recorded_share_inside": rec[keep].sum() / rec.sum(),
                     **{f"{k} (all)": v for k, v in a.items()}, "D2 (near)": n["D2"], "bias (near)": n["bias"]})
    out = pd.DataFrame(rows)
    out.round(4).to_csv(RES / "round13_radius.csv", index=False)
    pd.set_option("display.width", 260)
    cols = ["category", "model", "radius_km", "recorded_share_inside", "D2 (all)", "D2 (near)", "gini county (all)", "bias (all)",
            "bias TD / TS (all)", "bias Cat 1-2 (all)", "bias Cat 3+ (all)", "bias <10k (all)", "bias 250k+ (all)"]
    print(out[cols].round(3).to_string(index=False))


def eal(argv):
    """Round-12 table EAL (1975-2025 tracks, 2024 values) when counties beyond R km are left out of both the
    severity table and the frequency count."""
    import round12 as R12
    df = load()
    cty = R12.counties()
    sc = pd.read_csv(ROOT / "final" / "storm_county.csv", dtype={"fips": str}, usecols=["storm_id", "fips", "year", "wind_est_ms", "min_dist_km"])
    sc = sc[sc.fips.isin(cty.index)].copy()
    peak = sc.groupby("storm_id").wind_est_ms.transform("max")
    sc["tier"] = np.select([peak < 33, peak < 50], [0, 1], 2)
    sc["band"] = R12.band_of(sc.wind_est_ms.to_numpy())
    sc["coastal"], sc["small"] = sc.fips.map(cty.coastal).to_numpy(), sc.fips.map(cty.small).to_numpy()
    hc = pd.Index(cty.index).get_indexer(sc.fips)
    rows = []
    for R in RADII:
        keep_d = (df.min_dist_km <= R).to_numpy()
        keep_h = (sc.min_dist_km <= R).to_numpy()
        r = {"radius_km": R}
        for cat, (train_col, _, expo, split) in R12.CATS.items():
            t = R12.severity(df, keep_d, train_col, expo, split)
            sh = R12.lookup(t, sc.band.to_numpy(), sc.tier.to_numpy(), sc.coastal.to_numpy(), sc.small.to_numpy(), split)
            m = R12.VSL_2023 if cat == "people" else 1.0
            e = cty[expo].to_numpy(float)[hc]
            r[f"{cat}_eal_busd"] = (sh * e * keep_h).sum() / R12.SEASONS_LONG * m / 1e9
            r[f"{cat}_counties_with_eal"] = int(len(np.unique(hc[keep_h & (sh > 0)])))
        rows.append(r)
    out = pd.DataFrame(rows)
    out.round(4).to_csv(RES / "round13_radius_eal.csv", index=False)
    print(out.round(3).to_string(index=False))


def chart(argv):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = pd.read_csv(RES / "round13_radius.csv")
    BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
    metrics = [("recorded_share_inside", "Share of recorded loss inside radius", 1), ("D2 (near)", "D², pairs within 100 km", None),
               ("gini county (all)", "Gini of county totals", None), ("bias (all)", "Total bias (pred / recorded)", 1),
               ("bias Cat 3+ (all)", "Cat 3+ bias", 1), ("bias <10k (all)", "Counties <10k bias", 1)]
    fig, axes = plt.subplots(3, len(metrics), figsize=(19, 9), sharex=True)
    for i, cat in enumerate(["property", "crop", "people"]):
        g = s[s.category == cat]
        for j, (col, title, ref) in enumerate(metrics):
            ax = axes[i, j]
            if ref:
                ax.axhline(ref, color=INK2, lw=1, ls="--")
            for (model, gm), col_ in zip(g.groupby("model", sort=False), (BLUE, ORANGE)):
                gm = gm.sort_values("radius_km")
                ax.plot(gm.radius_km, gm[col], marker="o", color=col_, lw=2, ms=5, label=model)
            ax.grid(color=GRID); ax.set_axisbelow(True)
            for sp in ("top", "right"): ax.spines[sp].set_visible(False)
            for sp in ("left", "bottom"): ax.spines[sp].set_color(GRID)
            ax.tick_params(colors=INK2, labelsize=8.5)
            ax.set_xticks(RADII)
            if i == 0: ax.set_title(title, fontsize=10, color=INK, loc="left")
            if j == 0: ax.set_ylabel(cat.capitalize(), fontsize=11, color=INK)
            if i == 2: ax.set_xlabel("radius kept (km)", fontsize=9, color=INK2)
            if j == 0: ax.legend(frameon=False, fontsize=8, loc="lower right")
            if col.startswith("D2"):
                ax.set_ylim(-0.05, 1)
            if col.startswith("gini"):
                ax.set_ylim(0.8, 1.0)
            if col == "recorded_share_inside":
                ax.set_ylim(0.75, 1.02)
    fig.suptitle("Round 13: counties kept within 100-500 km of the storm, scored on storms the models never saw", fontsize=13, color=INK, x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(RES / "round13_radius.png", dpi=130); print("saved results/round13_radius.png")


if __name__ == "__main__":
    {"run": run, "score": score, "eal": eal, "chart": chart}[sys.argv[1]](sys.argv[2:])
