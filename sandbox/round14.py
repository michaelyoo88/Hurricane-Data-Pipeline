"""Round 14: robustness of the findings to definitions and settings (2026-11-29).

    python3 sandbox/round14.py crop      # 1. crop label rule x exposure      -> results/round14_crop_defs.csv
    python3 sandbox/round14.py wind      # 2. property on wind-only labels   -> results/round14_wind_only.csv
    python3 sandbox/round14.py beta      # 3. within-storm weight power      -> results/round14_beta.csv
    python3 sandbox/round14.py cap       # 4. wind cap + category cut points -> results/round14_cap_cuts.csv
    python3 sandbox/round14.py groups    # 5. other county groupings         -> results/round14_groups.csv
    python3 sandbox/round14.py chart     # -> results/round14_*.png

Every model is a final round-11/12 model with ONE setting changed, tested exactly as before: whole storms held out
(3 repeats x 5 folds), category multipliers learned inside the training storms, scored on the label it was trained
for. EAL = every 2000-2024 storm on 2024 values / 25 (GLMs), compared with FEMA NRI by county population group.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RES, OUT = HERE / "results", HERE / "data" / "round14"
OUT.mkdir(parents=True, exist_ok=True)
SEED, YEARS = 42, 25
TIERS = ["TD / TS", "Cat 1-2", "Cat 3+"]
POP_EDGES, POP_LAB = [-1, 1e4, 5e4, 2.5e5, 1e9], ["<10k", "10-50k", "50-250k", "250k+"]


def load():
    import round13
    df = round13.load()
    sc = pd.read_csv(ROOT / "final" / "storm_county.csv", dtype={"fips": str}, usecols=["storm_id", "fips", "crop_dmg_extra_usd2023"])
    df = df.merge(sc, on=["storm_id", "fips"], how="left")
    cy = pd.read_csv(ROOT / "final" / "county_year.csv", dtype={"fips": str}, usecols=["fips", "year", "farm_value_usd2023", "forest_value_usd2023"])
    df = df.merge(cy.rename(columns={"farm_value_usd2023": "farm_only"})[["fips", "year", "farm_only"]], on=["fips", "year"], how="left")
    c24 = cy[cy.year == 2024].set_index("fips")
    df["farm_only"] = df.farm_only.fillna(0)
    df["farm_only_2024"] = df.fips.map(c24.farm_value_usd2023).fillna(0)
    df["noaa_hur_usd"] = (df.crop_usd - df.crop_dmg_extra_usd2023.fillna(0)).clip(lower=0)
    df["rma_usd"] = df.rma_usd.clip(lower=0)
    df["sum_usd"] = df.crop_usd + df.rma_usd
    for cap in (45, 50, 55, 60, 65, 70):
        t = "" if cap == 50 else str(cap)
        df[f"wind_cap{t}"] = df.wind_ms.clip(upper=cap)
        df[f"wind_excess_cap{t}"] = df.wind_excess.clip(upper=cap - 17.5)
        df[f"coastal_x_wind_cap{t}"] = df.coastal * df[f"wind_excess_cap{t}"]
    df["pg"] = pd.cut(df.population, POP_EDGES, labels=POP_LAB).astype(str)
    return df


def nested(df, fn, expo, cal_label, tier_col="tier"):
    """Held-out predictions (raw and x category factor), averaged over 3 repeats."""
    import round11_explain as X
    e, tier, sid = df[expo].to_numpy(float), df[tier_col].to_numpy(), df.storm_id.to_numpy()
    rec = df[cal_label].to_numpy(float)
    raw, cal = np.zeros(len(df)), np.zeros(len(df))
    for r in range(3):
        fold = df[f"fold_all_r{r}"].to_numpy()
        for k in range(5):
            held, fit = fold == k, fold != k
            inner, ioof = X.inner_folds(df, fit, seed=SEED + 10 * r + k), np.zeros(len(df))
            for j in range(5):
                ih, ifit = fit & (inner == j), fit & (inner != j)
                ioof[ih] = (fn(df, ifit) * e)[ih]
            tf = X.tier_factors(rec[fit], ioof[fit], tier[fit], sid[fit])
            p = fn(df, fit) * e
            raw[held] += p[held] / 3
            cal[held] += (p * tf[tier])[held] / 3
    return raw, cal


def eal_glm(df, fn, expo, expo24, cal_label, raw, tier_col="tier"):
    """County EAL (2024 values) from a fit on all storms x category factor learned from the held-out raw predictions."""
    import round11_explain as X
    tf = X.tier_factors(df[cal_label].to_numpy(float), raw, df[tier_col].to_numpy(), df.storm_id.to_numpy())
    new = df.copy()
    new[expo], new["population"] = df[expo24], df.population_2024
    new["log_pop"] = np.log(np.maximum(new.population, 1))
    share = X.predict_on(fn, df, np.ones(len(df), bool), new)
    d = share * df[expo24].to_numpy(float) * tf[df[tier_col].to_numpy()]
    return pd.Series(d).groupby(df.fips.to_numpy()).sum() / YEARS


def scores(df, pred, rec, expo):
    import round12 as R12
    s = R12.score(df, pred, rec, expo)
    keep = ["D2", "gini county", "bias", "bias TD / TS", "bias Cat 1-2", "bias Cat 3+"] + [f"bias {l}" for l in POP_LAB] + ["bias <10k lo", "bias <10k hi"]
    return {k: s[k] for k in keep}


def vs_fema(eal, fema_col, rec_eal=None):
    """EAL / FEMA by county population group (FEMA NRI v1.20 per county, 2023 $)."""
    import round12 as R12
    cty = R12.counties()
    f = {"bldg": cty.fema_bldg, "ag": cty.fema_ag, "people": cty.fema_people_usd}[fema_col]
    e = eal.reindex(cty.index).fillna(0)
    grp = pd.cut(cty.population, POP_EDGES, labels=POP_LAB).astype(str)
    o = {"EAL $M/yr": e.sum() / 1e6, "FEMA $M/yr": f.sum() / 1e6, "EAL/FEMA all": e.sum() / f.sum()}
    for lab in POP_LAB:
        m = grp == lab
        o[f"EAL/FEMA {lab}"] = e[m].sum() / f[m].sum()
    if rec_eal is not None:
        r = rec_eal.reindex(cty.index).fillna(0)
        for lab in POP_LAB:
            m = grp == lab
            o[f"recorded/FEMA {lab}"] = r[m].sum() / f[m].sum()
    return o


# ------------------------------------------------------------------ 1. crop definitions
def crop(argv):
    import round11_crop as C
    df = load()
    feats, beta, _, so = C.CVARIANTS[C.CFINAL]
    labels = {"NOAA only": "crop_usd", "NOAA hurricane records only": "noaa_hur_usd", "insurance only": "rma_usd",
              "max(NOAA, insurance) [current]": "best_usd", "NOAA + insurance": "sum_usd"}
    expos = {"farm + timber [current]": ("farm_timber_value", "farm_timber_value_2024"), "farm only": ("farm_only", "farm_only_2024")}
    rows = []
    for ename, (expo, expo24) in expos.items():
        for lname, lab in labels.items():
            fn = C.crop_fn(feats, beta, lab, so)
            fn2 = (lambda f_, ex: (lambda d, fit: __import__("lib").two_part(d, fit, lab, feats, exposure=ex, cap=10.0, beta=beta, size_only=so)))(fn, expo)
            raw, cal = nested(df, fn2, expo, lab)
            e = eal_glm(df, fn2, expo, expo24, lab, raw)
            rec_e = df.groupby("fips")[lab].sum() / YEARS
            rows.append({"label": lname, "exposure": ename, "recorded $M/yr": df[lab].sum() / YEARS / 1e6,
                         **scores(df, cal, df[lab].to_numpy(float), expo), **vs_fema(e, "ag", rec_e)})
            print(f"  {ename} | {lname}: done", flush=True)
    out = pd.DataFrame(rows)
    out.round(4).to_csv(RES / "round14_crop_defs.csv", index=False)
    pd.set_option("display.width", 260); pd.set_option("display.max_colwidth", 34)
    print(out[["exposure", "label", "recorded $M/yr", "bias", "bias TD / TS", "bias Cat 3+", "bias <10k", "gini county", "EAL $M/yr",
               "EAL/FEMA all"] + [f"EAL/FEMA {l}" for l in POP_LAB]].round(2).to_string(index=False))
    print(out[["exposure", "label"] + [f"recorded/FEMA {l}" for l in POP_LAB]].round(2).to_string(index=False))


# ------------------------------------------------------------------ 2. wind-only property labels (FEMA's hurricane scope)
def wind(argv):
    """FEMA's hurricane EAL covers wind; its surge and rain sit under coastal and riverine flooding. Train and score
    the property GLM and table on NOAA wind-type damage only (prop_wind_usd), compare with FEMA by size."""
    import round11_explain as X, round12 as R12
    from lib import two_part
    df = load()
    sp = X.VARIANTS[X.FINAL].spec
    kw = {"beta": sp["beta"], "size_only": sp["size_only"] or None}
    fns = {"GLM, total property [current]": (X.VARIANTS[X.FINAL], "prop_usd_imp", "prop_usd"),
           "GLM, wind-only": (lambda d, fit: np.minimum((two_part(d, fit, "prop_wind_usd_imp", sp["A"], **kw)
                                                          + two_part(d, fit, "prop_wind_usd_imp", sp["B"], **kw)) / 2, 1.0),
                              "prop_wind_usd_imp", "prop_wind_usd")}
    rows = []
    for name, (fn, train_col, rec_col) in fns.items():
        raw, cal = nested(df, fn, "bldg_value", rec_col)
        e = eal_glm(df, fn, "bldg_value", "bldg_value_2024", rec_col, raw)
        rec_e = df.groupby("fips")[rec_col].sum() / YEARS
        rows.append({"model": name, "scored on": rec_col, **scores(df, cal, df[rec_col].to_numpy(float), "bldg_value"), **vs_fema(e, "bldg", rec_e)})
    for name, train_col, rec_col in (("table, total property [current]", "prop_usd_imp", "prop_usd"), ("table, wind-only", "prop_wind_usd_imp", "prop_wind_usd")):
        p = np.zeros(len(df))
        for r in range(3):
            fold = df[f"fold_all_r{r}"].to_numpy()
            for k in range(5):
                h, fit = fold == k, fold != k
                t = R12.severity(df, fit, train_col, "bldg_value", True)
                p[h] += (R12.lookup(t, df.band.to_numpy(), df.tier.to_numpy(), df.coastal.to_numpy(), df.small.to_numpy(), True) * df.bldg_value.to_numpy())[h] / 3
        t = R12.severity(df, np.ones(len(df), bool), train_col, "bldg_value", True)
        sh = R12.lookup(t, df.band.to_numpy(), df.tier.to_numpy(), df.coastal.to_numpy(), df.small.to_numpy(), True)
        e = pd.Series(sh * df.bldg_value_2024.to_numpy()).groupby(df.fips.to_numpy()).sum() / YEARS
        rec_e = df.groupby("fips")[rec_col].sum() / YEARS
        rows.append({"model": name + " (2000-24 tracks)", "scored on": rec_col, **scores(df, p, df[rec_col].to_numpy(float), "bldg_value"), **vs_fema(e, "bldg", rec_e)})
    out = pd.DataFrame(rows)
    out.round(4).to_csv(RES / "round14_wind_only.csv", index=False)
    pd.set_option("display.width", 260); pd.set_option("display.max_colwidth", 40)
    print(out[["model", "D2", "bias", "bias TD / TS", "bias Cat 1-2", "bias Cat 3+", "bias <10k", "bias 250k+", "EAL $M/yr", "EAL/FEMA all"]
              + [f"EAL/FEMA {l}" for l in POP_LAB]].round(2).to_string(index=False))
    print(out[["model"] + [f"recorded/FEMA {l}" for l in POP_LAB]].round(2).to_string(index=False))


# ------------------------------------------------------------------ 3. within-storm weight power
def beta(argv):
    import round11_explain as X, round11_crop as C
    df = load()
    rows = []
    for b in (0.0, 0.25, 0.5, 0.75, 1.0):
        fp = X.model(b, 55, X.FIX, X.FIX, size_only=X.FIX)
        feats, _, lab, so = C.CVARIANTS[C.CFINAL]
        fc = C.crop_fn(feats, b, lab, so)
        for cat, fn, expo, expo24, rec_col, fema in (("property", fp, "bldg_value", "bldg_value_2024", "prop_usd", "bldg"),
                                                    ("crop", fc, "farm_timber_value", "farm_timber_value_2024", "best_usd", "ag")):
            raw, cal = nested(df, fn, expo, rec_col)
            e = eal_glm(df, fn, expo, expo24, rec_col, raw)
            rows.append({"category": cat, "beta": b, **scores(df, cal, df[rec_col].to_numpy(float), expo), **vs_fema(e, fema)})
        print(f"  beta {b}: done", flush=True)
    out = pd.DataFrame(rows)
    out.round(4).to_csv(RES / "round14_beta.csv", index=False)
    pd.set_option("display.width", 260)
    print(out[["category", "beta", "D2", "gini county", "bias", "bias TD / TS", "bias Cat 3+"] + [f"bias {l}" for l in POP_LAB]
              + ["bias <10k lo", "bias <10k hi", "EAL/FEMA <10k", "EAL/FEMA 10-50k"]].round(3).to_string(index=False))


# ------------------------------------------------------------------ 4. wind cap and storm-category cut points
def cap(argv):
    import round11_explain as X, round12 as R12
    df = load()
    rows = []
    for c in (45, 50, 55, 60, 65, 70):
        fn = X.model(0.5, c, X.FIX, X.FIX, size_only=X.FIX)
        raw, cal = nested(df, fn, "bldg_value", "prop_usd")
        e = eal_glm(df, fn, "bldg_value", "bldg_value_2024", "prop_usd", raw)
        rows.append({"test": "wind cap", "setting": f"{c} m/s", **scores(df, cal, df.prop_usd.to_numpy(float), "bldg_value"), **vs_fema(e, "bldg")})
        print(f"  cap {c}: done", flush=True)
    peak = df.groupby("storm_id").wind_ms.transform("max")
    fn = X.VARIANTS[X.FINAL]
    for lo, hi in ((30, 47), (33, 50), (36, 53)):
        df["tier_alt"] = np.select([peak < lo, peak < hi], [0, 1], 2)
        raw, cal = nested(df, fn, "bldg_value", "prop_usd", tier_col="tier_alt")
        rows.append({"test": "category cuts (GLM factors)", "setting": f"{lo} / {hi} m/s", **scores(df, cal, df.prop_usd.to_numpy(float), "bldg_value")})
        p = np.zeros(len(df))
        for r in range(3):
            fold = df[f"fold_all_r{r}"].to_numpy()
            for k in range(5):
                h, fit = fold == k, fold != k
                t = R12.severity(df.assign(tier=df.tier_alt), fit, "prop_usd_imp", "bldg_value", True)
                p[h] += (R12.lookup(t, df.band.to_numpy(), df.tier_alt.to_numpy(), df.coastal.to_numpy(), df.small.to_numpy(), True) * df.bldg_value.to_numpy())[h] / 3
        rows.append({"test": "category cuts (table cells)", "setting": f"{lo} / {hi} m/s", **scores(df, p, df.prop_usd.to_numpy(float), "bldg_value")})
        print(f"  cuts {lo}/{hi}: done", flush=True)
    out = pd.DataFrame(rows)
    out.round(4).to_csv(RES / "round14_cap_cuts.csv", index=False)
    pd.set_option("display.width", 260)
    print(out[["test", "setting", "D2", "gini county", "bias", "bias TD / TS", "bias Cat 1-2", "bias Cat 3+", "bias <10k", "bias 250k+",
               "EAL $M/yr", "EAL/FEMA <10k"]].round(3).to_string(index=False))


# ------------------------------------------------------------------ 5. other county groupings
def groups(argv):
    """Same final EALs, regrouped: population quintiles, density, coastal x size, Georgia split from the Carolinas,
    and the top states. Ratios = our EAL / FEMA and recorded / FEMA (sums over the group's counties)."""
    import round12 as R12
    cty = R12.counties()
    c0 = pd.read_csv(ROOT / "final" / "counties.csv", dtype={"fips": str}).set_index("fips")
    prop = pd.read_csv(RES / "round11_explain_eal_by_county.csv", dtype={"fips": str}).set_index("fips")
    crop_ = pd.read_csv(RES / "round11_crop_eal_by_county.csv", dtype={"fips": str}).set_index("fips")
    tab = pd.read_csv(RES / "round12_eal_by_county.csv", dtype={"fips": str}).set_index("fips")
    t = pd.DataFrame({"prop_glm": prop.property_eal_usd, "prop_wind_glm": prop.property_wind_eal_usd, "rec_prop": prop.recorded_eal_usd_that_year,
                      "rec_wind": prop.recorded_wind_eal_usd_that_year, "crop_glm": crop_.crop_eal_usd, "rec_crop": crop_.best_eal_usd,
                      "prop_table": tab.property_eal_usd, "crop_table": tab.crop_eal_usd}).reindex(cty.index).fillna(0)
    t["fema_bldg"], t["fema_ag"] = cty.fema_bldg, cty.fema_ag
    dens = c0.density_per_sqmi.reindex(cty.index)
    region = cty.region.where(cty.state != "GA", "Georgia").replace({"Southeast Atlantic: GA-SC-NC": "Carolinas: SC-NC"})
    groupings = {"population quintile": pd.qcut(cty.population.rank(method="first"), 5, labels=["Q1 smallest", "Q2", "Q3", "Q4", "Q5 largest"]).astype(str),
                 "density (people / sq mi)": pd.cut(dens, [-1, 25, 100, 500, 1e9], labels=["<25", "25-100", "100-500", "500+"]).astype(str),
                 "coastal x size": np.where(cty.coastal == 1, "coastal ", "inland ") + np.where(cty.population < 5e4, "<50k", "50k+"),
                 "region (Georgia split out)": region,
                 "state (top 10 by FEMA hurricane EAL)": cty.state.where(cty.state.isin(t.groupby(cty.state).fema_bldg.sum().nlargest(10).index), "other")}
    rows = []
    for gname, lab in groupings.items():
        for g, ix in pd.Series(cty.index, index=cty.index).groupby(np.asarray(lab)):
            x = t.loc[ix.index].sum()
            rows.append({"grouping": gname, "group": g, "counties": len(ix),
                         "property GLM / FEMA": x.prop_glm / x.fema_bldg, "property wind GLM / FEMA": x.prop_wind_glm / x.fema_bldg,
                         "property table / FEMA": x.prop_table / x.fema_bldg, "recorded wind / FEMA": x.rec_wind / x.fema_bldg,
                         "crop GLM / FEMA": x.crop_glm / x.fema_ag if x.fema_ag else np.nan,
                         "crop table / FEMA": x.crop_table / x.fema_ag if x.fema_ag else np.nan,
                         "recorded crop / FEMA": x.rec_crop / x.fema_ag if x.fema_ag else np.nan,
                         "FEMA ag $M/yr": x.fema_ag / 1e6, "FEMA bldg $M/yr": x.fema_bldg / 1e6})
    out = pd.DataFrame(rows)
    out.round(3).to_csv(RES / "round14_groups.csv", index=False)
    pd.set_option("display.width", 260); pd.set_option("display.max_colwidth", 30)
    print(out.drop(columns=["FEMA bldg $M/yr"]).round(2).to_string(index=False))


def chart(argv):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    C1, C2, C3, C4, C5 = "#257de0", "#f47230", "#00b894", "#6a4ce2", "#9c9c9c"
    INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    def style(ax, title, ylabel=None, log=False, ref=1):
        if ref is not None: ax.axhline(ref, color=INK2, lw=1, ls="--", zorder=1)
        if log:
            ax.set_yscale("log"); ax.set_yticks([0.1, 0.25, 0.5, 1, 2, 4]); ax.set_yticklabels(["0.1x", "0.25x", "0.5x", "1x", "2x", "4x"])
        ax.set_title(title, loc="left", fontsize=11, color=INK); ax.grid(color=GRID); ax.set_axisbelow(True)
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"): ax.spines[sp].set_color(GRID)
        ax.tick_params(colors=INK2, labelsize=9)
        if ylabel: ax.set_ylabel(ylabel, color=INK2, fontsize=9)
    x = np.arange(len(POP_LAB))
    # 1. crop definitions
    ax = axes[0, 0]; d = pd.read_csv(RES / "round14_crop_defs.csv"); d = d[d.exposure.str.startswith("farm + timber")]
    for (lab, g), col in zip(d.groupby("label", sort=False), (C1, C4, C5, C2, C3)):
        ax.plot(x, [g[f"EAL/FEMA {l}"].iloc[0] for l in POP_LAB], marker="o", lw=2, color=col, label=lab.replace(" [current]", " (current)"))
    ax.set_xticks(x); ax.set_xticklabels(POP_LAB); ax.legend(frameon=False, fontsize=8)
    style(ax, "1. Crop EAL / FEMA by crop label (county population)", "crop GLM EAL / FEMA agriculture EAL", log=True)
    # 2. wind only
    ax = axes[0, 1]; w = pd.read_csv(RES / "round14_wind_only.csv")
    for (i, r), col in zip(w.iterrows(), (C2, C1, C5, C3)):
        ax.plot(x, [r[f"EAL/FEMA {l}"] for l in POP_LAB], marker="o", lw=2, color=col, label=r.model.replace(" [current]", " (current)"))
    ax.plot(x, [w.iloc[1][f"recorded/FEMA {l}"] for l in POP_LAB], marker="s", lw=1.5, ls=":", color=INK2, label="recorded wind damage")
    ax.set_xticks(x); ax.set_xticklabels(POP_LAB); ax.legend(frameon=False, fontsize=8)
    style(ax, "2. Property EAL / FEMA: total vs wind-only (FEMA's scope)", "EAL / FEMA building EAL", log=True)
    # 3. beta
    ax = axes[0, 2]; b = pd.read_csv(RES / "round14_beta.csv")
    for cat, col in (("property", C1), ("crop", C2)):
        g = b[b.category == cat]
        ax.plot(g.beta, g["bias <10k"], marker="o", lw=2, color=col, label=f"{cat}: held-out bias, counties <10k")
        ax.plot(g.beta, g["EAL/FEMA <10k"], marker="D", lw=2, ls="--", color=col, label=f"{cat}: EAL / FEMA, counties <10k")
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1]); ax.set_xlabel("within-storm weight power (beta); current 0.5", color=INK2, fontsize=9)
    ax.legend(frameon=False, fontsize=8); style(ax, "3. Small counties vs weighting (beta)", "ratio", log=True)
    # 4. wind cap
    ax = axes[1, 0]; c = pd.read_csv(RES / "round14_cap_cuts.csv"); g = c[c.test == "wind cap"]
    caps = g.setting.str.replace(" m/s", "").astype(int)
    ax.plot(caps, g["bias Cat 3+"], marker="o", lw=2, color=C1, label="Cat 3+ bias")
    ax.plot(caps, g["bias"], marker="o", lw=2, color=C2, label="total bias")
    ax.plot(caps, g["D2"], marker="o", lw=2, color=C3, label="D\u00b2")
    ax.plot(caps, g["bias TD / TS"], marker="o", lw=1.5, color=C5, label="tropical-storm bias")
    ax.set_xticks(caps); ax.set_xlabel("wind cap (m/s); current 55", color=INK2, fontsize=9); ax.legend(frameon=False, fontsize=8)
    style(ax, "4a. Property GLM vs wind cap", "score"); ax.set_ylim(0.6, 1.1)
    # 4b. category cuts
    ax = axes[1, 1]; g = c[c.test.str.startswith("category cuts")]
    labels_ = g.setting.unique(); xi = np.arange(len(labels_))
    for (t, gg), mk in zip(g.groupby("test"), ("o", "s")):
        for tier, col in (("bias TD / TS", C5), ("bias Cat 1-2", C2), ("bias Cat 3+", C1)):
            ax.plot(xi, gg[tier], marker=mk, lw=2 if "GLM" in t else 1.5, ls="-" if "GLM" in t else ":", color=col,
                    label=f"{'GLM' if 'GLM' in t else 'table'}: {tier.replace('bias ', '')}")
    ax.set_xticks(xi); ax.set_xticklabels([l + " (current)" if l.startswith("33") else l for l in labels_]); ax.legend(frameon=False, fontsize=7.5, ncol=2)
    style(ax, "4b. Storm-category cut points (TS / Cat 1-2 / Cat 3+)", "bias by storm category"); ax.set_ylim(0.6, 1.8)
    # 5. groupings
    ax = axes[1, 2]; gr = pd.read_csv(RES / "round14_groups.csv"); gr = gr[gr.grouping == "region (Georgia split out)"].sort_values("crop GLM / FEMA")
    yi = np.arange(len(gr))
    ax.barh(yi - 0.2, gr["crop GLM / FEMA"], height=0.38, color=C2, label="crop GLM / FEMA")
    ax.barh(yi + 0.2, gr["property wind GLM / FEMA"], height=0.38, color=C1, label="property (wind) GLM / FEMA")
    ax.set_xscale("log"); ax.axvline(1, color=INK2, lw=1, ls="--"); ax.set_yticks(yi); ax.set_yticklabels(gr.group, fontsize=8.5)
    ax.set_xticks([0.05, 0.25, 1, 4]); ax.set_xticklabels(["0.05x", "0.25x", "1x", "4x"])
    ax.legend(frameon=False, fontsize=8, loc="lower right"); style(ax, "5. Region, Georgia split from the Carolinas", ref=None)
    fig.suptitle("Round 14: do the findings survive other definitions and settings?", fontsize=13, color=INK, x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(RES / "round14_robustness.png", dpi=130); print("saved results/round14_robustness.png")


if __name__ == "__main__":
    {"crop": crop, "wind": wind, "beta": beta, "cap": cap, "groups": groups, "chart": chart}[sys.argv[1]](sys.argv[2:])
