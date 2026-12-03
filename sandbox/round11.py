"""Round 11: rural / crop focus (2026-11-27).

    python3 sandbox/round11.py diag     # step 1: where is held-out bias, by rurality and farm share? vs FEMA?
    python3 sandbox/round11.py fema [--thr 17.5] [--radius 196] [--levels county,surround,region,nation]
                                    [--target prop|wind]      # step 2: FEMA-style model, held out + EAL file
    python3 sandbox/round11.py sweep [--thrs 15,17.5,20,25,33] # step 2: threshold sensitivity (held-out bias, EAL)
    python3 sandbox/round11.py factors  # step 4: FEMA's EAL split into exposure x hits/yr x loss per hit, vs ours
    python3 sandbox/round11.py chart    # results/round11_summary.png (FEMA vs ours: held out by size and tier; crop EAL)
    python3 sandbox/round11.py basis    # step 3: data basis - loss ratio by county size at the same storm and wind
    python3 sandbox/round11.py weights [sec]   # step 3: Y4 with softer within-storm weights / county-size input

Step 1 uses cached held-out predictions from round 10 (no refitting): Y4 and the 4-model ensemble, averaged over
the 3 fold repeats, property, scored on RECORDED damage. Groups are county-level:
  county population (2024): <10k, 10-50k, 50-250k, 250k+ (preferred: density is distorted by marsh/water area,
    e.g. St. Bernard and Plaquemines LA count as "<25 per sq mi")
  rurality: population density (people / sq mi, final/counties.csv): <25, 25-100, 100-500, 500+
  farm share: farm + timber value / building value (that year's), county mean, quartiles
  coastal vs inland
Storm bootstrap (1,000 draws of whole storms) gives 95% intervals on the bias ratio within each group.
Also: share of training weight each group gets under the storm-equal exposure weights, and FEMA NRI vs
recorded EAL by group (property: NOAA records; crop: NOAA crop records and USDA RMA hurricane-coded indemnity).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
R10 = HERE / "data" / "round10"
RES = HERE / "results"
YEARS, N_BOOT, SEED = 25, 1000, 42
ENS = ["L_LightGBMTweediep12leaves7minrows100inputsraw", "X_XGBoostTweediep13depth3mcw10",
       "H_HybridXGBoostdepth2trees500mcw50", "S_TreetwopartLightGBMsizeleaves15minrows100bytypeavg"]
POP_LAB = ["<10k", "10-50k", "50-250k", "250k+"]
DENS_BINS, DENS_LAB = [-1, 25, 100, 500, 1e9], ["<25", "25-100", "100-500", "500+"]


def load():
    df = pd.read_csv(HERE / "data" / "hurricane_model_dataset.csv", dtype={"fips": str})
    cty = pd.read_csv(ROOT / "final" / "counties.csv", dtype={"fips": str})
    return df, cty


def heldout(name):
    return np.mean([np.load(R10 / f"{name}_r{r}.npy") for r in range(3)], axis=0)


def county_groups(df, cty):
    g = cty[["fips", "density_per_sqmi", "coastal", "population"]].copy()
    g["pop"] = pd.cut(g.population, [-1, 1e4, 5e4, 2.5e5, 1e9], labels=POP_LAB).astype(str)
    g["rural"] = pd.cut(g.density_per_sqmi, DENS_BINS, labels=DENS_LAB).astype(str)
    fs = df.assign(fs=df.farm_timber_value / df.bldg_value).groupby("fips").fs.mean()
    g["farm_share"] = g.fips.map(fs)
    q = g.farm_share.quantile([.25, .5, .75]).to_numpy()
    g["farm"] = pd.cut(g.farm_share, [-1, *q, 1e9], labels=["Q1 low", "Q2", "Q3", "Q4 high"]).astype(str)
    g["coast"] = np.where(g.coastal.astype(str).str.lower().isin(["true", "1", "1.0"]), "coastal", "inland")
    return g


def boot_bias(sid, grp, pred, rec, labels, rng):
    """Bias ratio pred/rec per group, point + 95% storm-bootstrap interval."""
    s_codes, storms = pd.factorize(sid)
    out = {}
    W = rng.multinomial(len(storms), np.ones(len(storms)) / len(storms), size=N_BOOT)
    for lab in labels:
        m = grp == lab
        P = np.bincount(s_codes[m], weights=pred[m], minlength=len(storms))
        R = np.bincount(s_codes[m], weights=rec[m], minlength=len(storms))
        bp, br = W @ P, W @ R
        b = bp[br > 0] / br[br > 0]
        out[lab] = (P.sum() / R.sum(), *np.percentile(b, [2.5, 97.5]))
    return out


def diag():
    df, cty = load()
    g = county_groups(df, cty)
    df = df.merge(g[["fips", "pop", "rural", "farm", "coast"]], on="fips", how="left")
    rec = df.prop_usd.to_numpy(float)
    preds = {"Y4": heldout("B_Y4round8best"), "Ensemble": np.mean([heldout(n) for n in ENS], axis=0)}
    rng = np.random.default_rng(SEED)
    rows = []
    for dim, labels in [("pop", POP_LAB), ("rural", DENS_LAB), ("farm", ["Q1 low", "Q2", "Q3", "Q4 high"]), ("coast", ["coastal", "inland"])]:
        grp = df[dim].to_numpy()
        # training weight share: row weight = exposure / storm exposure (each storm sums to 1), as in rounds 8-10
        w = df.bldg_value / df.groupby("storm_id").bldg_value.transform("sum")
        for lab in labels:
            m = grp == lab
            rows.append({"dim": dim, "group": lab, "counties": df.loc[m, "fips"].nunique(), "pairs": int(m.sum()),
                         "damaged_pairs_share": (rec[m] > 0).sum() / (rec > 0).sum(),
                         "recorded_usd_share": rec[m].sum() / rec.sum(),
                         "train_weight_share": w[m].sum() / w.sum(),
                         "rec_eal_musd": rec[m].sum() / YEARS / 1e6})
        for mod, p in preds.items():
            for lab, (pt, lo, hi) in boot_bias(df.storm_id, grp, p, rec, labels, rng).items():
                r = next(x for x in rows if x["dim"] == dim and x["group"] == lab)
                r[f"bias_{mod}"], r[f"bias_{mod}_lo"], r[f"bias_{mod}_hi"] = pt, lo, hi
    out = pd.DataFrame(rows)

    # FEMA vs records by group (county level, all counties in counties.csv)
    cpi = pd.read_csv(ROOT / "source" / "cpi_monthly.csv", parse_dates=["observation_date"])
    cpi = cpi.groupby(cpi.observation_date.dt.year).CPIAUCSL.mean()
    rma = pd.read_csv(ROOT / "analysis" / "cache" / "rma_indemnities_2000_2024.csv.gz",
                      dtype={"state_code": str, "county_code": str}, low_memory=False)
    rma = rma[rma.cause.isin(["Hurricane/Tropical Depression", "Hurricane", "Tropical Depression", "Tropical Storm"])]
    rma = rma.assign(fips=rma.state_code.str.zfill(2) + rma.county_code.str.zfill(3),
                     usd=rma.indemnity * cpi[2023] / rma.commodity_year.map(cpi))
    c = g.merge(cty[["fips", "nri_hrcn_eal_bldg_usd2023", "nri_hrcn_eal_ag_usd2023"]], on="fips")
    c["rec_prop"] = c.fips.map(df.groupby("fips").prop_usd.sum() / YEARS).fillna(0)
    c["ens_prop"] = c.fips.map(pd.Series(preds["Ensemble"], index=df.index).groupby(df.fips).sum() / YEARS).fillna(0)
    c["rec_crop_noaa"] = c.fips.map(df.groupby("fips").crop_usd.sum() / YEARS).fillna(0)
    c["rma_crop"] = c.fips.map(rma.groupby("fips").usd.sum() / YEARS).fillna(0)
    fem = []
    for dim in ["pop", "rural", "farm", "coast"]:
        for lab, s in c.groupby(dim):
            if lab == "nan":
                continue
            fem.append({"dim": dim, "group": lab, "counties": len(s),
                        "fema_prop_musd": s.nri_hrcn_eal_bldg_usd2023.sum() / 1e6, "rec_prop_musd": s.rec_prop.sum() / 1e6,
                        "ens_prop_musd": s.ens_prop.sum() / 1e6,
                        "fema_crop_musd": s.nri_hrcn_eal_ag_usd2023.sum() / 1e6, "noaa_crop_musd": s.rec_crop_noaa.sum() / 1e6,
                        "rma_crop_musd": s.rma_crop.sum() / 1e6})
    fem = pd.DataFrame(fem)
    fem["fema_over_rec_prop"] = fem.fema_prop_musd / fem.rec_prop_musd
    fem["fema_over_noaa_crop"] = fem.fema_crop_musd / fem.noaa_crop_musd
    fem["fema_over_rma_crop"] = fem.fema_crop_musd / fem.rma_crop_musd
    out.round(4).to_csv(RES / "round11_diag_bias.csv", index=False)
    fem.round(3).to_csv(RES / "round11_diag_fema.csv", index=False)
    pd.set_option("display.width", 250)
    cols = ["dim", "group", "counties", "damaged_pairs_share", "recorded_usd_share", "train_weight_share",
            "bias_Y4", "bias_Y4_lo", "bias_Y4_hi", "bias_Ensemble", "bias_Ensemble_lo", "bias_Ensemble_hi"]
    print(out[cols].round(3).to_string(index=False))
    print(fem.round(2).to_string(index=False))


# ======================================================================= step 2: FEMA-style model
# EAL = exposure x hits per year x historic loss ratio (HLR). HLR = average of loss / exposure over every hit
# (hits with no recorded loss count as 0), blended county -> surrounding counties -> region -> nation with
# Buhlmann-Straub credibility (weight = n / (n + k), k = within-unit variance / between-unit variance), the
# standard actuarial form of the NRI's Bayesian credibility step. A "hit" = wind at the county >= thr.
# The HLR ignores how strong the storm was at the county: that is the method being tested.
FEMA_DEFAULT = {"thr": 17.5, "radius": 196.0, "levels": "county,surround,region,nation", "target": "prop",
                "kcounty": -1.0}   # kcounty < 0: estimate k at county level from the data; >= 0: fix it (Z = n/(n+k))
TARGETS = {"prop": ("prop_usd_imp", "prop_usd"), "wind": ("prop_wind_usd_imp", "prop_wind_usd")}


def parse_cfg(argv):
    cfg = dict(FEMA_DEFAULT)
    for i, a in enumerate(argv):
        if a.startswith("--") and a[2:] in cfg:
            cfg[a[2:]] = type(FEMA_DEFAULT[a[2:]])(argv[i + 1])
    return cfg


def cfg_tag(cfg):
    lv = "".join(x[0] for x in cfg["levels"].split(","))
    kc = "" if cfg.get("kcounty", -1) < 0 else f"_k{cfg['kcounty']:g}"
    return f"thr{cfg['thr']:g}_r{cfg['radius']:g}_{lv}{kc}_{cfg['target']}"


def fema_prep():
    df, cty = load()
    reg = pd.read_csv(RES / "best_vs_fema_counties.csv", dtype={"fips": str}).set_index("fips").region
    codes, counties = pd.factorize(df.fips)
    c = cty.set_index("fips").reindex(counties)
    lat, lon = np.radians(c.pop_lat.to_numpy()), np.radians(c.pop_lon.to_numpy())
    d = 6371 * 2 * np.arcsin(np.sqrt(np.sin((lat[:, None] - lat) / 2) ** 2
                                     + np.cos(lat[:, None]) * np.cos(lat) * np.sin((lon[:, None] - lon) / 2) ** 2))
    rcodes, regions = pd.factorize(reg.reindex(counties).fillna("other"))
    return {"df": df, "cty": c, "c": codes, "nc": len(counties), "counties": counties, "dist": d,
            "r": rcodes, "nr": len(regions)}


def buhlmann(n, s1, s2):
    """Unit means and credibility weights Z = n / (n + k) (Buhlmann-Straub, method of moments)."""
    m = np.divide(s1, n, out=np.zeros_like(s1), where=n > 0)
    ok = n >= 2
    epv = np.sum((s2 - s1 ** 2 / np.maximum(n, 1))[ok]) / max(np.sum(n[ok] - 1), 1)
    N, mu = n.sum(), s1.sum() / n.sum()
    vhm = (np.sum(n * (m - mu) ** 2) - (np.sum(n > 0) - 1) * epv) / (N - np.sum(n ** 2) / N)
    z = n / (n + epv / vhm) if vhm > 0 else np.zeros_like(n)
    return m, z, (epv / vhm if vhm > 0 else np.inf)


def fema_hlr(P, fit, cfg, train_col):
    """Blended HLR per county, learned from the hits among the `fit` rows."""
    df, c = P["df"], P["c"]
    hit = fit & (df.wind_ms.to_numpy() >= cfg["thr"]) & (df.bldg_value.to_numpy() > 0)
    lr = np.where(hit, df[train_col].to_numpy(float) / np.maximum(df.bldg_value.to_numpy(float), 1), 0)
    n = np.bincount(c[hit], minlength=P["nc"]).astype(float)
    s1 = np.bincount(c[hit], weights=lr[hit], minlength=P["nc"])
    s2 = np.bincount(c[hit], weights=lr[hit] ** 2, minlength=P["nc"])
    lv = cfg["levels"].split(",")
    est = np.full(P["nc"], s1.sum() / n.sum())                                   # nation
    info = {"nation_hlr": est[0]}
    if "region" in lv:
        nr, s1r, s2r = (np.bincount(P["r"], weights=x, minlength=P["nr"]) for x in (n, s1, s2))
        m, z, k = buhlmann(nr, s1r, s2r)
        est = (z * m + (1 - z) * est[0])[P["r"]]; info["k_region"] = k
    if "surround" in lv:
        A = (P["dist"] <= cfg["radius"]).astype(float)
        m, z, k = buhlmann(A @ n, A @ s1, A @ s2)
        est = z * m + (1 - z) * est; info["k_surround"] = k
    if "county" in lv:
        m, z, k = buhlmann(n, s1, s2)
        if cfg.get("kcounty", -1) >= 0:
            k = cfg["kcounty"]; z = n / (n + k) if k > 0 else (n > 0).astype(float)
        if lv == ["county", "nation"] or lv == ["county"]:                       # no blending: raw county mean
            z = (n > 0).astype(float)
        est = z * m + (1 - z) * est; info["k_county"] = k
        info["county_weight_median_hit_counties"] = float(np.median(z[n > 0]))
    return est, n, info


def fema_heldout(P, cfg, hlr_override=None):
    df, c = P["df"], P["c"]
    train_col, _ = TARGETS[cfg["target"]]
    e = df.bldg_value.to_numpy(float)
    hit = df.wind_ms.to_numpy() >= cfg["thr"]
    pred = np.zeros(len(df))
    for r in range(3):
        fold = df[f"fold_all_r{r}"].to_numpy()
        for k in range(5):
            held, fit = fold == k, fold != k
            h = hlr_override if hlr_override is not None else fema_hlr(P, fit, cfg, train_col)[0]
            pred[held] += (h[c] * e * hit)[held] / 3
    return pred


def score_all(df, pred, rec, labels_grp, rng):
    """Same metrics as rounds 9-10 (recorded column swapped in), all pairs, + small-county bias."""
    from round9 import make_c, metrics
    d = df.assign(prop_usd=rec)
    out = {}
    for s, m in {"all": np.ones(len(d), bool), "range": (d.min_dist_km <= 300).to_numpy()}.items():
        C = make_c(d, m)
        with np.errstate(all="ignore"):
            pt = metrics(C, pred[m], np.ones(C["ns"]))
        out.update({f"{k}_{s}": v for k, v in pt.items()})
    from round8 import row_dev
    e = df.bldg_value.to_numpy(float)
    h = df.wind_ms.to_numpy() >= 17.5   # common scoring set: pairs with tropical-storm wind, null = national ratio
    null = rec[h].sum() / e[h].sum() * e[h]
    out["d2_hits17.5"] = 1 - row_dev(rec[h] / 1e6, pred[h] / 1e6).sum() / row_dev(rec[h] / 1e6, null / 1e6).sum()
    st = pd.DataFrame({"s": df.storm_id, "p": pred, "r": rec}).groupby("s").sum()
    st = st[st.r > 1e7]; lr = np.log(np.maximum(st.p, 1) / st.r)
    out["storm_median_ratio"], out["storm_sd_log_ratio"] = np.exp(np.median(lr)), lr.std()
    for lab, (pt, lo, hi) in boot_bias(df.storm_id, labels_grp, pred, rec, POP_LAB, rng).items():
        out[f"bias_pop{lab}"], out[f"bias_pop{lab}_lo"], out[f"bias_pop{lab}_hi"] = pt, lo, hi
    return out


def fema_eal(P, cfg, hlr=None):
    """County EAL from ALL storms (2024 exposure): HLR x building value 2024 x hits per year."""
    df, c = P["df"], P["c"]
    train_col, rec_col = TARGETS[cfg["target"]]
    if hlr is None:
        hlr, _, _ = fema_hlr(P, np.ones(len(df), bool), cfg, train_col)
    hit = (df.wind_ms.to_numpy() >= cfg["thr"])
    hits = np.bincount(c[hit], minlength=P["nc"])
    e24 = df.groupby("fips").bldg_value_2024.first().reindex(P["counties"]).to_numpy(float)
    out = pd.DataFrame({"fips": P["counties"], "hits": hits, "hits_per_year": hits / YEARS, "hlr": hlr,
                        "bldg_value_2024": e24, "eal_usd": hlr * e24 * hits / YEARS,
                        "recorded_eal_usd": np.bincount(c, weights=df[rec_col].to_numpy(float), minlength=P["nc"]) / YEARS})
    return out


def fema(argv):
    cfg = parse_cfg(argv)
    P = fema_prep()
    df = P["df"]
    _, rec_col = TARGETS[cfg["target"]]
    rec = df[rec_col].to_numpy(float)
    pop = df.fips.map(P["cty"].population).to_numpy()
    grp = pd.cut(pop, [-1, 1e4, 5e4, 2.5e5, 1e9], labels=POP_LAB).astype(str)
    hit = df.wind_ms.to_numpy() >= cfg["thr"]
    print(f"config {cfg_tag(cfg)}: hits {hit.sum():,} pairs; recorded $ outside hits {rec[~hit].sum() / rec.sum():.1%}, "
          f"damaged pairs outside hits {((rec > 0) & ~hit).sum() / (rec > 0).sum():.1%}")
    variants = {"FEMA-style: county mean only": dict(cfg, levels="county,nation"),
                "FEMA-style: blended": cfg}
    preds = {n: fema_heldout(P, v) for n, v in variants.items()}
    nri = P["cty"].nri_hrcn_hlr_bldg.fillna(0).to_numpy()
    preds["FEMA published HLR x our hits (not held out)"] = fema_heldout(P, cfg, hlr_override=nri)
    if cfg["target"] == "prop":
        preds["Our ensemble (round 10)"] = np.mean([heldout(n) for n in ENS], axis=0)
        preds["Y4 (round 8)"] = heldout("B_Y4round8best")
    rng = np.random.default_rng(SEED)
    rows = [{"model": n, **score_all(df, p, rec, grp, rng)} for n, p in preds.items()]
    out = pd.DataFrame(rows)
    tag = cfg_tag(cfg)
    out.round(4).to_csv(RES / f"round11_fema_style_{tag}.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 48)
    cols = ["model", "d2_hits17.5", "storm_median_ratio", "storm_sd_log_ratio", "mae_eal_all", "gini_all", "bias_all", "bias_ts_all", "bias_c12_all", "bias_c3_all"]
    print(out[cols].round(3).to_string(index=False))
    pc = ["model"] + [f"bias_pop{l}{s}" for l in POP_LAB for s in ("", "_lo", "_hi")]
    print(out[pc].round(2).to_string(index=False))
    hlr, n, info = fema_hlr(P, np.ones(len(df), bool), cfg, TARGETS[cfg["target"]][0])
    print("credibility (all storms):", {k: round(v, 4) if isinstance(v, float) else v for k, v in info.items()})
    eal = fema_eal(P, cfg, hlr)
    eal.round(6).to_csv(RES / f"round11_fema_style_eal_{tag}.csv", index=False)
    print(f"FEMA-style EAL (2024 exposure): ${eal.eal_usd.sum() / 1e9:.2f}B/yr; recorded (that year's exposure) "
          f"${eal.recorded_eal_usd.sum() / 1e9:.2f}B/yr")


def sweep(argv):
    thrs = [15, 17.5, 20, 25, 33]
    if "--thrs" in argv:
        thrs = [float(x) for x in argv[argv.index("--thrs") + 1].split(",")]
    P = fema_prep(); df = P["df"]
    pop = df.fips.map(P["cty"].population).to_numpy()
    small = pop < 1e4
    rows = []
    for t in thrs:
        cfg = dict(parse_cfg(argv), thr=t)
        rec = df[TARGETS[cfg["target"]][1]].to_numpy(float)
        p = fema_heldout(P, cfg)
        eal = fema_eal(P, cfg)
        se = eal.fips.map(P["cty"].population) < 1e4
        rows.append({"thr_ms": t, "hit_pairs": int((df.wind_ms >= t).sum()),
                     "rec_usd_outside_hits": rec[df.wind_ms < t].sum() / rec.sum(),
                     "heldout_bias": p.sum() / rec.sum(), "heldout_bias_pop<10k": p[small].sum() / rec[small].sum(),
                     "eal_busd": eal.eal_usd.sum() / 1e9, "eal_pop<10k_musd": eal.eal_usd[se].sum() / 1e6})
    out = pd.DataFrame(rows)
    out.round(4).to_csv(RES / f"round11_fema_style_sweep_{parse_cfg(argv)['target']}.csv", index=False)
    print(out.round(3).to_string(index=False))


# ======================================================================= step 3: small-county fix
# Data basis (basis): within the same storm and wind band, small counties record a higher loss ratio, but the
# size step of Y4 weights each damaged county by its exposure (within a storm) and has no county-size input,
# so its curve is set by large counties. Pre-registered fixes (no tuning on test storms):
#   W  within-storm weight exposure^beta / sum(exposure^beta), beta = 0.5 (primary), 0 (sensitivity)
#   C  add log population (that year) to the size GLM and the wind/surge/rain GLMs
SIZE_GROUPS = [-1, 1e4, 5e4, 2.5e5, 1e9]


def basis():
    df, cty = load()
    df["pg"] = pd.cut(df.population, SIZE_GROUPS, labels=POP_LAB)
    df["wb"] = pd.cut(df.wind_ms, [0, 17.5, 25, 33, 43, 99], labels=["<17.5", "17.5-25", "25-33", "33-43", "43+"])
    g = df.groupby(["wb", "pg"], observed=True)
    t = pd.DataFrame({"pairs": g.size(), "storms": g.storm_id.nunique(),
                      "p_any_record": g.prop_usd.apply(lambda x: (x > 0).mean()),
                      "loss_ratio_bp": g.prop_usd.sum() / g.bldg_value.sum() * 1e4}).reset_index()
    t.round(4).to_csv(RES / "round11_basis_by_wind_size.csv", index=False)
    d = df[df.wind_ms >= 17.5].assign(small=lambda x: x.population < 5e4)
    s = d.groupby(["storm_id", "wb", "small"], observed=True).agg(L=("prop_usd", "sum"), E=("bldg_value", "sum"),
                                                                  P=("prop_usd", lambda x: (x > 0).mean())).unstack("small").dropna()
    s = s[(s[("L", True)] > 0) & (s[("L", False)] > 0)]
    r = np.log((s[("L", True)] / s[("E", True)]) / (s[("L", False)] / s[("E", False)])).to_numpy()
    rng = np.random.default_rng(SEED)
    ci = np.exp(np.percentile([np.median(rng.choice(r, len(r))) for _ in range(N_BOOT)], [2.5, 97.5]))
    print(t.pivot(index="wb", columns="pg", values=["p_any_record", "loss_ratio_bp"]).round(2).to_string())
    print(f"same storm & wind band, counties <50k vs >=50k: {len(r)} cells, median loss-ratio multiple "
          f"{np.exp(np.median(r)):.2f} (95% {ci[0]:.2f}-{ci[1]:.2f}), small higher in {np.mean(r > 0):.0%} of cells")


def y4_variant(beta=1.0, extra=()):
    from lib import capped, fit_gamma, two_part
    from round8 import LAT, design, ratio_of
    from round10 import xgb_chance

    def size_glm_b(df, fit, feats):
        y = ratio_of(df, "prop_usd_imp"); pos = fit & (y > 0)
        e = df.bldg_value.to_numpy(float)[pos] ** beta
        w = e / pd.Series(e).groupby(df.storm_id.to_numpy()[pos]).transform("sum").to_numpy()
        X1 = design(df, fit, feats)
        b = fit_gamma(X1[pos], y[pos], w, np.r_[0.0, np.ones(len(feats))])
        return np.exp(np.clip(X1 @ b, -40, 10))

    def f(df, fit):
        a = np.minimum(xgb_chance(df, fit) * size_glm_b(df, fit, LAT + list(extra)), 1.0)
        ft = capped() + list(extra)
        bt = two_part(df, fit, "prop_wind_usd_imp", features=ft, beta=beta) \
            + two_part(df, fit, "prop_surge_usd", features=ft, rows=(df.coastal == 1).to_numpy(), beta=beta) \
            + two_part(df, fit, "prop_rain_usd", features=ft, beta=beta)
        return np.minimum((a + bt) / 2, 1.0)
    return f


WVARIANTS = {"Y4 refit (beta 1)": y4_variant(1.0),
             "W: beta 0.5": y4_variant(0.5),
             "C: + log population": y4_variant(1.0, ["log_pop"]),
             "W+C: beta 0.5 + log population": y4_variant(0.5, ["log_pop"]),
             "W0: beta 0 (sensitivity)": y4_variant(0.0),
             "W0+C: beta 0 + log population (sensitivity)": y4_variant(0.0, ["log_pop"])}


def wslug(name):
    return "W_" + "".join(ch for ch in name if ch.isalnum())[:50]


def paired(df, preds, base, rng):
    """Paired storm bootstrap vs `base`: D2 (all pairs) and bias of counties <10k and <50k."""
    from round9 import make_c
    from round8 import row_dev
    C = make_c(df, np.ones(len(df), bool))
    s, ns = C["s"], C["ns"]
    W = rng.multinomial(ns, np.ones(ns) / ns, size=N_BOOT)
    pop = df.population.to_numpy()
    rec = df.prop_usd.to_numpy(float)
    dn = np.bincount(s, weights=C["dev_null"], minlength=ns)
    def stats(p):
        dm = np.bincount(s, weights=row_dev(C["y"], p / 1e6), minlength=ns)
        o = {"d2": 1 - (W @ dm) / (W @ dn)}
        for lab, m in (("<10k", pop < 1e4), ("<50k", pop < 5e4), ("50k+", pop >= 5e4)):
            o[f"bias{lab}"] = (W @ np.bincount(s[m], weights=p[m], minlength=ns)) / (W @ np.bincount(s[m], weights=rec[m], minlength=ns))
        return o
    b = stats(preds[base]); rows = []
    for n, p in preds.items():
        st = stats(p)
        r = {"model": n}
        for k in st:
            d = st[k] - b[k] if k == "d2" else np.log(st[k] / b[k])
            r[f"{k}_vs_{base[:2]}_lo"], r[f"{k}_vs_{base[:2]}_hi"] = np.percentile(d, [2.5, 97.5])
        rows.append(r)
    return pd.DataFrame(rows)


def weights(argv):
    import time
    budget = float(argv[0]) if argv else 150
    df, _ = load()
    df["log_pop"] = np.log(np.maximum(df.population, 1))
    out_dir = HERE / "data" / "round11"; out_dir.mkdir(exist_ok=True)
    t0, e = time.time(), df.bldg_value.to_numpy(float)
    preds = {}
    for name, fn in WVARIANTS.items():
        reps = []
        for r in range(3):
            f = out_dir / f"{wslug(name)}_r{r}.npy"
            if not f.exists():
                if time.time() - t0 > budget:
                    print(f"time budget used; run again (next: {name}, repeat {r})"); return
                pred, fold = np.zeros(len(df)), df[f"fold_all_r{r}"].to_numpy()
                for k in range(5):
                    held, fit = fold == k, fold != k
                    pred[held] = (fn(df, fit) * e)[held]
                np.save(f, pred); print(f"  {name} r{r}: {time.time() - t0:.0f}s", flush=True)
            reps.append(np.load(f))
        preds[name] = np.mean(reps, axis=0)
    preds["Ensemble (round 10)"] = np.mean([heldout(n) for n in ENS], axis=0)
    grp = pd.cut(df.population, SIZE_GROUPS, labels=POP_LAB).astype(str).to_numpy()
    rng = np.random.default_rng(SEED)
    sc = pd.DataFrame([{"model": n, **score_all(df, p, df.prop_usd.to_numpy(float), grp, rng)} for n, p in preds.items()])
    pr = paired(df, preds, "Y4 refit (beta 1)", np.random.default_rng(SEED))
    out = sc.merge(pr, on="model")
    out.round(4).to_csv(RES / "round11_weights.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 46)
    print(out[["model", "d2_all", "d2_range", "gini_all", "mae_eal_all", "storm_sd_log_ratio", "bias_all", "bias_ts_all",
               "bias_c12_all", "bias_c3_all"]].round(3).to_string(index=False))
    print(out[["model"] + [f"bias_pop{l}" for l in POP_LAB] + ["bias_pop<10k_lo", "bias_pop<10k_hi"]].round(2).to_string(index=False))
    print(pr.round(3).to_string(index=False))


# ======================================================================= step 4: factor comparison
def factors():
    """County EAL = exposure x hits per year x share lost per hit, FEMA (NRI v1.20, published) vs ours (final
    explainable model, round11_explain.py final), by county size. Our hits/yr = storms with county wind >= 17.5 m/s,
    2000-2024; our share lost per hit = our EAL / (exposure x hits/yr). Ratios are of group totals (EAL, exposure)
    and exposure-weighted means (hits/yr, share lost), so each group's EAL ratio = product of the three."""
    df, cty = load()
    ours = pd.read_csv(RES / "round11_explain_eal_by_county.csv", dtype={"fips": str}).set_index("fips")
    c = cty.set_index("fips")
    hits = df[df.wind_ms >= 17.5].groupby("fips").size().reindex(c.index).fillna(0) / YEARS
    t = pd.DataFrame({"pop": c.population, "fema_exp": c.nri_hrcn_exp_bldg_usd2023, "fema_freq": c.nri_hrcn_afreq.fillna(0),
                      "fema_hlr": c.nri_hrcn_hlr_bldg.fillna(0), "fema_eal": c.nri_hrcn_eal_bldg_usd2023.fillna(0),
                      "our_exp": df.groupby("fips").bldg_value_2024.first().reindex(c.index),
                      "our_freq": hits, "our_eal": ours.property_eal_usd.reindex(c.index),
                      "rec_eal": ours.recorded_eal_usd_that_year.reindex(c.index),
                      "our_wind_eal": ours.property_wind_eal_usd.reindex(c.index),
                      "rec_wind_eal": ours.recorded_wind_eal_usd_that_year.reindex(c.index)}).fillna(0)
    t["grp"] = pd.cut(t["pop"], [-1, 1e4, 5e4, 2.5e5, 1e9], labels=POP_LAB).astype(str)
    rows = []
    for lab, g in [("all", t)] + list(t.groupby("grp")):
        r = {"group": lab, "counties": len(g)}
        for who in ("fema", "our"):
            E = g[f"{who}_exp"].sum()
            F = (g[f"{who}_exp"] * g[f"{who}_freq"]).sum() / E               # exposure-weighted hits per year
            H = g[f"{who}_eal"].sum() / (E * F) if F > 0 else np.nan        # share lost per hit (implied)
            r.update({f"{who}_exposure_busd": E / 1e9, f"{who}_hits_per_yr": F, f"{who}_share_lost_per_hit_bp": H * 1e4,
                      f"{who}_eal_musd": g[f"{who}_eal"].sum() / 1e6})
        r["recorded_eal_musd"] = g.rec_eal.sum() / 1e6
        r["our_wind_eal_musd"], r["recorded_wind_eal_musd"] = g.our_wind_eal.sum() / 1e6, g.rec_wind_eal.sum() / 1e6
        r["fema_over_ours_wind"] = r["fema_eal_musd"] / r["our_wind_eal_musd"]
        r["fema_over_recorded_wind"] = r["fema_eal_musd"] / r["recorded_wind_eal_musd"]
        r["ours_wind_over_recorded_wind"] = r["our_wind_eal_musd"] / r["recorded_wind_eal_musd"]
        r["fema_over_ours_eal"] = r["fema_eal_musd"] / r["our_eal_musd"]
        r["fema_over_ours_exposure"] = r["fema_exposure_busd"] / r["our_exposure_busd"]
        r["fema_over_ours_hits"] = r["fema_hits_per_yr"] / r["our_hits_per_yr"]
        r["fema_over_ours_share_lost"] = r["fema_share_lost_per_hit_bp"] / r["our_share_lost_per_hit_bp"]
        r["fema_over_recorded"] = r["fema_eal_musd"] / r["recorded_eal_musd"]
        r["ours_over_recorded"] = r["our_eal_musd"] / r["recorded_eal_musd"]
        rows.append(r)
    out = pd.DataFrame(rows)
    out.round(4).to_csv(RES / "round11_factors_by_size.csv", index=False)
    # county level: which factor drives each county's gap (largest |log ratio|)
    with np.errstate(all="ignore"):
        lr = pd.DataFrame({"exposure": np.log(t.fema_exp / t.our_exp), "hits": np.log(t.fema_freq / t.our_freq),
                           "share_lost": np.log((t.fema_eal / (t.fema_exp * t.fema_freq)) / (t.our_eal / (t.our_exp * t.our_freq)))})
    ok = lr.replace([np.inf, -np.inf], np.nan).notna().all(axis=1) & (t.our_eal > 1e5)
    t["main_factor"] = np.where(ok.to_numpy(), lr.abs().idxmax(axis=1), "n/a (no hits or tiny EAL)")
    t[["grp", "fema_eal", "our_eal", "rec_eal", "fema_exp", "our_exp", "fema_freq", "our_freq", "fema_hlr", "main_factor"]] \
        .round(6).to_csv(RES / "round11_factors_by_county.csv")
    pd.set_option("display.width", 250)
    print(out[["group", "counties", "fema_eal_musd", "our_eal_musd", "recorded_eal_musd", "fema_over_ours_eal",
               "fema_over_ours_exposure", "fema_over_ours_hits", "fema_over_ours_share_lost", "fema_over_recorded",
               "ours_over_recorded"]].round(2).to_string(index=False))
    print(out[["group", "our_wind_eal_musd", "recorded_wind_eal_musd", "fema_over_ours_wind", "fema_over_recorded_wind",
               "ours_wind_over_recorded_wind"]].round(2).to_string(index=False))
    print(out[["group", "fema_hits_per_yr", "our_hits_per_yr", "fema_share_lost_per_hit_bp", "our_share_lost_per_hit_bp"]].round(3).to_string(index=False))
    print(pd.crosstab(t.grp, t.main_factor))


def chart():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fem = pd.read_csv(RES / "round11_fema_style_thr17.5_r196_csrn_prop.csv").set_index("model")
    exp = pd.read_csv(RES / "round11_explain.csv").set_index("model")
    crop = pd.read_csv(RES / "round11_crop_vs_fema.csv").set_index("group")
    F, O = "FEMA published HLR x our hits (not held out)", "V12 x nested tier factor"
    BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
    panels = [
        ("Property, storms held out: by county population", POP_LAB,
         [fem.loc[F, f"bias_pop{l}"] for l in POP_LAB], [exp.loc[O, f"bias_pop{l}"] for l in POP_LAB],
         "FEMA loss ratios", "Our model"),
        ("Property, storms held out: by storm tier", ["TD / TS", "Cat 1-2", "Cat 3+"],
         [fem.loc[F, k] for k in ("bias_ts_all", "bias_c12_all", "bias_c3_all")],
         [exp.loc[O, k] for k in ("bias_ts_all", "bias_c12_all", "bias_c3_all")], "FEMA loss ratios", "Our model"),
        ("Crop EAL vs recorded (NOAA or crop insurance)", POP_LAB,
         [crop.loc[l, "fema_over_best"] for l in POP_LAB], [crop.loc[l, "ours_over_best"] for l in POP_LAB],
         "FEMA agriculture EAL", "Our crop model")]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))
    for ax, (title, labs, a, b, la, lb) in zip(axes, panels):
        x = np.arange(len(labs))
        ax.axhline(1, color=INK2, lw=1, ls="--", zorder=1)
        ax.scatter(x - 0.1, a, s=70, color=BLUE, label=la, zorder=3, edgecolor="white", linewidth=2)
        ax.scatter(x + 0.1, b, s=70, color=ORANGE, label=lb, zorder=3, edgecolor="white", linewidth=2, marker="D")
        for xi, v in zip(x - 0.1, a):
            ax.annotate(f"{v:.2g}", (xi, v), xytext=(-6, 0), textcoords="offset points", ha="right", va="center", fontsize=8, color=INK2)
        for xi, v in zip(x + 0.1, b):
            ax.annotate(f"{v:.2g}", (xi, v), xytext=(6, 0), textcoords="offset points", ha="left", va="center", fontsize=8, color=INK2)
        ax.set_yscale("log"); ax.set_ylim(0.1, 30)
        ax.set_yticks([0.1, 0.3, 1, 3, 10, 30]); ax.set_yticklabels(["0.1x", "0.3x", "1x", "3x", "10x", "30x"])
        ax.set_xticks(x); ax.set_xticklabels(labs, color=INK); ax.set_xlim(-0.6, len(labs) - 0.4)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"): ax.spines[sp].set_color(GRID)
        ax.tick_params(colors=INK2, labelsize=9)
        ax.legend(frameon=False, fontsize=8, loc="upper right")
    axes[0].set_ylabel("predicted / recorded (1x = unbiased)", color=INK2, fontsize=9)
    fig.suptitle("Round 11: FEMA vs our models, each against recorded losses (1x = unbiased)", fontsize=12, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(RES / "round11_summary.png", dpi=150)
    print("saved results/round11_summary.png")


if __name__ == "__main__":
    {"diag": lambda a: diag(), "fema": fema, "sweep": sweep, "basis": lambda a: basis(), "factors": lambda a: factors(), "chart": lambda a: chart(), "weights": weights}[sys.argv[1]](sys.argv[2:])
