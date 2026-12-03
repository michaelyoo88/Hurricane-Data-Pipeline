"""Round 11, model 5: crop (and timber) hurricane damage, with an independent label (2026-11-28).

    python3 sandbox/round11_crop.py labels   # build + audit labels -> data/round11/crop_labels.csv, results/round11_crop_labels*.csv
    python3 sandbox/round11_crop.py run      # held-out crop models (nested tier factor) -> results/round11_crop.csv
    python3 sandbox/round11_crop.py final    # final crop model on all storms: coefficients, EAL, FEMA comparison

Labels (all are LOWER bounds of true crop loss, from independent systems):
  noaa   NOAA Storm Events crop damage matched to the storm (NY Fed), = `crop_usd` (FEMA's SHELDUS is built from
         the same NOAA records, so a model trained only on this inherits FEMA's data)
  rma    USDA RMA crop-insurance indemnity with cause Hurricane / Tropical Storm / Tropical Depression, 2023 $,
         county x year x month of loss, given to the storm that passed the county that month (highest county wind;
         if none that month, a storm the month before). Insured crops only; no timber.
  best   max(noaa, rma) per storm x county: the tighter lower bound (neither system double counts the other's dollars
         in a max; a sum could)
Exposure: farm + timber value that year (`farm_timber_value`, annual sales). Timber losses are a stock, so the share
lost can exceed 1 (99 pairs); share lost is capped at 10 as in the group file.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RES = HERE / "results"
OUT = HERE / "data" / "round11"
YEARS, SEED = 25, 42
POP_EDGES, POP_LAB = [-1, 1e4, 5e4, 2.5e5, 1e9], ["<10k", "10-50k", "50-250k", "250k+"]
HCAUSE = ["Hurricane/Tropical Depression", "Hurricane", "Tropical Depression", "Tropical Storm"]


def rma_monthly():
    cpi = pd.read_csv(ROOT / "source" / "cpi_monthly.csv", parse_dates=["observation_date"])
    cpi = cpi.groupby(cpi.observation_date.dt.year).CPIAUCSL.mean()
    r = pd.read_csv(ROOT / "analysis" / "cache" / "rma_indemnities_2000_2024.csv.gz",
                    dtype={"state_code": str, "county_code": str, "month_loss": str}, low_memory=False)
    r = r[r.cause.isin(HCAUSE)].copy()
    r["year"] = r.year_loss.fillna(r.commodity_year).astype(int)
    r["month"] = pd.to_numeric(r.month_loss, errors="coerce")
    r["fips"] = r.state_code.str.zfill(2) + r.county_code.str.zfill(3)
    r["usd"] = r.indemnity * cpi[2023] / r.year.map(cpi)
    return r.groupby(["fips", "year", "month"]).usd.sum().reset_index()


def build_labels():
    df = pd.read_csv(HERE / "data" / "hurricane_model_dataset.csv", dtype={"fips": str})
    sc = pd.read_csv(ROOT / "final" / "storm_county.csv", dtype={"fips": str}, usecols=["storm_id", "fips", "month"])
    df = df.merge(sc, on=["storm_id", "fips"], how="left")
    m = rma_monthly()
    keys = df[["storm_id", "fips", "year", "month", "wind_ms"]].copy()
    best = keys.sort_values("wind_ms", ascending=False).drop_duplicates(["fips", "year", "month"])
    a = m.merge(best, on=["fips", "year", "month"], how="left")
    lag = keys.assign(month=keys.month + 1).sort_values("wind_ms", ascending=False).drop_duplicates(["fips", "year", "month"])
    miss = a.storm_id.isna()
    a2 = a[miss].drop(columns=["storm_id", "wind_ms"]).merge(lag[["storm_id", "fips", "year", "month", "wind_ms"]],
                                                            on=["fips", "year", "month"], how="left")
    a = pd.concat([a[~miss], a2])
    matched = a.storm_id.notna()
    lab = a[matched].groupby(["storm_id", "fips"]).usd.sum().rename("rma_usd")
    out = df[["storm_id", "fips"]].merge(lab.reset_index(), on=["storm_id", "fips"], how="left").fillna({"rma_usd": 0})
    out["noaa_usd"] = df.crop_usd.to_numpy()
    out["best_usd"] = np.maximum(out.noaa_usd, out.rma_usd)
    out.to_csv(OUT / "crop_labels.csv", index=False)
    in_set = a.fips.isin(df.fips.unique())
    print(f"RMA hurricane-coded indemnity 2000-2024: ${m.usd.sum() / 1e9:.2f}B; matched to a storm x county pair "
          f"${a.usd[matched].sum() / 1e9:.2f}B ({a.usd[matched].sum() / m.usd.sum():.0%}); unmatched in modelled counties "
          f"${a.usd[~matched & in_set].sum() / 1e9:.2f}B")
    return out


def labels():
    lab = build_labels()
    df = pd.read_csv(HERE / "data" / "hurricane_model_dataset.csv", dtype={"fips": str})
    d = df.merge(lab, on=["storm_id", "fips"])
    d["pg"] = pd.cut(d.population, POP_EDGES, labels=POP_LAB).astype(str)
    fs = d.farm_timber_value
    rows = []
    for lab_, g in [("all", d)] + list(d.groupby("pg")):
        rows.append({"group": lab_, "farm_value_share": g.farm_timber_value.sum() / fs.sum(),
                     "noaa_musd_yr": g.noaa_usd.sum() / YEARS / 1e6, "rma_musd_yr": g.rma_usd.sum() / YEARS / 1e6,
                     "best_musd_yr": g.best_usd.sum() / YEARS / 1e6,
                     "pairs_noaa>0": int((g.noaa_usd > 0).sum()), "pairs_rma>0": int((g.rma_usd > 0).sum()),
                     "pairs_rma>0_noaa=0": int(((g.rma_usd > 0) & (g.noaa_usd == 0)).sum()),
                     "share_rma_pairs_missed_by_noaa": ((g.rma_usd > 0) & (g.noaa_usd == 0)).sum() / max((g.rma_usd > 0).sum(), 1)})
    t = pd.DataFrame(rows)
    t.round(4).to_csv(RES / "round11_crop_labels_by_size.csv", index=False)
    s = d.groupby(["storm_id", "name"]).agg(noaa=("noaa_usd", "sum"), rma=("rma_usd", "sum")).reset_index()
    s.to_csv(RES / "round11_crop_labels_by_storm.csv", index=False)
    both = s[(s.noaa > 0) & (s.rma > 0)]
    from scipy.stats import spearmanr
    print(t.round(3).to_string(index=False))
    print(f"storms with NOAA crop > 0: {(s.noaa > 0).sum()}, RMA > 0: {(s.rma > 0).sum()}, both: {len(both)}; "
          f"rank corr on both: {spearmanr(both.noaa, both.rma)[0]:.2f}")
    print(s.sort_values("rma", ascending=False).head(10).assign(noaa=lambda x: x.noaa / 1e6, rma=lambda x: x.rma / 1e6).round(1).to_string(index=False))


# ======================================================================= models
# Two-part GLM (chance x share lost), like the property model, every coefficient readable. Variants fixed in advance:
#   C0  group-file crop model: wind (cap 50), coastal x wind, distance, coastal, latitude; exposure-weighted; NOAA label
#   C1  crop inputs: + hours of strong wind, late season (Sep-Nov: harvest, open bolls, mature trees), rain proxies
#       (hours within 100 km, forward speed), forest share and crop share of farm value; cap 55; beta 0.5; NOAA label
#   C2  C1 trained on the BEST label (max of NOAA and crop insurance)
# each also x one multiplier per storm tier learned inside the training storms (nested), as for property.
CROP_A = ["wind_cap", "coastal_x_wind_cap", "log_dist_km", "coastal", "pop_lat"]
CROP_B = ["wind_cap55", "wind_excess_cap55", "coastal_x_wind_cap55", "log_wind_exposure", "log_dist_km", "coastal",
          "pop_lat", "late", "log_h100", "log_fwd_speed", "forest_share", "crop_share"]
CVARIANTS = {"C0 group-file crop model (NOAA label)": (CROP_A, 1.0, "noaa_usd"),
             "C1 crop inputs (NOAA label)": (CROP_B, 0.5, "noaa_usd"),
             "C2 crop inputs (best label)": (CROP_B, 0.5, "best_usd"),
             "C3 C2 + log population (share-lost step only)": (CROP_B + ["log_pop"], 0.5, "best_usd", ["log_pop"]),
             "C4 C3 with beta 0": (CROP_B + ["log_pop"], 0.0, "best_usd", ["log_pop"])}
TIERS = ["TD / TS", "Cat 1-2", "Cat 3+"]


def load_crop():
    import round11_explain as X
    df = X.load()
    lab = pd.read_csv(OUT / "crop_labels.csv", dtype={"fips": str})
    df = df.merge(lab[["storm_id", "fips", "noaa_usd", "rma_usd", "best_usd"]], on=["storm_id", "fips"], how="left")
    cy = pd.read_csv(ROOT / "final" / "county_year.csv", dtype={"fips": str},
                     usecols=["fips", "year", "crop_value_usd2023", "forest_value_usd2023"])
    df = df.merge(cy, on=["fips", "year"], how="left")
    ft = df.farm_timber_value.replace(0, np.nan)
    df["forest_share"] = (df.forest_value_usd2023 / ft).fillna(0).clip(0, 1)
    df["crop_share"] = (df.crop_value_usd2023 / ft).fillna(0).clip(0, 1)
    df["late"] = (df.month >= 9).astype(float)
    df["fq"] = pd.qcut(df.groupby("fips").farm_timber_value.transform("mean").rank(method="first"), 4,
                       labels=["farm Q1 low", "Q2", "Q3", "farm Q4 high"]).astype(str)
    return df


def crop_fn(feats, beta, label, size_only=None):
    from lib import two_part
    def f(df, fit):
        return two_part(df, fit, label, features=feats, exposure="farm_timber_value", cap=10.0, beta=beta, size_only=size_only)
    return f


def crop_score(df, pred, label, rng, n_boot=1000):
    from round8 import row_dev, gini, pr_auc
    rec = df[label].to_numpy(float); e = df.farm_timber_value.to_numpy(float)
    y, mu = rec / 1e6, pred / 1e6
    null = rec.sum() / e.sum() * e / 1e6
    o = {"d2": 1 - row_dev(y, mu).sum() / row_dev(y, null).sum(), "bias": pred.sum() / rec.sum()}
    for t in TIERS:
        m = (df.storm_strength == t).to_numpy(); o[f"bias {t}"] = pred[m].sum() / rec[m].sum()
    s_codes, ns = pd.factorize(df.storm_id)[0], df.storm_id.nunique()
    W = rng.multinomial(ns, np.ones(ns) / ns, size=n_boot)
    for gcol, labs in (("pg", POP_LAB), ("fq", ["farm Q1 low", "Q2", "Q3", "farm Q4 high"])):
        for lab in labs:
            m = (df[gcol] == lab).to_numpy()
            P = np.bincount(s_codes[m], weights=pred[m], minlength=ns); R = np.bincount(s_codes[m], weights=rec[m], minlength=ns)
            b = (W @ P) / np.maximum(W @ R, 1)
            o[f"bias {lab}"], o[f"bias {lab} lo"], o[f"bias {lab} hi"] = P.sum() / R.sum(), *np.percentile(b, [2.5, 97.5])
    c = pd.factorize(df.fips)[0]
    o["gini_county"] = gini(np.bincount(c, weights=rec), np.bincount(c, weights=pred))
    o["pr_auc"] = pr_auc((rec > 0).astype(float), pred / np.maximum(e, 1), np.ones(len(rec)))
    st = pd.DataFrame({"s": df.storm_id, "p": pred, "r": rec}).groupby("s").sum(); st = st[st.r > 1e6]
    lr = np.log(np.maximum(st.p, 1) / st.r)
    o["storm_median_ratio"], o["storm_sd_log"] = np.exp(np.median(lr)), lr.std()
    return o


def run(argv):
    import round11_explain as X
    df = load_crop()
    e, tier, sid = df.farm_timber_value.to_numpy(float), df.tier.to_numpy(), df.storm_id.to_numpy()
    names = list(CVARIANTS)
    for r in range(3):
        f = OUT / f"crop2_r{r}.npz"
        if f.exists():
            continue
        fold = df[f"fold_all_r{r}"].to_numpy()
        fixed, cal = np.zeros((len(names), len(df))), np.zeros((len(names), len(df)))
        for k in range(5):
            held, fit = fold == k, fold != k
            inner = X.inner_folds(df, fit, seed=SEED + 10 * r + k)
            for v, n in enumerate(names):
                feats, beta, label = CVARIANTS[n][:3]; fn = crop_fn(*CVARIANTS[n])
                ioof = np.zeros(len(df))
                for j in range(5):
                    ih, ifit = fit & (inner == j), fit & (inner != j)
                    ioof[ih] = (fn(df, ifit) * e)[ih]
                rec = df[label].to_numpy(float)
                tf = X.tier_factors(rec[fit], ioof[fit], tier[fit], sid[fit])
                fixed[v, held] = (fn(df, fit) * e)[held]
                cal[v, held] = fixed[v, held] * tf[tier[held]]
        np.savez_compressed(f, fixed=fixed, cal=cal)
        print(f"repeat {r} done", flush=True)
    Z = [np.load(OUT / f"crop2_r{r}.npz") for r in range(3)]
    preds = {}
    for v, n in enumerate(names):
        preds[n] = np.mean([z["fixed"][v] for z in Z], 0)
        preds[n.split()[0] + " x nested tier factor"] = np.mean([z["cal"][v] for z in Z], 0)
    rows = []
    for label in ("noaa_usd", "rma_usd", "best_usd"):
        for n, p in preds.items():
            rows.append({"scored_on": label, "model": n, **crop_score(df, p, label, np.random.default_rng(SEED))})
    out = pd.DataFrame(rows)
    out.round(4).to_csv(RES / "round11_crop.csv", index=False)
    pd.set_option("display.width", 260); pd.set_option("display.max_colwidth", 40)
    for label in ("noaa_usd", "best_usd", "rma_usd"):
        g = out[out.scored_on == label]
        print(f"\n== scored on {label} ==")
        print(g[["model", "d2", "gini_county", "pr_auc", "storm_median_ratio", "storm_sd_log", "bias", "bias TD / TS",
                 "bias Cat 1-2", "bias Cat 3+"]].round(3).to_string(index=False))
        print(g[["model"] + [f"bias {l}" for l in POP_LAB] + ["bias <10k lo", "bias <10k hi", "bias farm Q4 high",
                 "bias farm Q4 high lo", "bias farm Q4 high hi"]].round(2).to_string(index=False))


CFINAL = "C3 C2 + log population (share-lost step only)"


def final(argv):
    """Final crop model on all storms: tier factors, coefficients, county crop EAL (2024 farm + timber value) and the
    comparison with FEMA NRI agriculture EAL by county size and farm-value quartile."""
    import round11_explain as X
    from lib import two_part
    df = load_crop()
    feats, beta, label, so = CVARIANTS[CFINAL]
    fn = crop_fn(feats, beta, label, so)
    v = list(CVARIANTS).index(CFINAL)
    rec = df[label].to_numpy(float)
    oof = np.mean([np.load(OUT / f"crop2_r{r}.npz")["fixed"][v] for r in range(3)], 0)
    tf = X.tier_factors(rec, oof, df.tier.to_numpy(), df.storm_id.to_numpy())
    allfit = np.ones(len(df), bool)
    _, co = two_part(df, allfit, label, features=feats, exposure="farm_timber_value", cap=10.0, beta=beta,
                     size_only=so, details=True)
    co.round(4).to_csv(RES / "round11_crop_coefficients.csv", index=False)
    new = df.copy()
    new["farm_timber_value"], new["population"] = df.farm_timber_value_2024, df.population_2024
    new["log_pop"] = np.log(np.maximum(new.population, 1))
    share = X.predict_on(fn, df, allfit, new)
    dollars = share * df.farm_timber_value_2024.to_numpy(float) * tf[df.tier.to_numpy()]
    ag_part = dollars * (1 - df.forest_share.to_numpy())        # crops + livestock only (FEMA's agriculture scope)
    e = pd.DataFrame({"fips": df.fips, "crop_eal_usd": dollars, "crop_eal_ag_only_usd": ag_part,
                      "noaa_eal_usd": df.noaa_usd, "rma_eal_usd": df.rma_usd, "best_eal_usd": df.best_usd}) \
        .groupby("fips").sum() / YEARS
    cty = pd.read_csv(ROOT / "final" / "counties.csv", dtype={"fips": str}).set_index("fips")
    e = e.reindex(cty.index).fillna(0)
    e["fema_ag_eal_usd"] = cty.nri_hrcn_eal_ag_usd2023.fillna(0)
    e["fema_ag_exposure_usd"] = cty.nri_hrcn_exp_ag_usd2023.fillna(0)
    e["our_farm_timber_2024_usd"] = df.groupby("fips").farm_timber_value_2024.first().reindex(cty.index).fillna(0)
    e["population"] = cty.population
    e.round(0).to_csv(RES / "round11_crop_eal_by_county.csv")
    e["grp"] = pd.cut(e.population, POP_EDGES, labels=POP_LAB).astype(str)
    e["fq"] = pd.qcut(e.fema_ag_exposure_usd.rank(method="first"), 4, labels=["ag Q1 low", "Q2", "Q3", "ag Q4 high"]).astype(str)
    rows = []
    for dim in ("all", "grp", "fq"):
        for lab, g in ([("all", e)] if dim == "all" else e.groupby(dim)):
            S = g.sum(numeric_only=True) / 1e6
            rows.append({"group": lab, "counties": len(g), "fema_ag_musd": S.fema_ag_eal_usd, "ours_musd": S.crop_eal_usd,
                         "ours_ag_only_musd": S.crop_eal_ag_only_usd, "noaa_musd": S.noaa_eal_usd, "rma_insured_musd": S.rma_eal_usd,
                         "best_musd": S.best_eal_usd, "fema_over_best": S.fema_ag_eal_usd / S.best_eal_usd,
                         "fema_over_rma": S.fema_ag_eal_usd / S.rma_eal_usd, "ours_over_best": S.crop_eal_usd / S.best_eal_usd,
                         "fema_over_ours_ag_only": S.fema_ag_eal_usd / S.crop_eal_ag_only_usd,
                         "fema_exposure_over_ours": S.fema_ag_exposure_usd / S.our_farm_timber_2024_usd})
    out = pd.DataFrame(rows)
    out.round(3).to_csv(RES / "round11_crop_vs_fema.csv", index=False)
    pd.set_option("display.width", 250)
    print("tier factors:", dict(zip(TIERS, tf.round(3))))
    print(co.round(3).to_string(index=False))
    print(out.round(2).to_string(index=False))


if __name__ == "__main__":
    {"labels": lambda a: labels(), "run": run, "final": final}[sys.argv[1]](sys.argv[2:])
