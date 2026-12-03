"""Round 17: three presentation models on FEMA's damage definition, trained 2000-2019, tested 2020-2024 (2026-11-30).

    python3 sandbox/round17.py run      # -> results/round17_test.csv, round17_vs_fema.csv, round17_eal_by_county.csv

Damage definition (y), the same for all three models, matched to FEMA's NRI hurricane hazard:
  NY Fed / NOAA records FILED AS Hurricane / Tropical Storm / Tropical Depression, matched to a storm (round 16
  labels). No surge, coastal flood, flood, flash flood, high wind or tornado records, no crop insurance, no KNN fill.
  property = property damage; crop = crop damage; people = direct deaths + injuries / 10, x FEMA's VSL.
  Every storm x county pair within 500 km is a row, so "no recorded damage" counts as $0 (zeros are kept).
Value at risk for the FEMA comparison: FEMA's own NRI hurricane exposure (building, agriculture, population).
Model 3 (best overall) is compared on the definition it is trained on: wind + surge records vs FEMA hurricane +
coastal flooding (the two FEMA hazards those records belong to).
Split: train on storms of 2000-2019 (148), test on storms of 2020-2024 (46). Category multipliers are learned from
the training storms only (inner storm folds). EAL uses models fitted on 2000-2019 damage, applied to the hazard of
every 2000-2024 storm (inputs only; no 2020-24 damage), priced on FEMA's value at risk, / 25 seasons.
  1. Naive baseline: each county's average yearly loss rate (loss / value) over 2000-2019, x value at risk.
  2. FEMA-like model: GLMs on the hurricane-filed label (round 16 set).
  3. Best overall: wind + surge GLMs (round 15 set; people = round-12 table).
Note: a year split was avoided before because NOAA records get less complete each year (2022-24 most of all), so
2020-24 test scores lean low; the storm-fold results stay the main accuracy test.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RES, OUT = HERE / "results", HERE / "data" / "round17"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 42
TIERS = ["TD / TS", "Cat 1-2", "Cat 3+"]
POP_EDGES, POP_LAB = [-1, 1e4, 5e4, 2.5e5, 1e9], ["<10k", "10-50k", "50-250k", "250k+"]


def load():
    import round15
    df = round15.load()
    lab = pd.read_csv(HERE / "data" / "round16" / "labels_hurricane_only.csv", dtype={"fips": str})
    df = df.merge(lab, on=["storm_id", "fips"], how="left")
    for c in ("prop_hur", "crop_hur", "people_hur"):
        df[c] = df[c].fillna(0)
    return df


def row_dev(y, mu, p=1.5):
    mu = np.maximum(mu, 1e-12)
    return 2 * (y ** (2 - p) / ((1 - p) * (2 - p)) - y * mu ** (1 - p) / (1 - p) + mu ** (2 - p) / (2 - p))


def test_scores(df, pred, rec, expo, train, test):
    """Pair-level scores on the 2020-24 storms; null = training period's national loss ratio."""
    import round12 as R12
    e = df[expo].to_numpy(float)
    null = rec[train].sum() / e[train].sum() * e
    t = test
    o = {"D2 (pairs)": 1 - row_dev(rec[t] / 1e6, pred[t] / 1e6).sum() / row_dev(rec[t] / 1e6, null[t] / 1e6).sum(),
         "bias": pred[t].sum() / rec[t].sum()}
    for k, tn in enumerate(TIERS):
        m = t & (df.tier.to_numpy() == k)
        o[f"bias {tn}"] = pred[m].sum() / rec[m].sum() if rec[m].sum() > 0 else np.nan
    pop = df.population.to_numpy()
    for lab, lo, hi in zip(POP_LAB, POP_EDGES[:-1], POP_EDGES[1:]):
        m = t & (pop > lo) & (pop <= hi)
        o[f"bias {lab}"] = pred[m].sum() / rec[m].sum() if rec[m].sum() > 0 else np.nan
    c = df.fips[t].to_numpy()
    o["Gini (county totals)"] = R12.gini(pd.Series(rec[t]).groupby(c).sum().to_numpy(), pd.Series(pred[t]).groupby(c).sum().to_numpy())
    return o


def fit_split(df, fn, expo, label, nested, train):
    """Fit on training storms; category factor from inner storm folds inside the training storms."""
    import round11_explain as X
    e, rec, tier, sid = df[expo].to_numpy(float), df[label].to_numpy(float), df.tier.to_numpy(), df.storm_id.to_numpy()
    raw = fn(df, train) * e
    tf = np.ones(3)
    if nested:
        inner, ioof = X.inner_folds(df, train, seed=SEED), np.zeros(len(df))
        for j in range(5):
            ih, ifit = train & (inner == j), train & (inner != j)
            ioof[ih] = (fn(df, ifit) * e)[ih]
        tf = X.tier_factors(rec[train], ioof[train], tier[train], sid[train])
    return raw * tf[tier], tf


def run(argv):
    import round11_explain as X, round12 as R12, round15 as R15, round16 as R16
    df = load()
    cty = R12.counties()
    c0 = pd.read_csv(ROOT / "final" / "counties.csv", dtype={"fips": str}).set_index("fips").reindex(cty.index)
    F = R15.fema().reindex(cty.index).fillna(0)
    fexp = {"property": c0.nri_hrcn_exp_bldg_usd2023.fillna(0), "crop": c0.nri_hrcn_exp_ag_usd2023.fillna(0), "people": c0.nri_hrcn_exp_pop.fillna(0)}
    ours_exp = {"property": cty.bldg_value, "crop": cty.farm_timber_value, "people": cty.population}
    fema_hur = {"property": F.hrcn_bldg, "crop": F.hrcn_ag, "people": F.hrcn_pe}
    fema_hur_cfld = {"property": F.bldg, "crop": F.ag, "people": F.people}
    expo_of = {"property": "bldg_value", "crop": "farm_timber_value", "people": "population"}
    expo24 = {"bldg_value": "bldg_value_2024", "farm_timber_value": "farm_timber_value_2024", "population": "population_2024"}
    train, test = (df.year <= 2019).to_numpy(), (df.year >= 2020).to_numpy()
    m2, m3 = R16.models(), R15.models()
    setups = {  # model set: category -> (fn, label, nested?, is table?, table spec)
        "2. FEMA-like model": {"property": (m2["property|GLM V12"][1], "prop_hur", True), "crop": (m2["crop|GLM C3"][1], "crop_hur", True),
                               "people": (m2["people|GLM K12"][1], "people_hur", False)},
        "3. Best overall (wind + surge)": {"property": (m3["property|GLM V12"][1], "prop_ws", True), "crop": (m3["crop|GLM C3"][1], "best_ws", True),
                                           "people": (m3["people|table"][1], "people_ws", False)}}
    region = cty.region.where(cty.state != "GA", "Georgia").replace({"Southeast Atlantic: GA-SC-NC": "Carolinas: SC-NC"})
    size = pd.cut(cty.population, POP_EDGES, labels=POP_LAB).astype(str)
    cy = pd.read_csv(ROOT / "final" / "county_year.csv", dtype={"fips": str})
    cy["farm_timber_value"] = cy.farm_value_usd2023.fillna(0) + cy.forest_value_usd2023.fillna(0)
    cy = cy.rename(columns={"bldg_value_usd2023": "bldg_value"})
    tests, fem_rows, eal_out = [], [], pd.DataFrame(index=cty.index)

    def compare(model, cat, eal_fema_terms, fema_ref, ref_name):
        for dim, g_ in (("all", pd.Series("all", index=cty.index)), ("region", region), ("county size", size)):
            for g, ix in pd.Series(cty.index, index=cty.index).groupby(g_.to_numpy()):
                i = ix.index; f = fema_ref[i].sum()
                fem_rows.append({"model": model, "category": cat, "FEMA compared": ref_name, "by": dim, "group": g,
                                 "ours $M/yr": eal_fema_terms[i].sum() / 1e6, "FEMA $M/yr": f / 1e6, "ours / FEMA": eal_fema_terms[i].sum() / f if f else np.nan})

    for cat in ("property", "crop", "people"):
        mult = R12.VSL_2023 if cat == "people" else 1.0
        expo = expo_of[cat]
        # ---- 1. naive baseline: average yearly loss rate 2000-2019, hurricane-filed records
        lab = {"property": "prop_hur", "crop": "crop_hur", "people": "people_hur"}[cat]
        tr = df[train]
        rate = (tr.assign(r=tr[lab] / tr[expo].replace(0, np.nan)).groupby("fips").r.sum() / 20).reindex(cty.index).fillna(0)
        base_eal = rate * fexp[cat] * mult
        eal_out[f"baseline_{cat}"] = base_eal
        compare("1. Naive baseline (average 2000-19)", cat, base_eal, fema_hur[cat], "hurricane")
        # baseline test: predicted 2020-24 county totals = rate x that year's value, 5 years, vs recorded
        yrs = cy[cy.year.between(2020, 2024)].groupby("fips")[expo].sum()
        pred_c = (rate * yrs.reindex(cty.index).fillna(0)) * mult
        rec_c = (df[test].groupby("fips")[lab].sum() * mult).reindex(cty.index).fillna(0)
        o = {"model": "1. Naive baseline (average 2000-19)", "category": cat, "D2 (pairs)": np.nan, "bias": pred_c.sum() / rec_c.sum(),
             "Gini (county totals)": R12.gini(rec_c.to_numpy(), pred_c.to_numpy())}
        for l in POP_LAB:
            m = size == l
            o[f"bias {l}"] = pred_c[m].sum() / rec_c[m].sum() if rec_c[m].sum() > 0 else np.nan
        tests.append(o)
        # FEMA as a predictor of 2020-24 (FEMA hurricane EAL x 5 years) - context only
        fp = fema_hur[cat] * 5
        o = {"model": "FEMA hurricane EAL x 5 (context)", "category": cat, "bias": fp.sum() / rec_c.sum(), "Gini (county totals)": R12.gini(rec_c.to_numpy(), fp.to_numpy())}
        for l in POP_LAB:
            m = size == l
            o[f"bias {l}"] = fp[m].sum() / rec_c[m].sum() if rec_c[m].sum() > 0 else np.nan
        tests.append(o)
        # ---- 2 and 3: models
        for model, sets in setups.items():
            fn, label, nested = sets[cat]
            pred, tf = fit_split(df, fn, expo, label, nested, train)
            rec = df[label].to_numpy(float)
            tests.append({"model": model, "category": cat, **test_scores(df, pred * mult, rec * mult, expo, train, test),
                          "category factors": np.round(tf, 2).tolist()})
            # EAL: fitted on 2000-19 damage, every 2000-24 storm's hazard, 2024 values -> loss rate -> FEMA value at risk
            if getattr(fn, "spec", None) is not None and isinstance(fn.spec, tuple):     # table (people, model 3)
                l_, e_, s_ = fn.spec
                t_ = R12.severity(df, train, l_, e_, s_)
                sc = R12.history(cty)
                sh = R12.lookup(t_, sc.band.to_numpy(), sc.tier.to_numpy(), sc.coastal.to_numpy(), sc.small.to_numpy(), s_)
                hc = pd.Index(cty.index).get_indexer(sc.fips)
                eal = pd.Series(np.bincount(hc, weights=sh * cty[e_].to_numpy(float)[hc], minlength=len(cty)) / R12.SEASONS_LONG, index=cty.index)
            else:
                new = df.copy(); new[expo], new["population"] = df[expo24[expo]], df.population_2024
                new["log_pop"] = np.log(np.maximum(new.population, 1))
                share = X.predict_on(fn, df, train, new)
                eal = pd.Series(share * df[expo24[expo]].to_numpy(float) * tf[df.tier.to_numpy()]).groupby(df.fips.to_numpy()).sum().reindex(cty.index).fillna(0) / 25
            on_fema = (eal / ours_exp[cat].replace(0, np.nan)).fillna(0) * fexp[cat] * mult
            eal_out[f"{model[:1]}_{cat}"] = on_fema
            ref, ref_name = (fema_hur[cat], "hurricane") if model.startswith("2") else (fema_hur_cfld[cat], "hurricane + coastal flooding")
            compare(model, cat, on_fema, ref, ref_name)
        print(f"{cat}: done", flush=True)
    T, E = pd.DataFrame(tests), pd.DataFrame(fem_rows)
    T.round(4).to_csv(RES / "round17_test.csv", index=False); E.round(4).to_csv(RES / "round17_vs_fema.csv", index=False)
    eal_out.round(0).to_csv(RES / "round17_eal_by_county.csv")
    pd.set_option("display.width", 260); pd.set_option("display.max_colwidth", 36)
    print(T[["category", "model", "D2 (pairs)", "Gini (county totals)", "bias", "bias TD / TS", "bias Cat 1-2", "bias Cat 3+"] + [f"bias {l}" for l in POP_LAB]].round(2).to_string(index=False))
    for by in ("all", "county size", "region"):
        p = E[E.by == by].pivot_table(index="group", columns=["category", "model"], values="ours / FEMA")
        p.columns = [f"{c[:4]}|{m[:2]}" for c, m in p.columns]
        print(f"\\n== ours / FEMA by {by} (1 = baseline, 2 = FEMA-like, 3 = best) =="); print(p.round(2).to_string())
    print(E[E.by == "all"][["model", "category", "FEMA compared", "ours $M/yr", "FEMA $M/yr", "ours / FEMA"]].round(2).to_string(index=False))


if __name__ == "__main__":
    {"run": run}[sys.argv[1]](sys.argv[2:])
