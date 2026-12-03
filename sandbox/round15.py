"""Round 15: wind + surge models vs FEMA hurricane + coastal flooding (2026-11-29).

    python3 sandbox/round15.py labels     # split every storm x county loss by NOAA event type -> data/round15/labels_split.csv
    python3 sandbox/round15.py run [sec]  # held-out predictions of every model (cached; rerun until "all done")
    python3 sandbox/round15.py report     # scores + EAL vs FEMA -> results/round15_*.csv

FEMA's NRI files hurricane wind under "Hurricane", storm surge mostly under "Coastal Flooding", and rain floods under
"Inland Flooding" (all river and rain floods, mostly not hurricanes; its hurricane part cannot be separated). So the
like-for-like comparison is OUR wind + surge damage vs FEMA hurricane + coastal flooding EAL. Rain damage (NOAA
Flood / Flash Flood records matched to a storm) is left out of training and scoring.
Labels (NY Fed / NOAA records matched to storms, split by event type; totals check exactly against the dataset):
  property: hurricane/TS/TD, high/strong wind and tornado records (wind) + storm surge/tide and coastal flood (surge)
  crop:     max(NOAA wind + surge crop damage, crop-insurance payout coded hurricane/TS/TD); insurance can't be split
            by event type, so it is taken as wind + surge (assumption)
  people:   deaths + injuries / 10 from wind + surge records
Models (each the round 10-12 version with the rain part removed and labels swapped):
  property: GLM V12 (x nested category factor), round-12 table, round-10 ML ensemble (4 members retrained), K12
  crop:     GLM C3 (x nested category factor), table, K12 crop (NOAA wind + surge label, no KNN fill)
  people:   K12 people GLM, table
FEMA: Hurricane + Coastal Flooding EAL (buildings, agriculture, population equivalence), NRI v1.20, x 0.971325 to 2023 $.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RES, OUT = HERE / "results", HERE / "data" / "round15"
OUT.mkdir(parents=True, exist_ok=True)
SEED, YEARS = 42, 25
POP_EDGES, POP_LAB = [-1, 1e4, 5e4, 2.5e5, 1e9], ["<10k", "10-50k", "50-250k", "250k+"]
DEC24_TO_2023 = 0.971325408872329


def labels(argv=None):
    m = pd.read_csv(ROOT / "clean" / "loss_match.csv", usecols=["record_id", "storm_id"])
    r = pd.read_csv(ROOT / "clean" / "loss_records.csv", dtype={"fips": str},
                    usecols=["record_id", "fips", "source", "prop_dmg_2023", "crop_dmg_2023", "deaths_direct", "injuries_direct"])
    x = r.merge(m, on="record_id")
    x = x[x.storm_id.notna()].copy()
    x["kind"] = np.where(x.source == "rain", "rain", np.where(x.source == "surge", "surge", "wind"))
    x["people"] = x.deaths_direct + x.injuries_direct / 10
    g = x.pivot_table(index=["storm_id", "fips"], columns="kind", values=["prop_dmg_2023", "crop_dmg_2023", "people"], aggfunc="sum", fill_value=0)
    g.columns = [f"{a}_{b}" for a, b in g.columns]
    g = g.reset_index()
    out = pd.DataFrame({"storm_id": g.storm_id, "fips": g.fips,
                        "crop_ws": g.crop_dmg_2023_wind + g.crop_dmg_2023_surge, "crop_rain": g.crop_dmg_2023_rain,
                        "people_ws": g.people_wind + g.people_surge, "people_rain": g.people_rain})
    out.to_csv(OUT / "labels_split.csv", index=False)
    print(out[["crop_ws", "crop_rain", "people_ws", "people_rain"]].sum().round(1).to_dict())


def load():
    import round14
    df = round14.load()
    lab = pd.read_csv(OUT / "labels_split.csv", dtype={"fips": str})
    df = df.merge(lab, on=["storm_id", "fips"], how="left")
    for c in ("crop_ws", "crop_rain", "people_ws", "people_rain"):
        df[c] = df[c].fillna(0)
    df["prop_ws"] = df.prop_wind_usd + df.prop_surge_usd
    df["prop_ws_imp"] = df.prop_wind_usd_imp + df.prop_surge_usd
    df["best_ws"] = np.maximum(df.crop_ws, df.rma_usd)
    return df


def fema():
    n = pd.read_csv(ROOT / "source" / "nri_counties.csv", low_memory=False)
    fips = n["State-County FIPS Code"].astype(str).str.zfill(5)
    col = lambda h, k: n[f"{h} - Expected Annual Loss - {k}"].fillna(0).to_numpy() * DEC24_TO_2023
    f = pd.DataFrame({"hrcn_bldg": col("Hurricane", "Building Value"), "cfld_bldg": col("Coastal Flooding", "Building Value"),
                      "hrcn_ag": col("Hurricane", "Agriculture Value"),
                      "hrcn_pe": col("Hurricane", "Population Equivalence"), "cfld_pe": col("Coastal Flooding", "Population Equivalence"),
                      "ifld_bldg": col("Inland Flooding", "Building Value")}, index=fips)
    f["bldg"], f["ag"], f["people"] = f.hrcn_bldg + f.cfld_bldg, f.hrcn_ag, f.hrcn_pe + f.cfld_pe
    return f


# ------------------------------------------------------------------ models (rain removed, labels swapped)
def models():
    import round11_explain as X, round11_crop as C, round12 as R12
    from lib import two_part, capped
    sp = X.VARIANTS[X.FINAL].spec
    kw = {"beta": sp["beta"], "size_only": sp["size_only"] or None}

    def v12_ws(df, fit):
        a = two_part(df, fit, "prop_ws_imp", sp["A"], **kw)
        b = two_part(df, fit, "prop_wind_usd_imp", sp["B"], **kw) + two_part(df, fit, "prop_surge_usd", sp["B"], rows=(df.coastal == 1).to_numpy(), **kw)
        return np.minimum((a + b) / 2, 1.0)

    LAT = ["wind_cap", "coastal_x_wind_cap", "log_dist_km", "coastal", "pop_lat"]

    def k12_ws(df, fit):
        a = two_part(df, fit, "prop_ws_imp", LAT)
        b = two_part(df, fit, "prop_wind_usd_imp", capped()) + two_part(df, fit, "prop_surge_usd", capped(), rows=(df.coastal == 1).to_numpy())
        return np.minimum((a + b) / 2, 1.0)

    feats, beta, _, so = C.CVARIANTS[C.CFINAL]
    c3_ws = lambda df, fit: two_part(df, fit, "best_ws", feats, exposure="farm_timber_value", cap=10.0, beta=beta, size_only=so)
    k12_crop = lambda df, fit: two_part(df, fit, "crop_ws", LAT, exposure="farm_timber_value", cap=10.0)
    k12_people = lambda df, fit: two_part(df, fit, "people_ws", LAT, exposure="population", cap=1.0)

    def table(train_col, expo, split):
        def f(df, fit):
            t = R12.severity(df, fit, train_col, expo, split)
            return R12.lookup(t, df.band.to_numpy(), df.tier.to_numpy(), df.coastal.to_numpy(), df.small.to_numpy(), split)
        return f

    def ensemble(df, fit):
        """Round-10 ensemble, 4 members retrained on wind + surge: the rain member of every 'by type' part is dropped."""
        import round8, round10
        d = df.assign(prop_usd_imp=df.prop_ws_imp)
        bt = lambda dd, ff: two_part(dd, ff, "prop_wind_usd_imp", features=capped()) + \
            two_part(dd, ff, "prop_surge_usd", features=capped(), rows=(dd.coastal == 1).to_numpy())
        round10.by_type = bt; round8.by_type = bt
        mem = [round10.lgb_tweedie(1.2, 7, 100, round10.RAW), round10.xgb_tweedie(1.3, 3, 10), round10.hybrid(2, 500, 50),
               round10.tree_two_part(15, 100, True)]
        return np.mean([m(d, fit) for m in mem], axis=0)

    # name: (category, fn, exposure, label for scoring and category factor, nested factor?)
    return {"property|GLM V12": ("property", v12_ws, "bldg_value", "prop_ws", True),
            "property|table": ("property", table("prop_ws_imp", "bldg_value", True), "bldg_value", "prop_ws", False),
            "property|ML ensemble": ("property", ensemble, "bldg_value", "prop_ws", False),
            "property|K12": ("property", k12_ws, "bldg_value", "prop_ws", False),
            "crop|GLM C3": ("crop", c3_ws, "farm_timber_value", "best_ws", True),
            "crop|table": ("crop", table("best_ws", "farm_timber_value", True), "farm_timber_value", "best_ws", False),
            "crop|K12": ("crop", k12_crop, "farm_timber_value", "best_ws", False),
            "people|K12": ("people", k12_people, "population", "people_ws", False),
            "people|table": ("people", table("people_ws", "population", False), "population", "people_ws", False)}


def slug(name):
    return "".join(ch for ch in name if ch.isalnum())


def run(argv):
    import round11_explain as X
    budget = float(argv[0]) if argv else 150
    df = load()
    tier, sid = df.tier.to_numpy(), df.storm_id.to_numpy()
    t0 = time.time()
    for name, (cat, fn, expo, lab, nest) in models().items():
        e, rec = df[expo].to_numpy(float), df[lab].to_numpy(float)
        for r in range(3):
            f = OUT / f"{slug(name)}_r{r}.npz"
            if f.exists():
                continue
            if time.time() - t0 > budget:
                print(f"time budget used; run again (next: {name} r{r})"); return
            fold = df[f"fold_all_r{r}"].to_numpy()
            raw, cal = np.zeros(len(df)), np.zeros(len(df))
            for k in range(5):
                held, fit = fold == k, fold != k
                p = fn(df, fit) * e
                raw[held] = p[held]
                if nest:
                    inner, ioof = X.inner_folds(df, fit, seed=SEED + 10 * r + k), np.zeros(len(df))
                    for j in range(5):
                        ih, ifit = fit & (inner == j), fit & (inner != j)
                        ioof[ih] = (fn(df, ifit) * e)[ih]
                    tf = X.tier_factors(rec[fit], ioof[fit], tier[fit], sid[fit])
                    cal[held] = (p * tf[tier])[held]
                else:
                    cal[held] = p[held]
            np.savez_compressed(f, raw=raw, cal=cal)
            print(f"  {name} r{r}: {time.time() - t0:.0f}s", flush=True)
    print("all done")


def table_eal(df, train_col, expo, split, mult):
    """Round-12 table EAL from 1975-2025 tracks (51 seasons), 2024 values."""
    import round12 as R12
    cty = R12.counties()
    sc = R12.history(cty)
    t = R12.severity(df, np.ones(len(df), bool), train_col, expo, split)
    sh = R12.lookup(t, sc.band.to_numpy(), sc.tier.to_numpy(), sc.coastal.to_numpy(), sc.small.to_numpy(), split)
    hc = pd.Index(cty.index).get_indexer(sc.fips)
    e = cty[expo].to_numpy(float)[hc]
    return pd.Series(np.bincount(hc, weights=sh * e, minlength=len(cty)) / R12.SEASONS_LONG * mult, index=cty.index)


def report(argv):
    import round12 as R12, round14 as R14
    df = load()
    F = fema()
    cty = R12.counties()
    grp = pd.cut(cty.population, POP_EDGES, labels=POP_LAB).astype(str)
    fema_col = {"property": "bldg", "crop": "ag", "people": "people"}
    hrcn_col = {"property": "hrcn_bldg", "crop": "hrcn_ag", "people": "hrcn_pe"}
    expo24 = {"bldg_value": "bldg_value_2024", "farm_timber_value": "farm_timber_value_2024", "population": "population_2024"}
    train = {"property|table": ("prop_ws_imp", True), "crop|table": ("best_ws", True), "people|table": ("people_ws", False)}
    rows, eal_rows = [], []
    for name, (cat, fn, expo, lab, nest) in models().items():
        mult = R12.VSL_2023 if cat == "people" else 1.0
        Z = [np.load(OUT / f"{slug(name)}_r{r}.npz") for r in range(3)]
        raw, cal = np.mean([z["raw"] for z in Z], 0), np.mean([z["cal"] for z in Z], 0)
        rec = df[lab].to_numpy(float) * mult
        sc = R12.score(df, cal * mult, rec, expo)
        # EAL
        if name.endswith("table"):
            tc, split = train[name]
            eal = table_eal(df, tc, expo, split, mult); src = "1975-2025 tracks"
        elif nest:
            eal = R14.eal_glm(df, fn, expo, expo24[expo], lab, raw) * mult; src = "2000-2024 storms"
        else:
            share = fn(df, np.ones(len(df), bool))
            eal = pd.Series(share * df[expo24[expo]].to_numpy(float) * mult).groupby(df.fips.to_numpy()).sum() / YEARS; src = "2000-2024 storms"
        eal = eal.reindex(cty.index).fillna(0)
        fem = F[fema_col[cat]].reindex(cty.index).fillna(0); hr = F[hrcn_col[cat]].reindex(cty.index).fillna(0)
        recd = (df.groupby("fips")[lab].sum() / YEARS * mult).reindex(cty.index).fillna(0)
        o = {"category": cat, "model": name.split("|")[1], "EAL source": src, "EAL $M/yr": eal.sum() / 1e6,
             "FEMA hurricane + coastal flood $M/yr": fem.sum() / 1e6, "EAL / FEMA (hrcn + cfld)": eal.sum() / fem.sum(),
             "EAL / FEMA hurricane only": eal.sum() / hr.sum(), "recorded wind+surge / FEMA": recd.sum() / fem.sum()}
        for l in POP_LAB:
            m = grp == l
            o[f"EAL/FEMA {l}"] = eal[m].sum() / fem[m].sum()
            o[f"recorded/FEMA {l}"] = recd[m].sum() / fem[m].sum()
        rows.append({"category": cat, "model": name.split("|")[1], **{k: v for k, v in sc.items() if not k.endswith(("lo", "hi")) or "<10k" in k}})
        eal_rows.append(o)
        eal.rename(f"{name}").to_frame().to_csv(OUT / f"eal_{slug(name)}.csv")
    S, E = pd.DataFrame(rows), pd.DataFrame(eal_rows)
    S.round(4).to_csv(RES / "round15_heldout.csv", index=False); E.round(4).to_csv(RES / "round15_vs_fema.csv", index=False)
    pd.set_option("display.width", 260); pd.set_option("display.max_colwidth", 20)
    print(S[["category", "model", "D2", "gini county", "storm sd log ratio", "bias", "bias TD / TS", "bias Cat 1-2", "bias Cat 3+",
             "bias <10k", "bias 10-50k", "bias 50-250k", "bias 250k+"]].round(3).to_string(index=False))
    print(E[["category", "model", "EAL source", "EAL $M/yr", "FEMA hurricane + coastal flood $M/yr", "EAL / FEMA (hrcn + cfld)",
             "EAL / FEMA hurricane only"] + [f"EAL/FEMA {l}" for l in POP_LAB]].round(2).to_string(index=False))
    print(E.drop_duplicates("category")[["category", "recorded wind+surge / FEMA"] + [f"recorded/FEMA {l}" for l in POP_LAB]].round(2).to_string(index=False))
    print("FEMA $B/yr: hurricane bldg %.2f, coastal flood bldg %.2f, inland flood bldg %.2f (contiguous counties)" % tuple(F.loc[F.index.isin(cty.index), c].sum() / 1e9 for c in ("hrcn_bldg", "cfld_bldg", "ifld_bldg")))


if __name__ == "__main__":
    {"labels": labels, "run": run, "report": report}[sys.argv[1]](sys.argv[2:])
