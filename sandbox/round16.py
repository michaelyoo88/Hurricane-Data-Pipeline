"""Round 16: our EAL on FEMA's terms - FEMA's value at risk + FEMA's event definition (2026-11-29).

    python3 sandbox/round16.py labels | run [sec] | report

Check 1 (value at risk): each county's predicted loss RATE (our EAL / our 2024 value) is priced on FEMA's own
hurricane exposure (NRI building value, agriculture value, population), so differences in what is counted as value
(timber, building value per home, population year) drop out.
Check 2 (event definition): trained and scored only on NOAA records filed as Hurricane / Tropical Storm / Tropical
Depression (the "Hurricane/Tropical Storm" group FEMA's SHELDUS-based hurricane loss ratios draw on). No surge,
coastal flood, flood, high wind or tornado records, no crop insurance, no KNN fill.
Models: property = V12 structure (two members on the hurricane-record label) x nested category factor; crop = C3 x
nested category factor; people = K12 GLM; plus the round-12 frequency x severity table for all three (1975-2025).
Compared with FEMA NRI Hurricane EAL by region (Georgia split from the Carolinas) and county size.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RES, OUT = HERE / "results", HERE / "data" / "round16"
OUT.mkdir(parents=True, exist_ok=True)
SEED, YEARS = 42, 25
POP_EDGES, POP_LAB = [-1, 1e4, 5e4, 2.5e5, 1e9], ["<10k", "10-50k", "50-250k", "250k+"]


def labels(argv=None):
    m = pd.read_csv(ROOT / "clean" / "loss_match.csv", usecols=["record_id", "storm_id"])
    r = pd.read_csv(ROOT / "clean" / "loss_records.csv", dtype={"fips": str},
                    usecols=["record_id", "fips", "source", "prop_dmg_2023", "crop_dmg_2023", "deaths_direct", "injuries_direct"])
    x = r.merge(m, on="record_id")
    x = x[x.storm_id.notna() & (x.source == "wind")]          # "wind" = records filed as hurricane / TS / TD
    g = x.groupby(["storm_id", "fips"]).agg(prop_hur=("prop_dmg_2023", "sum"), crop_hur=("crop_dmg_2023", "sum"),
                                             d=("deaths_direct", "sum"), i=("injuries_direct", "sum")).reset_index()
    g["people_hur"] = g.d + g.i / 10
    g[["storm_id", "fips", "prop_hur", "crop_hur", "people_hur"]].to_csv(OUT / "labels_hurricane_only.csv", index=False)
    print(g[["prop_hur", "crop_hur", "people_hur"]].sum().round(1).to_dict())


def load():
    import round14
    df = round14.load()
    lab = pd.read_csv(OUT / "labels_hurricane_only.csv", dtype={"fips": str})
    df = df.merge(lab, on=["storm_id", "fips"], how="left")
    for c in ("prop_hur", "crop_hur", "people_hur"):
        df[c] = df[c].fillna(0)
    return df


def models():
    import round11_explain as X, round11_crop as C, round12 as R12
    from lib import two_part
    sp = X.VARIANTS[X.FINAL].spec
    kw = {"beta": sp["beta"], "size_only": sp["size_only"] or None}
    v12 = lambda d, fit: np.minimum((two_part(d, fit, "prop_hur", sp["A"], **kw) + two_part(d, fit, "prop_hur", sp["B"], **kw)) / 2, 1.0)
    feats, beta, _, so = C.CVARIANTS[C.CFINAL]
    c3 = lambda d, fit: two_part(d, fit, "crop_hur", feats, exposure="farm_timber_value", cap=10.0, beta=beta, size_only=so)
    LAT = ["wind_cap", "coastal_x_wind_cap", "log_dist_km", "coastal", "pop_lat"]
    k12p = lambda d, fit: two_part(d, fit, "people_hur", LAT, exposure="population", cap=1.0)

    def table(lab, expo, split):
        def f(d, fit):
            t = R12.severity(d, fit, lab, expo, split)
            return R12.lookup(t, d.band.to_numpy(), d.tier.to_numpy(), d.coastal.to_numpy(), d.small.to_numpy(), split)
        f.spec = (lab, expo, split)
        return f
    # name: (category, fn, our exposure, label, nested factor?)
    return {"property|GLM V12": ("property", v12, "bldg_value", "prop_hur", True),
            "property|table": ("property", table("prop_hur", "bldg_value", True), "bldg_value", "prop_hur", False),
            "crop|GLM C3": ("crop", c3, "farm_timber_value", "crop_hur", True),
            "crop|table": ("crop", table("crop_hur", "farm_timber_value", True), "farm_timber_value", "crop_hur", False),
            "people|GLM K12": ("people", k12p, "population", "people_hur", False),
            "people|table": ("people", table("people_hur", "population", False), "population", "people_hur", False)}


def slug(n):
    return "".join(ch for ch in n if ch.isalnum())


def run(argv):
    import round14 as R14
    budget = float(argv[0]) if argv else 150
    df = load()
    t0 = time.time()
    for name, (cat, fn, expo, lab, nest) in models().items():
        f = OUT / f"{slug(name)}.npz"
        if f.exists():
            continue
        if time.time() - t0 > budget:
            print("time budget used; run again"); return
        if nest:
            raw, cal = R14.nested(df, fn, expo, lab)
        else:
            e, raw = df[expo].to_numpy(float), np.zeros(len(df))
            for r in range(3):
                fold = df[f"fold_all_r{r}"].to_numpy()
                for k in range(5):
                    h, fit = fold == k, fold != k
                    raw[h] += (fn(df, fit) * e)[h] / 3
            cal = raw
        np.savez_compressed(f, raw=raw, cal=cal)
        print(f"  {name}: {time.time() - t0:.0f}s", flush=True)
    print("all done")


def report(argv):
    import round12 as R12, round14 as R14, round15 as R15
    df = load()
    cty = R12.counties()
    c0 = pd.read_csv(ROOT / "final" / "counties.csv", dtype={"fips": str}).set_index("fips").reindex(cty.index)
    fexp = {"property": c0.nri_hrcn_exp_bldg_usd2023.fillna(0), "crop": c0.nri_hrcn_exp_ag_usd2023.fillna(0), "people": c0.nri_hrcn_exp_pop.fillna(0)}
    feal = {"property": cty.fema_bldg, "crop": cty.fema_ag, "people": cty.fema_people_usd}
    ours_exp = {"property": cty.bldg_value, "crop": cty.farm_timber_value, "people": cty.population}
    expo24 = {"bldg_value": "bldg_value_2024", "farm_timber_value": "farm_timber_value_2024", "population": "population_2024"}
    region = cty.region.where(cty.state != "GA", "Georgia").replace({"Southeast Atlantic: GA-SC-NC": "Carolinas: SC-NC"})
    size = pd.cut(cty.population, POP_EDGES, labels=POP_LAB).astype(str)
    held, county, rows = [], {}, []
    for name, (cat, fn, expo, lab, nest) in models().items():
        mult = R12.VSL_2023 if cat == "people" else 1.0
        z = np.load(OUT / f"{slug(name)}.npz")
        sc = R12.score(df, z["cal"] * mult, df[lab].to_numpy(float) * mult, expo)
        held.append({"category": cat, "model": name.split("|")[1], **{k: sc[k] for k in ("D2", "gini county", "bias", "bias TD / TS", "bias Cat 1-2", "bias Cat 3+", "bias <10k", "bias 250k+")}})
        if name.endswith("table"):
            l_, e_, s_ = fn.spec
            eal = R15.table_eal(df, l_, e_, s_, mult)
        elif nest:
            eal = R14.eal_glm(df, fn, expo, expo24[expo], lab, z["raw"]) * mult
        else:
            eal = pd.Series(fn(df, np.ones(len(df), bool)) * df[expo24[expo]].to_numpy(float) * mult).groupby(df.fips.to_numpy()).sum() / YEARS
        eal = eal.reindex(cty.index).fillna(0)
        rate = (eal / ours_exp[cat].replace(0, np.nan)).fillna(0)              # loss per $ (or per person) of our value
        on_fema = rate * fexp[cat]                                             # check 1: priced on FEMA's value at risk
        rec = (df.groupby("fips")[lab].sum() / YEARS * mult).reindex(cty.index).fillna(0)
        county[name] = on_fema
        for dim, lab_ in (("region", region), ("county size", size)):
            for g, ix in pd.Series(cty.index, index=cty.index).groupby(lab_.to_numpy()):
                i = ix.index
                f = feal[cat][i].sum()
                rows.append({"category": cat, "model": name.split("|")[1], "by": dim, "group": g, "counties": len(i),
                             "FEMA EAL $M/yr": f / 1e6, "ours on FEMA value $M/yr": on_fema[i].sum() / 1e6,
                             "ours / FEMA": on_fema[i].sum() / f if f else np.nan,
                             "ours on own value / FEMA": eal[i].sum() / f if f else np.nan,
                             "FEMA value / our value": fexp[cat][i].sum() / ours_exp[cat][i].sum(),
                             "recorded (hurricane records) / FEMA": rec[i].sum() / f if f else np.nan})
        rows.append({"category": cat, "model": name.split("|")[1], "by": "all", "group": "all", "counties": len(cty),
                     "FEMA EAL $M/yr": feal[cat].sum() / 1e6, "ours on FEMA value $M/yr": on_fema.sum() / 1e6,
                     "ours / FEMA": on_fema.sum() / feal[cat].sum(), "ours on own value / FEMA": eal.sum() / feal[cat].sum(),
                     "FEMA value / our value": fexp[cat].sum() / ours_exp[cat].sum(),
                     "recorded (hurricane records) / FEMA": rec.sum() / feal[cat].sum()})
    H, R = pd.DataFrame(held), pd.DataFrame(rows)
    H.round(4).to_csv(RES / "round16_heldout.csv", index=False); R.round(4).to_csv(RES / "round16_fema_terms.csv", index=False)
    pd.DataFrame(county).round(0).to_csv(RES / "round16_eal_on_fema_value_by_county.csv")
    pd.set_option("display.width", 260); pd.set_option("display.max_colwidth", 30)
    print(H.round(3).to_string(index=False))
    for by in ("all", "region", "county size"):
        p = R[R.by == by].pivot_table(index="group", columns=["category", "model"], values="ours / FEMA")
        print(f"\\n== ours (FEMA terms) / FEMA, by {by} =="); print(p.round(2).to_string())
    p = R[(R.by == "region")].pivot_table(index="group", columns="category", values=["FEMA value / our value", "recorded (hurricane records) / FEMA"], aggfunc="first")
    print(p.round(2).to_string())


if __name__ == "__main__":
    {"labels": labels, "run": run, "report": report}[sys.argv[1]](sys.argv[2:])
