

# ============================================================================ model 1
MODEL = "1. Naive baseline (average 2000-19)"
LABEL = {"property": "prop_hur", "crop": "crop_hur", "people": "people_hur"}
EXPO = {"property": "bldg_value", "crop": "farm_timber_value", "people": "population"}


def main():
    df, cty = load()
    cy = pd.read_csv(DATA / "county_year_2020_2024.csv", dtype={"fips": str})
    train, test = (df.year <= 2019).to_numpy(), (df.year >= 2020).to_numpy()
    fema = {"property": cty.fema_hrcn_bldg, "crop": cty.fema_hrcn_ag, "people": cty.fema_hrcn_people}
    fexp = {"property": cty.fema_exp_bldg, "crop": cty.fema_exp_ag, "people": cty.fema_exp_pop}
    size = groups(cty)["county size"]
    tests, fem, eal_cols = [], [], {}
    for cat in ("property", "crop", "people"):
        mult = VSL_2023 if cat == "people" else 1.0
        lab, expo = LABEL[cat], EXPO[cat]
        tr = df[train]
        rate = (tr.assign(r=tr[lab] / tr[expo].replace(0, np.nan)).groupby("fips").r.sum() / 20).reindex(cty.index).fillna(0)
        eal = rate * fexp[cat] * mult                                   # EAL on FEMA's value at risk
        eal_cols[f"{cat}_eal_usd"] = eal
        fem += compare(MODEL, cat, eal, fema[cat], "hurricane", cty)
        # test on 2020-2024: rate x value at risk in each test year vs recorded
        yrs = cy.groupby("fips")[expo].sum()
        pred_c = (rate * yrs.reindex(cty.index).fillna(0)) * mult
        rec_c = (df[test].groupby("fips")[lab].sum() * mult).reindex(cty.index).fillna(0)
        for name, p in ((MODEL, pred_c), ("FEMA hurricane EAL x 5 (context)", fema[cat] * 5)):
            o = {"model": name, "category": cat, "bias": p.sum() / rec_c.sum(), "Gini (county totals)": gini(rec_c.to_numpy(), p.to_numpy())}
            for l in POP_LAB:
                m = size == l
                o[f"bias {l}"] = p[m].sum() / rec_c[m].sum() if rec_c[m].sum() > 0 else np.nan
            tests.append(o)
    save("model1", tests, fem, eal_cols)


if __name__ == "__main__":
    main()
