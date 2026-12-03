

# ============================================================================ model 3
MODEL = "3. Best overall (wind + surge)"
A = ["wind_cap55", "coastal_x_wind_cap55", "log_dist_km", "coastal", "pop_lat", "log_pop"]
B = ["wind_cap55", "wind_excess_cap55", "coastal_x_wind_cap55", "log_wind_exposure", "log_dist_km", "coastal", "log_density", "log_pop"]
CROP = ["wind_cap55", "wind_excess_cap55", "coastal_x_wind_cap55", "log_wind_exposure", "log_dist_km", "coastal", "pop_lat", "late",
        "log_h100", "log_fwd_speed", "forest_share", "crop_share", "log_pop"]
KW = {"beta": 0.5, "size_only": ["log_pop"]}
BANDS = [0, 17.5, 25, 33, 43, 50, 999]          # county wind bands, m/s
MIN_STORMS, MIN_PAIRS = 5, 20                   # a table cell needs this much data, else it falls back to a coarser cell


def property_model(df, fit):
    a = two_part(df, fit, "prop_ws_imp", A, **KW)
    b = two_part(df, fit, "prop_wind_usd_imp", B, **KW) + two_part(df, fit, "prop_surge_usd", B, rows=(df.coastal == 1).to_numpy(), **KW)
    return np.minimum((a + b) / 2, 1.0)


def crop_model(df, fit):
    return two_part(df, fit, "best_ws", CROP, exposure="farm_timber_value", cap=10.0, **KW)


def cell_keys(band, tier, coastal, small, size_split):
    base = band * 1000 + tier * 100 + coastal * 10
    keys = [base + small, base] if size_split else [base]
    return keys + [band * 1000 + 900 + coastal * 10, band * 1000 + 990]


def severity(df, fit, train_col, expo, size_split):
    """Pooled share lost per cell (sum of losses / sum of value), at every fallback level."""
    d = df[fit]
    loss, e = d[train_col].to_numpy(float), d[expo].to_numpy(float)
    keys = cell_keys(d.band.to_numpy(), d.tier.to_numpy(), d.coastal.to_numpy(), d.small.to_numpy(), size_split)
    tables = []
    for k in keys:
        g = pd.DataFrame({"k": k, "L": loss, "E": e, "s": d.storm_id.to_numpy(), "pos": d[train_col].to_numpy() > 0})
        t = g.groupby("k").agg(L=("L", "sum"), E=("E", "sum"), n=("L", "size"),
                               storms=("s", lambda s: s[g.loc[s.index, "pos"]].nunique()))
        t["share"] = t.L / t.E.replace(0, np.nan)
        tables.append(t)
    return tables


def lookup(tables, band, tier, coastal, small, size_split):
    keys = cell_keys(band, tier, coastal, small, size_split)
    out = np.full(len(band), np.nan)
    for i, (t, k) in enumerate(zip(tables, keys)):
        ok = t[(t.storms >= MIN_STORMS) & (t.n >= MIN_PAIRS)].share if i < len(tables) - 1 else t.share
        out = np.where(np.isnan(out), pd.Series(k).map(ok).to_numpy(float), out)
    return np.nan_to_num(out)


def people_model(df, fit):
    t = severity(df, fit, "people_ws", "population", False)
    return lookup(t, df.band.to_numpy(), df.tier.to_numpy(), df.coastal.to_numpy(), df.small.to_numpy(), False)


def table_eal(df, fit, cty):
    """People EAL: table from the training storms x how often each county saw each cell over 1975-2025."""
    sc = pd.read_csv(DATA / "storm_history.csv", dtype={"fips": str})
    peak = sc.groupby("storm_id").wind_est_ms.transform("max")
    sc["tier"] = np.select([peak < 33, peak < 50], [0, 1], 2)
    sc["band"] = np.clip(np.searchsorted(BANDS, sc.wind_est_ms.to_numpy(), side="right") - 1, 0, len(BANDS) - 2)
    sc["coastal"], sc["small"] = sc.fips.map(cty.coastal).to_numpy(), sc.fips.map(cty.small).to_numpy()
    t = severity(df, fit, "people_ws", "population", False)
    sh = lookup(t, sc.band.to_numpy(), sc.tier.to_numpy(), sc.coastal.to_numpy(), sc.small.to_numpy(), False)
    hc = pd.Index(cty.index).get_indexer(sc.fips)
    return pd.Series(np.bincount(hc, weights=sh * cty.population.to_numpy(float)[hc], minlength=len(cty)) / SEASONS_LONG, index=cty.index)


SETUP = {"property": (property_model, "bldg_value", "prop_ws", True),
         "crop": (crop_model, "farm_timber_value", "best_ws", True),
         "people": (people_model, "population", "people_ws", False)}


HISTORY = "--history" in sys.argv


def main():
    df, cty = load()
    train, test = (df.year <= 2019).to_numpy(), (df.year >= 2020).to_numpy()
    fema = {"property": cty.fema_hrcn_bldg + cty.fema_cfld_bldg, "crop": cty.fema_hrcn_ag,
            "people": cty.fema_hrcn_people + cty.fema_cfld_people}
    tests, fem, eal_cols = [], [], {}
    for cat, (fn, expo, label, nested) in SETUP.items():
        mult = VSL_2023 if cat == "people" else 1.0
        pred, tf = fit_split(df, fn, expo, label, nested, train)
        tests.append({"model": MODEL, "category": cat, **test_scores(df, pred * mult, df[label].to_numpy(float) * mult, expo, train, test),
                      "category factors": np.round(tf, 2).tolist()})
        # default = how the round-17 run computed it: every model (table included) applied to the 2000-2024 storms on
        # 2024 values, / 25.  --history: people table x 1975-2025 storm frequency / 51 seasons instead.
        raw_eal = table_eal(df, train, cty) if (cat == "people" and HISTORY) else glm_eal(df, fn, expo, train, tf)
        eal = on_fema_value(raw_eal, cty, cat) * mult
        eal_cols[f"{cat}_eal_usd"] = eal
        fem += compare(MODEL, cat, eal, fema[cat], "hurricane + coastal flooding", cty)
        print(f"{cat}: done", flush=True)
    save("model3", tests, fem, eal_cols)


if __name__ == "__main__":
    main()
