

# ============================================================================ model 2
MODEL = "2. FEMA-like model"
A = ["wind_cap55", "coastal_x_wind_cap55", "log_dist_km", "coastal", "pop_lat", "log_pop"]
B = ["wind_cap55", "wind_excess_cap55", "coastal_x_wind_cap55", "log_wind_exposure", "log_dist_km", "coastal", "log_density", "log_pop"]
CROP = ["wind_cap55", "wind_excess_cap55", "coastal_x_wind_cap55", "log_wind_exposure", "log_dist_km", "coastal", "pop_lat", "late",
        "log_h100", "log_fwd_speed", "forest_share", "crop_share", "log_pop"]
LAT = ["wind_cap", "coastal_x_wind_cap", "log_dist_km", "coastal", "pop_lat"]
KW = {"beta": 0.5, "size_only": ["log_pop"]}


def property_model(df, fit):
    return np.minimum((two_part(df, fit, "prop_hur", A, **KW) + two_part(df, fit, "prop_hur", B, **KW)) / 2, 1.0)


def crop_model(df, fit):
    return two_part(df, fit, "crop_hur", CROP, exposure="farm_timber_value", cap=10.0, **KW)


def people_model(df, fit):
    return two_part(df, fit, "people_hur", LAT, exposure="population", cap=1.0)


SETUP = {"property": (property_model, "bldg_value", "prop_hur", True),
         "crop": (crop_model, "farm_timber_value", "crop_hur", True),
         "people": (people_model, "population", "people_hur", False)}


def main():
    df, cty = load()
    train, test = (df.year <= 2019).to_numpy(), (df.year >= 2020).to_numpy()
    fema = {"property": cty.fema_hrcn_bldg, "crop": cty.fema_hrcn_ag, "people": cty.fema_hrcn_people}
    tests, fem, eal_cols = [], [], {}
    for cat, (fn, expo, label, nested) in SETUP.items():
        mult = VSL_2023 if cat == "people" else 1.0
        pred, tf = fit_split(df, fn, expo, label, nested, train)
        tests.append({"model": MODEL, "category": cat, **test_scores(df, pred * mult, df[label].to_numpy(float) * mult, expo, train, test),
                      "category factors": np.round(tf, 2).tolist()})
        eal = on_fema_value(glm_eal(df, fn, expo, train, tf), cty, cat) * mult
        eal_cols[f"{cat}_eal_usd"] = eal
        fem += compare(MODEL, cat, eal, fema[cat], "hurricane", cty)
        print(f"{cat}: done", flush=True)
    save("model2", tests, fem, eal_cols)


if __name__ == "__main__":
    main()
