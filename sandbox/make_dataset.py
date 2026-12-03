"""Standalone modeling dataset: only counties affected by, or within 500 km of, a hurricane in 2000-2024.

One row per storm x county pair within 500 km (2000-2024, 194 storms). That covers 2,560 of 3,109 counties; every
county with recorded hurricane damage (1,431) is among them, and the other 549 counties never had a storm within
500 km, so they are left out. Includes inputs, exposure, recorded and KNN-filled labels, and the stratified
storm folds (fold_all_r0-r2: 5 folds, whole storms, balanced by storm tier and recorded damage).
Out: data/hurricane_model_dataset.csv, data/hurricane_model_counties.csv
"""
from pathlib import Path

import pandas as pd

from round8 import prep

HERE = Path(__file__).resolve().parent
COLS = ["storm_id", "name", "year", "storm_strength", "fips", "state",
        # storm and climate conditions
        "wind_ms", "wind_cap", "wind_excess", "wind_excess_cap", "log_wind_exposure", "hours_hurricane_force", "min_dist_km",
        "log_dist_km", "right_of_track", "fwd_speed_kmh", "log_fwd_speed", "dvmax_24h", "storm_peak_wind", "log_footprint",
        # county characteristics
        "coastal", "coastal_x_wind_cap", "log_density", "pop_lat",
        # financial exposure (that year and 2024)
        "bldg_value", "farm_timber_value", "population", "bldg_value_2024", "farm_timber_value_2024", "population_2024",
        # labels (2023 dollars)
        "prop_usd", "prop_usd_imp", "prop_wind_usd", "prop_wind_usd_imp", "prop_surge_usd", "prop_rain_usd",
        "crop_usd", "people_equiv", "suspect",
        # stratified storm folds
        "fold_all_r0", "fold_all_r1", "fold_all_r2"]

if __name__ == "__main__":
    df = prep()
    out = df[COLS]
    out.to_csv(HERE / "data" / "hurricane_model_dataset.csv", index=False)
    co = out.groupby(["fips", "state"]).agg(storms_within_500km=("storm_id", "nunique"), max_wind_ms=("wind_ms", "max"),
                                            recorded_prop_usd=("prop_usd", "sum"), coastal=("coastal", "first")).reset_index()
    co["affected"] = co.recorded_prop_usd > 0
    co.to_csv(HERE / "data" / "hurricane_model_counties.csv", index=False)
    print(f"{len(out):,} pairs, {out.storm_id.nunique()} storms, {out.fips.nunique():,} counties "
          f"({co.affected.sum():,} with recorded property damage), {len(COLS)} columns")
