"""Build the inputs of the three final models from the project folders (run once, or when the pipeline changes).

    python3 final_models/build_data.py

Writes final_models/data/:
  model_data.csv          one row per storm x county within 500 km, 2000-2024 (97,179 rows): model inputs, value at
                          risk, and the damage labels (y) used by the models. Built with the sandbox loaders
                          (round11_explain -> round11_crop -> round13 -> round14 -> round15 -> round17), so the
                          rows and values are exactly the ones the original runs used.
  counties.csv            one row per county (3,109): region, size, 2024 value at risk, FEMA NRI v1.20 hurricane and
                          coastal-flooding EAL (2023 $) and FEMA's hurricane exposure.
  county_year_2020_2024.csv  value at risk per county and year 2020-2024 (for the naive baseline's test).
  storm_history.csv       every storm x county passage 1975-2025 within 500 km (for the people table's frequency).
Damage labels in model_data.csv (2023 $, NY Fed / NOAA records matched to a storm; $0 where nothing was recorded):
  prop_hur, crop_hur, people_hur   records filed as Hurricane / Tropical Storm / Tropical Depression (FEMA's hurricane
                                   hazard). people = direct deaths + injuries / 10.
  prop_ws, prop_ws_imp             wind-type + surge records (prop_ws_imp = with KNN fill, used for training)
  prop_wind_usd_imp, prop_surge_usd  the two parts of prop_ws_imp
  best_ws                          max(NOAA wind + surge crop damage, crop-insurance payout coded hurricane)
  people_ws                        deaths + injuries / 10 from wind + surge records
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "data"
OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT / "sandbox"))
import round12 as R12, round15 as R15, round17 as R17   # noqa: E402

df = R17.load()
cols = ["storm_id", "name", "year", "fips", "storm_strength", "tier", "wind_ms", "wind_cap", "coastal_x_wind_cap",
        "wind_cap55", "wind_excess_cap55", "coastal_x_wind_cap55", "log_wind_exposure", "log_dist_km", "coastal",
        "pop_lat", "log_density", "log_pop", "late", "log_h100", "log_fwd_speed", "forest_share", "crop_share", "band",
        "small", "population", "bldg_value", "farm_timber_value", "population_2024", "bldg_value_2024",
        "farm_timber_value_2024", "prop_usd", "prop_hur", "crop_hur", "people_hur", "prop_ws", "prop_ws_imp",
        "prop_wind_usd_imp", "prop_surge_usd", "best_ws", "people_ws"]
df[cols].to_csv(OUT / "model_data.csv", index=False)

cty = R12.counties()
F = R15.fema().reindex(cty.index).fillna(0)
c0 = pd.read_csv(ROOT / "final" / "counties.csv", dtype={"fips": str}).set_index("fips").reindex(cty.index)
c = pd.DataFrame({"county": cty.county, "state": cty.state, "region": cty.region, "coastal": cty.coastal, "small": cty.small,
                  "population": cty.population, "bldg_value": cty.bldg_value, "farm_timber_value": cty.farm_timber_value,
                  "fema_hrcn_bldg": F.hrcn_bldg, "fema_hrcn_ag": F.hrcn_ag, "fema_hrcn_people": F.hrcn_pe,
                  "fema_cfld_bldg": F.cfld_bldg, "fema_cfld_people": F.cfld_pe,
                  "fema_exp_bldg": c0.nri_hrcn_exp_bldg_usd2023.fillna(0), "fema_exp_ag": c0.nri_hrcn_exp_ag_usd2023.fillna(0),
                  "fema_exp_pop": c0.nri_hrcn_exp_pop.fillna(0)}, index=cty.index)
c.index.name = "fips"
c.to_csv(OUT / "counties.csv")

cy = pd.read_csv(ROOT / "final" / "county_year.csv", dtype={"fips": str})
cy["farm_timber_value"] = cy.farm_value_usd2023.fillna(0) + cy.forest_value_usd2023.fillna(0)
cy = cy[cy.year.between(2020, 2024)].rename(columns={"bldg_value_usd2023": "bldg_value"})
cy[["fips", "year", "bldg_value", "farm_timber_value", "population"]].to_csv(OUT / "county_year_2020_2024.csv", index=False)

sc = pd.read_csv(ROOT / "final" / "storm_county.csv", dtype={"fips": str}, usecols=["storm_id", "fips", "year", "wind_est_ms"])
sc[sc.fips.isin(cty.index)].to_csv(OUT / "storm_history.csv", index=False)
print("wrote", sorted(p.name for p in OUT.iterdir()))
