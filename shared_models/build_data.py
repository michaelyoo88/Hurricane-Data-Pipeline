"""Build the small, self-contained inputs for the shared notebooks from the project folders.

    python3 shared_models/build_data.py

Writes shared_models/data/:
  model_data.csv                  one row per storm x county within 500 km, 2000-2024 (sandbox dataset + a few
                                  storm and farm columns from final/)
  counties.csv                    county population, location, FEMA NRI hurricane values, region
  cpi_monthly.csv                 US CPI (FRED CPIAUCSL), for the value of a statistical life in 2023 dollars
  rma_hurricane_county_month.csv  USDA RMA crop-insurance indemnity coded hurricane / tropical storm / depression,
                                  per county x year x month of loss, 2023 dollars
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "data"
OUT.mkdir(exist_ok=True)

df = pd.read_csv(ROOT / "sandbox" / "data" / "hurricane_model_dataset.csv", dtype={"fips": str})
sc = pd.read_csv(ROOT / "final" / "storm_county.csv", dtype={"fips": str},
                 usecols=["storm_id", "fips", "month", "hours_within_100km"])
st = pd.read_csv(ROOT / "final" / "storms.csv", usecols=["storm_id", "min_pmin_mb"])
cy = pd.read_csv(ROOT / "final" / "county_year.csv", dtype={"fips": str},
                 usecols=["fips", "year", "crop_value_usd2023", "forest_value_usd2023"])
df = df.merge(sc, on=["storm_id", "fips"], how="left").merge(st, on="storm_id", how="left") \
       .merge(cy, on=["fips", "year"], how="left")
df.to_csv(OUT / "model_data.csv", index=False)

c = pd.read_csv(ROOT / "final" / "counties.csv", dtype={"fips": str})
reg = pd.read_csv(ROOT / "sandbox" / "results" / "best_vs_fema_counties.csv", dtype={"fips": str})[["fips", "region"]]
keep = ["fips", "state", "county_name", "population", "pop_lat", "pop_lon", "coastal", "nri_hrcn_afreq",
        "nri_hrcn_exp_bldg_usd2023", "nri_hrcn_hlr_bldg", "nri_hrcn_eal_bldg_usd2023",
        "nri_hrcn_exp_ag_usd2023", "nri_hrcn_hlr_ag", "nri_hrcn_eal_ag_usd2023",
        "nri_hrcn_exp_pop", "nri_hrcn_hlr_pop", "nri_hrcn_eal_pope_usd2023", "nri_hrcn_eal_total_usd2023"]
c[keep].merge(reg, on="fips", how="left").to_csv(OUT / "counties.csv", index=False)

import shutil
shutil.copy(ROOT / "source" / "cpi_monthly.csv", OUT / "cpi_monthly.csv")
cpi = pd.read_csv(ROOT / "source" / "cpi_monthly.csv", parse_dates=["observation_date"])
cpi = cpi.groupby(cpi.observation_date.dt.year).CPIAUCSL.mean()
r = pd.read_csv(ROOT / "analysis" / "cache" / "rma_indemnities_2000_2024.csv.gz",
                dtype={"state_code": str, "county_code": str, "month_loss": str}, low_memory=False)
r = r[r.cause.isin(["Hurricane/Tropical Depression", "Hurricane", "Tropical Depression", "Tropical Storm"])].copy()
r["year"] = r.year_loss.fillna(r.commodity_year).astype(int)
r["month"] = pd.to_numeric(r.month_loss, errors="coerce")
r["fips"] = r.state_code.str.zfill(2) + r.county_code.str.zfill(3)
r["usd"] = r.indemnity * cpi[2023] / r.year.map(cpi)
r.groupby(["fips", "year", "month"]).usd.sum().reset_index().to_csv(OUT / "rma_hurricane_county_month.csv", index=False)
print("wrote", sorted(p.name for p in OUT.iterdir()))
