# source_code: hurricane EAL, end to end

A readable version of the code behind our hurricane results. It goes from the raw downloads to the paper's
numbers and figures in five notebooks. It reproduces the current `final_models/` code exactly. The random seed
is 42 (`SEED` in `hurricane_helpers.py`); only model 2's inner storm folds use randomness.

## Run order

| Notebook | What it does | Writes |
|---|---|---|
| `01_data_preparation.ipynb` | raw files → storm × county table: Connecticut crosswalk, counties + FEMA, Census, USDA, storm tracks, wind per county, NY Fed damage records, matching records to storms, features, KNN imputation, train/test split | `data/model_data.csv`, `data/counties.csv`, `data/county_year_2020_2024.csv` |
| `02_model1_naive_baseline.ipynb` | Model 1: each county's average 2000–2019 loss rate × FEMA's value at risk | `outputs/model1_*.csv` |
| `03_model2_hurricane_glm.ipynb` | Model 2: two-part GLM (ridge logistic × gamma GLM) for property, crop and people; test scores, classification scores, test-years and all-years EAL vs FEMA | `outputs/model2_*.csv` |
| `04_baselines.ipynb` | no-damage, wind-rule, national-average-share, flat-loss-ratio and history baselines | `outputs/baseline_*.csv` |
| `05_visualizations.ipynb` | three region heatmaps: ours ÷ FEMA (2000–24), ours ÷ FEMA (test storms 2020–24), FEMA ÷ recorded (2000–24) | `figures/*.png` (+ the numbers as `.csv`) |

`hurricane_helpers.py` holds every setting (years, distances, wind thresholds, seed) and the shared functions
(wind model, inflation, the two-part GLM, scores, FEMA comparison). Run the notebooks in order from this folder.
Notebook 01 takes about a minute; the whole set takes a few minutes on a laptop with 8 GB of RAM.

## Setup

```
pip install numpy==2.2.6 pandas==2.3.3 scipy==1.18.1 scikit-learn==1.10.0 matplotlib==3.11.2 jupyter
```

Tested with Python 3.13. pandas 3 changes some defaults, so keep pandas 2.3.

## Raw data (not in git)

Put these files in `source/` at the repository root (next to `source_code/`). Details and download dates are in
`../SOURCES.md`.

| File in `source/` | Source |
|---|---|
| `nri_counties.csv` | FEMA National Risk Index v1.20, All Counties table: https://hazards.fema.gov/nri/data-resources |
| `hurdat2_atlantic.txt` | NOAA NHC HURDAT2 Atlantic best tracks: https://www.nhc.noaa.gov/data/ |
| `nyc_fed_losses.csv` (or `.csv.gz`) | NY Fed, Losses from Natural Disasters: https://www.newyorkfed.org/research/policy/natural-disaster-losses |
| `cenpop2020_county.txt` | Census 2020 centers of population, county: https://www2.census.gov/geo/docs/reference/cenpop2020/county/CenPop2020_Mean_CO.txt |
| `ct_cou_to_cousub_crosswalk.txt` | Census Connecticut county-to-town crosswalk: https://www2.census.gov/geo/docs/reference/ct_change/ |
| `cpi_monthly.csv` | FRED CPIAUCSL (CPI-U): https://fred.stlouisfed.org/series/CPIAUCSL |
| `Housing_2000_2010.csv`, `Housing_2010_2020.xlsx`, `Housing_2020_2025.xlsx` | Census county housing unit estimates: https://www.census.gov/programs-surveys/popest/data/data-sets.html |
| `population2000_2010.csv` | Census county population 2000–2010: https://www.census.gov/data/datasets/time-series/demo/popest/intercensal-2000-2010-counties.html |
| `population2010_2020.xlsx` | Census county population 2010–2020: https://www.census.gov/data/datasets/time-series/demo/popest/intercensal-2010-2020-counties.html |
| `population2020_2025.xlsx` | Census county population 2020–2025: https://www.census.gov/data/datasets/time-series/demo/popest/2020s-counties-total.html |
| `USDA_farmvalue.csv`, `USDA_cropvalue.csv`, `USDA_forestproduct.csv` | USDA NASS Quick Stats, Census of Agriculture, county level, 2002–2022: https://quickstats.nass.usda.gov (data items in `../SOURCES.md`) |

## Key results (2023 dollars, $M per year)

| | Property | Crop | People | Total |
|---|---|---|---|---|
| Model 2, test storms 2020–24 | 17,081 | 1,882 | 726 | 19,688 |
| FEMA NRI | 10,993 | 443 | 653 | 12,089 |
| Recorded 2020–24 | 10,681 | 453 | 529 | 11,663 |
| Model 2, all storms 2000–24 | 9,424 | 831 | 444 | 10,699 |
| Model 1 (history) | 8,979 | 586 | 736 | 10,301 |

## Notes

- FEMA's EAL is converted with the 2023/2024 annual CPI ratio (0.9713), while FEMA's value at risk is converted
  with the December-2024 CPI. This copies the original code.
- The saved `final_models/outputs/` CSVs came from an earlier run and differ in the 4th digit (e.g. property
  D² 0.7678 vs 0.7679, crop TD/TS multiplier 0.03 vs 0.04). Rerunning `final_models/model2_fema_like_glm.py`
  today gives the same numbers as these notebooks.
- `data/` is not committed (30 MB); notebook 01 rebuilds it.
