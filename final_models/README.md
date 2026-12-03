# Final models (presentation set)

Three self-contained scripts, one per model. Each trains, tests and writes its own CSVs (seed 42, deterministic).
Models 2 and 3 share the same data prep, including a KNN fill of suspicious $0 records (see Design). With `--no-knn`,
model 2 reproduces `sandbox/results/round17_*.csv` exactly; model 1 always does.

| Script | Model | Damage definition (y) | Compared with |
|---|---|---|---|
| `model1_naive_baseline.py` | Average 2000-2019 loss rate per county (zeros included), no fitting | Hurricane / TS / TD records | FEMA Hurricane EAL |
| `model2_fema_like_glm.py` | Two-part GLMs (P(damage) x share lost), category multipliers | Hurricane / TS / TD records | FEMA Hurricane EAL |
| `model3_best_wind_surge.py` | Wind + surge GLMs; people = frequency x severity table | Wind + surge records (no rain flooding) | FEMA Hurricane + Coastal Flooding EAL |

Every model predicts property, crop and people (deaths + injuries/10, x FEMA's value of a statistical life, 2023 $).
Full feature lists and method details are in each script's docstring.

## Run
```
python3 final_models/model1_naive_baseline.py     # seconds
python3 final_models/model2_fema_like_glm.py      # ~2-3 min
python3 final_models/model3_best_wind_surge.py    # ~2-3 min
```
Needs numpy, pandas, scipy and scikit-learn. Re-create `data/` from the pipeline with `python3 final_models/build_data.py`
(this is the only file that reads `final/` and `sandbox/`).

## Data (`data/`)
- `model_data.csv`: one row per storm x county pair within 500 km, 2000-2024 (97,179 rows, 194 storms). Hazard features,
  values at risk (event year and 2024), and all damage labels. No recorded damage = $0.
- `counties.csv`: county attributes, region, FEMA NRI EAL and FEMA value at risk (2023 $).
- `county_year_2020_2024.csv`: county value at risk by year for the baseline's test.
- `storm_history.csv`: 1975-2025 storm x county passages (only used by `model3 --history`).

## Design
- **Split:** train on 2000-2019 storms (148), test on 2020-2024 storms (46). Category multipliers are learned inside the
  training storms only (5 inner folds, seed 42).
- **EAL:** each model is fitted on 2000-2019 damage, applied to every 2000-2024 storm on 2024 values, and divided by 25.
  The baseline uses its 2000-2019 rate directly. The county loss rate is then priced on FEMA's own value at risk, so the
  comparison is on FEMA's denominator.
- **KNN fill (models 2 and 3, same rule for property, crop, people):** a $0 record is filled when wind >= 25 m/s and
  at least half of the 10 most similar counties hit by the same storm recorded damage; fill = neighbours' share with
  damage x their median share lost x value at risk. Train on filled labels, score on recorded. Filled rows are listed in
  `outputs/modelN_knn_filled.csv`. `--no-knn` turns it off.
- **Model 3 people:** the round-17 run applied the table to the 2000-2024 storms, the same way as the GLMs; the scripts
  do the same by default. `--history` uses 1975-2025 storm frequency (51 seasons) instead: people EAL is lower than the default
  (it was $1,102M vs $1,249M before the KNN fill).

## Outputs (`outputs/`, per model)
- `modelN_test_2020_2024.csv`: D² (storm x county pairs), bias overall / by storm category / by county size, Gini.
- `modelN_vs_fema.csv`: our EAL vs FEMA, all / by region / by county size.
- `modelN_eal_by_county.csv`: county EAL in $ for property, crop and people.
- `modelN_knn_filled.csv` (models 2, 3): every row the KNN fill changed, with the amount added.

## Headline (EAL vs FEMA, $M/yr)
| | Model 1 | Model 2 | Model 3 |
|---|---|---|---|
| Property | 8,979 (0.82) | 9,421 (0.86) | 19,493 (1.64) |
| Crop | 586 (1.32) | 831 (1.88) | 932 (2.10) |
| People | 736 (1.13) | 444 (0.68) | 1,301 (1.80) |
