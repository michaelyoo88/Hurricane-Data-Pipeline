# Hurricane models: shareable notebooks

Three self-contained notebooks, one per model. Each loads the data, trains, tests on storms it never saw, builds
county expected annual loss (EAL), and compares with FEMA's National Risk Index. No project code is imported; all
helper functions are inside each notebook (the first "Shared helpers" section is identical in all three).

| Notebook | Model | Purpose |
|---|---|---|
| `model1_fema_replica.ipynb` | FEMA's method (exposure x hits per year x credibility-blended loss ratio) run on our storms | Measures the flaws of FEMA's method against recorded damage. Settings (hit threshold, blending levels, ...) at the top |
| `model2_property_explainable.ipynb` | Two-part GLM for property damage (wind, surge, rain), category multipliers | Our explainable property model and its EAL vs FEMA |
| `model5_crop.ipynb` | Two-part GLM for crop + timber damage on NOAA + crop-insurance labels | Our crop model and its EAL vs FEMA agriculture EAL (rural focus) |
| `group_model_K12_property_crop_people.ipynb` | The current group-file model (K12 property + crop + people, KNN-filled labels) | Reproduces `hurricane_eal_by_county.csv` exactly: all three parts, total EAL, FEMA comparison (crop 2.2x FEMA) |

## Run
1. `pip install numpy pandas jupyter` (Python 3.9+; nothing else is needed).
2. Open a notebook from this folder and Run All. Each takes under a minute. Outputs are saved in the notebooks.
3. The `data/` folder holds everything the notebooks read (built by `build_data.py` from the project's `final/`,
   `sandbox/` and `analysis/` folders; rerun it only if those change):
   - `model_data.csv`: one row per storm x county within 500 km, 2000-2024 (97,179 rows, 194 storms); `fips` is text
   - `counties.csv`: county population, location, region, FEMA NRI hurricane values
   - `rma_hurricane_county_month.csv`: USDA crop-insurance hurricane indemnity by county and month, 2023 dollars

## Test design (same in every notebook)
- Whole storms held out: 3 repeats x 5 folds (`fold_all_r0-2`, storms balanced by category and damage). Results
  are averaged over the 3 repeats.
- Trained on KNN-filled labels, scored on recorded damage. Every storm counts equally in training.
- Anything learned after fitting (category multipliers) is learned inside the training storms only (inner folds).
- Bias = predicted / recorded (1 = unbiased). Intervals: 1,000 resamples of whole storms.
- Dollars are 2023 dollars. Recorded damage is a lower bound (NOAA under-records, most for crops and 2022-24).

Background and every modelling decision: `../sandbox/README.md` (Round 11) and `../sandbox/ROUND11_DECISIONS.md`.
