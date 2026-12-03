# Handoff: improve the hurricane damage model and get an unbiased damage amount

Written 2026-11-27 for a new session. Read this file, then `../PROJECT_README.md` (project overview) and
`README.md` in this folder (every experiment round, 1-10). Michael owns the hurricane part of a BC data science
capstone. Everything below is property damage unless noted.

## 1. Your goal

Produce the most accurate, **unbiased** estimate of hurricane property damage per storm x county pair, and from
it each county's expected annual loss (EAL, $ per year, 2023 dollars).

"Unbiased" here means, on storms the model never saw:
- predicted / recorded close to 1.0 **nationally and within each storm tier** (TD/TS, Cat 1-2, Cat 3+), and
- calibrated across the prediction range: mean predicted = mean recorded within each decile of predicted loss,
- without giving up ranking skill (Gini, PR-AUC) or deviance skill (Tweedie D²).

The current best models under-predict the national total (0.73-0.79x) because they badly miss major hurricanes
(about 0.63x) while over-predicting weak storms (about 1.5x). Fixing that tier imbalance is the main task.

## 2. Data

Main file: `data/hurricane_model_dataset.csv` (built by `make_dataset.py`; `fips` must be read as text).
- 97,179 rows = every storm x county pair within 500 km, 2000-2024: 194 storms, 2,560 counties.
  Every county with recorded damage is included; the 549 counties never within 500 km of a storm are left out.
- 94% of rows are $0. Katrina alone is 27% of recorded dollars, the top 3 storms 50%.
- 42 columns:
  - storm and climate: `wind_ms` (estimated peak wind at the county), `wind_cap` (held flat above 50 m/s),
    `wind_excess(_cap)` (above 17.5 m/s), `log_wind_exposure` (hours of strong wind, log), `hours_hurricane_force`,
    `min_dist_km` / `log_dist_km`, `right_of_track`, `fwd_speed_kmh` / `log_fwd_speed`, `dvmax_24h` (24 h
    intensity change), `storm_peak_wind`, `log_footprint` (storm size)
  - county: `coastal`, `coastal_x_wind_cap`, `log_density`, `pop_lat` (population-weighted latitude), `state`
  - exposure: `bldg_value`, `farm_timber_value`, `population` (that year) and `*_2024` versions (used for EAL)
  - labels: `prop_usd` (RECORDED, the truth to score against), `prop_usd_imp` (KNN-filled, used for training),
    `prop_wind_usd(_imp)`, `prop_surge_usd`, `prop_rain_usd` (damage split by NOAA event type), `crop_usd`,
    `people_equiv`, `suspect` (row flagged as hidden damage by KNN)
  - folds: `fold_all_r0`, `fold_all_r1`, `fold_all_r2` (see section 3)
- Raw source tables are in `../final/` (`storm_county.csv` has more storm variables, e.g. `vmax_at_min_ms`,
  `rmax_km_at_min`, `hours_within_100km`; `storms.csv`, `storm_tracks.csv` has hourly tracks incl. pressure).
- Labels are a lower bound: NOAA under-records, worst for crops and for 2023-24. KNN filling adds only $3.0B
  (0.7%). Do not "fix" bias by inflating predictions beyond the records without saying so.

## 3. Test design (keep it)

- Hold out WHOLE STORMS. Use the stratified folds `fold_all_r0-2`: 5 folds each, storms balanced by tier and
  recorded damage. A year-based split was unfair (labels get less complete over time); unbalanced folds once put
  7 of 15 major storms in one fold and reversed conclusions.
- Train on `prop_usd_imp`, score on `prop_usd`. Average held-out predictions over the 3 repeats.
- Every storm counts equally in training (row weight = exposure / its storm's exposure). Dollar weighting made
  weak storms 1.8x too high.
- Uncertainty: bootstrap whole storms (1,000 draws) and compare models PAIRED on the same draws. A gain counts
  only if the 95% interval of the paired difference excludes 0. Scores move a lot with which giant storms land in
  which fold (D² 0.82 on dev storms, 0.70 on all storms, ~0.4 on the locked test).
- The 60-storm locked test was opened once in round 5; it can no longer choose a model.
- **Tuning leak:** round 10 screened on repeat 0 and confirmed on repeats 0-2 of the same storms. For any new
  tuning, use nested CV (tune inside the training storms of each outer fold) or report screen and confirm
  separately. Post-hoc calibration factors must also be learned inside the training storms only.
- Also report on pairs within 300 km (`min_dist_km <= 300`: 97% of damaged pairs, 100% of dollars); far-away $0
  pairs flatter every metric (round 9).

## 4. Metrics (agreed with the team)

Helpers: `round9.make_c`, `round9.metrics` (D², bias, bias by tier, MAE county EAL, Gini, PR-AUC), storm bootstrap
in `round9.run_score` / `round10.run_confirm`.
- Tweedie deviance explained D² (power 1.5) vs one national loss ratio: main skill score.
- MAE of county EAL ($M per year, 25-season average, that year's exposure): the familiar one.
- Bias ratio predicted / recorded: total and per tier. **Primary for this task.**
- Normalized Gini of county EAL: are the dollars in the right counties.
- PR-AUC of "any damage" at the pair level (base rate 0.057).
- Add for this task: calibration by decile of predicted loss, and storm-total bias (median and spread of
  log(predicted / recorded) per storm). Note: D² is infinite if a pair with recorded damage gets exactly $0.

## 5. Where things stand (held out, all 194 storms, 3 x 5-fold)

| Model | D² | MAE EAL $M | Gini | PR-AUC | Total | TD/TS | Cat 1-2 | Cat 3+ |
|---|---|---|---|---|---|---|---|---|
| K12 (current group file) | 0.732 | 6.27 | 0.966 | 0.408 | 0.76 | 1.71 | 0.97 | 0.65 |
| Y4 hybrid (round 8) | 0.750 | 6.23 | 0.966 | 0.449 | 0.74 | 1.57 | 0.98 | 0.63 |
| Tuned hybrid (round 10) | 0.752 | 6.20 | 0.966 | 0.448 | 0.73 | 1.54 | 0.97 | 0.61 |
| LightGBM Tweedie (p 1.2, 7 leaves) | 0.726 | 5.21 | 0.978 | 0.420 | 1.02 | 2.08 | 1.92 | 0.67 |
| XGBoost Tweedie (p 1.3, depth 3) | 0.738 | 5.80 | 0.962 | 0.429 | 0.81 | 1.20 | 0.91 | 0.77 |
| Tree two-part + by-type | 0.741 | 5.46 | 0.970 | 0.424 | 0.62 | 1.05 | 0.96 | 0.48 |
| **Ensemble: average of the 4 above** | **0.765** | 5.33 | 0.974 | **0.453** | 0.79 | 1.47 | 1.19 | 0.63 |

All differences from Y4 are inside the noise, except the tree two-part's lower MAE. Definitions:
- K12 = average of (A) logistic chance x gamma GLM share lost on `wind_cap, coastal_x_wind_cap, log_dist_km,
  coastal, pop_lat` and (B) the same two-part GLM fit separately to wind, surge (coastal only) and rain damage on
  `capped()` inputs, summed. Code: `round8.k12`, `lib.two_part`.
- Y4 = K12 with A's logistic replaced by XGBoost on 11 inputs (`round8.RICH`). Code: `round10.hybrid`.
- Most important inputs (gain): hours of strong wind 44-57%, peak county wind 23-29%, then distance, storm peak
  wind, latitude, density. Latitude lowers share lost (northern counties lose less at the same wind).

## 6. What has been tried (do not repeat without a new angle)

Worked: two-part model; predicting share of value lost with storm-equal weights; wider labels (surge/flood/wind
records); wind capped at 50 m/s (cap level matters: 45 -> majors 0.57x, 55 -> 1.40x); latitude; averaging
models; extra storm inputs for the "any damage" step.

Tied or worse: GAM; LightGBM/XGBoost alone (tier imbalance); one-equation Tweedie GLM (p sensitive, totals 1.9x);
Emanuel damage curve; storm random effects (3x too high); asymmetric wind; region / cluster inputs; reporting-era
inputs; dollar weights; lognormal size (mean overshoots 5-11x); learned stacking weights (unstable); training only
on in-range or damaged counties (round 9); XGBoost min_child_weight < 10 (overfits on tiny loss-ratio hessians).

**Tier correction** (one factor per storm tier, learned on training storms; `lib.predict` with
`rescale="storm_strength"`): balanced tiers on dev storms but on the locked test pushed totals to 1.64x. It has
not been tried on the all-storm folds with the current models, nested. That is the obvious first experiment.

## 7. Suggested plan (ranked)

1. **Post-hoc calibration, nested.** Inside each outer fold, get inner-CV predictions on the training storms, then
   learn a correction and apply it to the held-out storm. Candidates: (a) one factor per tier, shrunk toward 1;
   (b) isotonic or log-linear recalibration of predicted storm totals vs recorded storm totals (corrects the "big
   storms low, small storms high" pattern directly); (c) per-decile calibration of pair-level predictions.
   Judge by bias per tier and calibration slope, with D² and Gini as guardrails. The tier is known for a new storm
   (it is from the track), so using it is fair.
2. **Storm-level features for giants.** The misses are rain and surge driven (Harvey: $63B recorded, $3.6B
   predicted; Katrina surge). Try from data already here: `hours_within_100km`, slow forward speed x hours
   (stalling = rain), storm size x coastal, minimum central pressure from `storm_tracks.csv` (surge proxy),
   `rmax_km_at_min`. Add them to the size step and the surge/rain members, not only the classifier.
3. **Ensemble re-weighting for bias.** The ensemble members err in opposite directions by tier (LightGBM high on
   weak storms, tree two-part low on majors). Choose fixed weights, nested, to minimize tier bias subject to D²
   not dropping. Prefer few members and simple weights.
4. **Storm-level uncertainty.** Add a shared storm shock so intervals on storm totals cover; the round 8 gamma
   two-part covered only 44% of storm totals at its nominal 80%.
5. Only after bias is fixed, rebuild the group EAL file (`export_eal.py`, same output columns) with the chosen
   model, and rerun `best_model_report.py` / `fema_stats.py` for the FEMA comparison.

## 8. How to run and practical notes

    cd "<project folder>/Hurricane Data Pipeline"
    python3 sandbox/make_dataset.py          # rebuild the dataset (from sandbox/data/table.csv + knn_stats.csv)
    python3 sandbox/round10.py screen 140    # pattern: cached per config, rerun until it prints
    python3 sandbox/round10.py confirm 140

- Reuse `round8.py` (model pieces: `two_part`, `by_type`, `size_glm`, `storm_weights`, `recalibrate`),
  `round9.py` (metrics, scoring sets), `round10.py` (tuning loop with caching and time budgets).
- Use `n_jobs=2` for LightGBM/XGBoost: 4 threads oversubscribed the 4-core machine (2x slower).
- Commands may be cut at about 3 minutes and background jobs do not survive. Cache every fold's predictions
  to `sandbox/data/round11/` and give scripts a time budget so they can be rerun to continue.
- Deletion in the folder may be blocked; write new files instead of deleting.
- Put new work in `sandbox/round11.py` and add a "Round 11" section to `sandbox/README.md` (setup, table, bullets,
  recommendation), as in earlier rounds. Do not edit `pipeline/`, `final/` or `source/`.
- Dollars are 2023 dollars. FEMA comparison numbers (for context only, FEMA is another model, not truth):
  our total EAL $13.9B/yr vs FEMA $11.9B; property 1.13x, crop 2.2x, people 1.1x.

## 9. Deliverable for this handoff

- A model whose held-out predicted / recorded is within about 0.9-1.1 nationally and per tier, with D² no worse
  than about 0.73 and Gini about 0.96, all with storm-bootstrap intervals.
- `results/round11_*.csv`, a summary chart, the README section, and a short note for Michael: which model, how
  biased it is per tier and decile, how it compares with Y4 and the ensemble, and what remains (labels are a lower
  bound; giants still the main error).
