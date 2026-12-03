# Sandbox: model experiments (property damage)

Separate work area. Nothing here changes `pipeline/` or `models/`. Plain numpy / pandas, except the
LightGBM challenger (needs `pip install lightgbm`).

## How to run (from the project folder)

    python3 sandbox/make_table.py            # table + splits -> sandbox/data/table.csv
    python3 sandbox/experiments.py round1a   # also round1b, round2, round3a, round3b, round4, round5
    python3 sandbox/lgbm_challenger.py dev   # LightGBM on the same dev folds
    python3 sandbox/compare.py               # finalists with bootstrap error bars (dev storms)
    python3 sandbox/lgbm_challenger.py test  # LightGBM predictions for the locked test
    python3 sandbox/final_test.py            # the locked test (run once, after CHOICE.md)

## Test design

- 194 storms, 2000-2024. Split by whole storm, stratified by storm tier and recorded damage.
- Dev: 134 storms (9 Cat 3+). All experiments use 3 x 5-fold on these, storms held out.
- Locked test: 60 storms (6 Cat 3+: Harvey, Irma, Wilma, Ivan, Milton, Idalia). Opened once, after the
  final model was written down in CHOICE.md.
- Scores: d2 = Tweedie deviance explained vs one national loss ratio; predicted / recorded in total and
  per storm tier; typical storm miss; storm rank correlation; ROC-AUC; top-10% capture; within 3x.

## What we learned on the dev storms (results/experiments.csv, finalists_dev.csv)

- Balanced folds reversed an earlier finding. The base model does not under-predict major hurricanes
  (old lopsided folds: 0.34x). It over-predicts them: 2.35x.
- Cause: the wind term grows without limit. In counties with 50+ m/s wind it predicted $414B vs $93B recorded.
- Fix that worked: hold the wind effect flat above 50 m/s. Total 0.97, tiers 1.08 / 1.20 / 0.86, d2 0.82.
  Cap level matters: 45 -> majors at 0.57x, 55 -> 1.40x.
- Small or no gain on top of the cap: right-of-track, damage-type split, tier correction, storm size.
- Hurt: storm random effect (3x too high), dollar weights (weak storms 1.8x), stacking storm + track features.
- Suspect zeros treated as missing: no gain.
- LightGBM monotone, fixed settings: d2 0.75 vs 0.82, tiers less balanced.
- Simplifying: 4 inputs (capped wind, distance, coastal, coastal x wind) score the same as 6, 7 or 9.
  Without coastal x wind, majors drop to 0.55x.

## Locked test (results/final_test.csv), 60 storms, $115.7B recorded property

| Model | d2 (95% interval) | Predicted / recorded | TD/TS | Cat 1-2 | Cat 3+ | Storm rank corr | ROC-AUC |
|---|---|---|---|---|---|---|---|
| J2 FINAL: 4 inputs | 0.38 (-0.03 to 0.78) | 1.29 | 4.1 | 1.6 | 1.2 | 0.87 | 0.92 |
| Old base (uncapped) | 0.43 (0.08 to 0.79) | 1.43 | 4.1 | 1.4 | 1.4 | 0.87 | 0.92 |
| Damage table | 0.34 (-0.37 to 0.78) | 1.42 | 7.8 | 2.3 | 1.2 | 0.87 | 0.86 |
| Capped, 7 features | 0.42 | 1.33 | 4.1 | 1.5 | 1.3 | 0.87 | 0.92 |
| Capped + right of track | 0.30 | 1.39 | 5.1 | 1.8 | 1.3 | 0.87 | 0.92 |
| Capped, by damage type | 0.43 | 1.02 | 3.5 | 1.4 | 0.9 | 0.87 | 0.92 |
| Capped + tier correction | 0.47 | 1.64 | 3.9 | 1.4 | 1.7 | 0.87 | 0.92 |
| LightGBM monotone | 0.37 (-0.09 to 0.79) | 1.18 | 6.3 | 2.7 | 0.9 | 0.87 | 0.91 |

- No model is distinguishable from another on the test: every interval overlaps. Ranking skill is identical.
- The 4-input model is as good as anything more complex, including LightGBM. That supports choosing it.
- The cap's benefit was smaller on the test (majors 1.4x -> 1.2x) than on dev (2.35x -> 0.86x).
- d2 fell from 0.82 (dev) to about 0.4 (test). The test is dominated by storms no wind model can get:
  Harvey (rain; $63B recorded, $3.6B predicted) and Milton ($1.75B recorded, $33B predicted; labels incomplete).
- Weak storms are 4x over-predicted for every model: the 44 test TD/TS storms recorded only $0.6B.

## Not solved

- Storm-to-storm error is the limit (typical storm off by 15-19x on the test). It comes from rain / surge the
  inputs do not describe and from incomplete labels, not from the model form.
- The recipe was tuned on property only. Applied as-is to crop and people it is not better than the old base
  (results/final_test_all_categories.csv); those need their own dev pass.
- One 60-storm test is a weak judge. A repeated all-storm cross-validation of the fixed final model would give
  tighter numbers (slightly optimistic, since 134 of the storms were used to choose it).

## Round 6: ideas from hurricane-loss research (2026-11-17)

The locked test was already opened in round 5, so it can no longer choose a model. Round 6 ideas were
screened on the dev storms, then checked on a FRESH 3 x 5-fold over all 194 storms (`fold_all_r*`, models
fixed in advance), with the locked test shown for context only.

    python3 sandbox/experiments.py round6      # also round6b
    python3 sandbox/compare.py round6 dev
    python3 sandbox/compare.py round6 all
    python3 sandbox/round6_summary.py          # locked test (context) + results/round6_summary.png

| Idea (source / practice) | Dev D2 | All-storm D2 | Paired diff vs J2, all storms | Verdict |
|---|---|---|---|---|
| K0 J2 reference, 4 inputs | 0.82 | 0.70 | - | - |
| K1 asymmetric wind: + half the forward speed on the right side (standard wind-field practice) | 0.82 | 0.68 | -0.021 (-0.073 to +0.024) | No gain; weak storms worse |
| K2 one-equation Tweedie GLM (insurance pricing standard) | 0.81 | 0.70 | -0.001 (-0.054 to +0.037) | Same skill, totals 1.9x too high |
| K4b Emanuel (2011) curve, thresholds fitted per coast (CLIMADA-style) + floor | 0.79 | 0.71 | +0.007 (-0.032 to +0.032) | Same skill; worse at spotting damage (ROC 0.79); weak storms 3x |
| K5 + region of the country (pooled) | 0.78 | 0.69 | -0.018 (-0.164 to +0.122) | Better typical storm, majors too low; unstable |
| K6 + latitude (vulnerability gradient) | 0.81 | 0.70 | -0.003 (-0.079 to +0.053) | Same skill, best tier balance |
| K7 + county clusters (professor's idea, k-means on county traits) | 0.81 | - | - | No gain on dev; not carried forward |
| K9 average of J2 and the damage-type model (forecast combination) | 0.82 | 0.72 | +0.015 (+0.002 to +0.025) | Small gain, real |
| K12 average of J2+latitude and the damage-type model | 0.82 | 0.73 | +0.026 (+0.000 to +0.044) | Best; small gain, real |
| K10/K11 + reporting era | 0.80 / 0.81 | - | - | No gain; not carried forward |

Locked test (context only): J2 0.38, K6 0.46, K9 0.43, K12 0.46, K4b 0.52; all intervals overlap.

- Averaging two simple models is the only idea that beat J2 by more than the noise on fresh folds.
  The gain is small (+0.02 to +0.03 D2).
- Latitude makes the tiers more balanced (northern counties lose less per unit of wind in the records).
- The physics curve, the one-equation Tweedie, asymmetric wind, regions, clusters and era all tie or lose.
- Scores move a lot between checks (D2 0.82 dev, 0.70 all storms, ~0.4 test): which giant storms fall
  in which fold matters more than any modeling choice. Every claim needs its interval.
- `_to_delete/` holds a backup copy of the table from before round 6 (identical splits); safe to delete.

## Round 7: county clusters and KNN imputation of missing damage (2026-11-17)

    python3 sandbox/knn_explore.py      # clusters, KNN neighbor stats, checks A-C
    python3 sandbox/knn_impute.py       # retrain on imputed labels, score against real records
    python3 sandbox/knn_crop_check.py   # crop flags vs USDA crop insurance claims
    python3 sandbox/knn_chart.py        # results/knn_validation.png

**Clusters** (k-means on density, value per person, farm share, coastal; k = 3 by silhouette 0.35):
rural farm counties (808), coastal counties (372), other inland (1,380). Share of strong-wind hits
(25+ m/s) with any damage record: 48% rural farm, 63% coastal, 53% inland. Rural counties record less.
As a model feature, clusters added nothing (round 6, K7).

**KNN within a storm** (10 most similar counties hit by the same storm: wind, distance, coast, density, value per person):

| Check | Neighbors | J2 model |
|---|---|---|
| A: hide a county's own record; predict whether it had damage (ROC-AUC) | 0.94 | 0.89 |
| A, strong-wind counties only | 0.83 | 0.61 |
| B: hide a damaged county's amount; rank correlation with neighbors' median ratio | 0.66 | 0.32 |

Neighbors use other counties' records from the SAME storm, so this works for filling gaps in past storms,
not for forecasting a new storm.

**Outside checks of the flags** (flag = $0 record, strong wind, half of 10 neighbors recorded damage):
- Property, old wind-only labels: flagged zeros later showed surge / flood damage 7% (25+ m/s) and 8% (33+ m/s)
  of the time, vs 4% and 1% for similar unflagged zeros.
- Crop, vs USDA crop insurance: flagged zeros had a hurricane claim 56% (17.5+ m/s) and 72% (25+ m/s) of the
  time, vs 25% and 44% unflagged.

**Effect on the model** (results/knn_impute_models.csv; scored against REAL records):
- Property: 223 zeros flagged, $3.0B imputed (0.7% of recorded). D2 0.698 -> 0.702 (all storms), 0.818 -> 0.821
  (dev); K12 0.724 -> 0.727. Inside the noise. Full vs cautious imputation, or leaving the zeros out: the same.
- Crop: only 118 flagged, $13M imputed, vs $16.3B recorded. Insurance paid in 25% of farm + strong-wind
  pairs where NOAA shows $0 (about 1,800 pairs), but most sit in storms where neighbors ALSO show $0,
  so KNN cannot see them.

**Takeaway:** KNN is good at finding hidden damage (2x+ enrichment, confirmed by two outside sources), but
the gaps it can fill are small in dollars. Most missing damage is missing for whole storms or whole areas,
which a same-storm neighbor method cannot detect. Useful as a documented data-quality step and as evidence
that labels are a lower bound; not a performance fix.

## Round 8: five model families on the agreed error metrics (2026-11-18)

    python3 sandbox/round8.py fit            # held-out predictions -> data/round8/*.npz (optionally list model codes, e.g. fit G4 Y1)
    python3 sandbox/round8.py score 130      # bootstrap in chunks (cached per model); rerun until the table prints

Metrics agreed for the class: **MAE of county EAL** ($M/yr, 2,560 counties), **bias ratio** (total and by
storm tier), **normalized Gini** of county EAL, **PR-AUC** (any damage, storm x county), **Tweedie D²** (p = 1.5).
Same design as rounds 6-7: 3 x 5-fold over all 194 storms, trained on KNN-filled labels, scored against recorded
damage; 1,000 storm bootstrap draws, PAIRED difference vs R0 (K12, the current model). Settings fixed in advance.
Out: results/round8_metrics.csv (all metrics + intervals), round8_summary.png, round8_stack_weights.csv.

| Model | D² | MAE EAL $M | Gini | PR-AUC | Bias (TS / C1-2 / C3+) | Real difference vs K12 |
|---|---|---|---|---|---|---|
| R0 K12 (current) | 0.732 | 6.27 | 0.966 | 0.408 | 0.76 (1.71 / 0.97 / 0.65) | - |
| T5 Tweedie GLM, 7 capped inputs, recalibrated | 0.746 | 7.32 | 0.964 | 0.425 | 1.04 (3.94 / 1.69 / 0.70) | PR-AUC better, MAE worse |
| G4 LightGBM p=1.3, 15 leaves, recalibrated | 0.712 | 4.96 | 0.980 | 0.419 | 0.93 (1.83 / 1.69 / 0.63) | none (all ties) |
| Y4 Hybrid (XGBoost chance x gamma size) + by-type | 0.750 | 6.23 | 0.966 | 0.449 | 0.74 (1.57 / 0.98 / 0.63) | PR-AUC better (+0.04) |
| D0 Two-part gamma with full distribution | 0.708 | 6.93 | 0.960 | 0.386 | 0.91 (2.02 / 1.08 / 0.81) | MAE, PR-AUC worse |
| D2 Two-part lognormal, modeled spread | 0.697 | 27.2 | 0.966 | 0.423 | 4.68 | MAE much worse |
| E2 Equal average: K12 members + hybrid | 0.745 | 6.45 | 0.965 | 0.433 | 0.80 (1.72 / 1.01 / 0.69) | D² and PR-AUC better, MAE worse (+0.03 to +0.47) |
| E3 Stacked, learned weights (nested CV) | 0.752 | 6.19 | 0.973 | 0.443 | 0.90 (2.05 / 1.31 / 0.71) | PR-AUC better |

- **Dollars: no family beats K12 beyond the noise.** D² and county-EAL MAE intervals overlap for every
  sensible model. LightGBM has the best point MAE (4.96 vs 6.27) and Gini (0.98), but the intervals are wide and
  Cat 1-2 storms run 1.4-1.7x high.
- **Spotting damage is where the real gain is.** A tree classifier on the richer inputs (track, storm size,
  intensity change) lifts PR-AUC by +0.03 to +0.04 (Y1, Y4, E2, E3). It comes from the inputs: the same XGBoost
  on the 4 + latitude inputs (Y3) gains nothing.
- **Tweedie GLM is sensitive to its power:** p = 1.8 blows up (totals 14x), p = 1.2 ties, p = 1.5 needs a
  total recalibration and still loses on MAE and Gini with the 4 + latitude inputs.
- **Distributional:** the lognormal's mean exp(m + s²/2) overshoots 5-11x (large spread); recalibrating fixes
  totals but wrecks D². The gamma two-part's 10-90% band holds 91% of damaged rows (close to the 80% target, a bit wide),
  but only **44% of storm totals**: rows within a storm are treated as independent, so the storm-to-storm
  uncertainty (the main error source) is missing. A shared storm-level shock is needed before intervals can be reported.
- **Stacking:** learned weights jump between folds (LightGBM 0.07-0.98, hybrid 0.02-0.84) and score the same as
  an equal average. Prefer the simple average.
- **Candidate upgrade: Y4** = K12 with member 1's logistic chance swapped for XGBoost on the rich inputs.
  Same dollars (D² 0.750, MAE 6.23, same tiers), clearly better at spotting damage. Only one piece changes.

## Round 9: train only on relevant counties (2026-11-25)

    python3 sandbox/round9.py fit
    python3 sandbox/round9.py score 150      # rerun until the table prints (bootstrap cached per model)

Team suggestion: counties far from hurricanes are easy $0s that may skew training and inflate scores. K12 and Y4
retrained on filtered TRAINING storms only (filters use nothing from held-out storms), with excluded pairs either
still predicted by the model or set to $0. Scored on all pairs within 500 km AND on pairs within 300 km
(52k pairs: 97% of damaged pairs, 100% of recorded $). Out: results/round9_metrics.csv, round9_county_confusion.csv,
round9_summary.png. D² is not defined for the $0 rule (a damaged pair given exactly $0 has infinite deviance).

| Train on (K12) | D² all / 300 km | MAE EAL $M (excluded = $0) | PR-AUC | Verdict |
|---|---|---|---|---|
| All pairs within 500 km (current) | 0.732 / 0.666 | 6.27 | 0.408 | - |
| Within 300 km | 0.720 / 0.670 | 6.29 | 0.411 | tie / slightly worse |
| Within 200 km | 0.702 / 0.669 | 6.28 | 0.405 | worse on all pairs |
| 17.5+ m/s wind | 0.610 / 0.626 | 6.65 | 0.363 | clearly worse; weak storms 5x high |
| Damaged counties (recorded or KNN) | 0.729 / 0.668 | 6.22 | 0.395 | MAE, Gini slightly better (real, tiny) |
| Damaged counties OR within 300 km | 0.736 / 0.666 | 6.27 | 0.408 | same as current |

Y4 shows the same pattern (current 0.750, best filter 0.753, damaged counties MAE 6.19 vs 6.23).

- **Dropping far pairs from training does not help the dollar model.** Far pairs are where the model learns
  "far away = no damage"; without them it over-predicts weak storms (17.5+ m/s filter: TD/TS 5x).
- **Damaged-county filter + $0 elsewhere** is the only small real gain (MAE -0.05M, Gini +0.002). It hard-codes
  under-reporting, though: counties NOAA never records get $0 forever.
- **The suggestion matters for REPORTING.** Scored on in-range pairs, D² drops from 0.73 to 0.67: easy far zeros
  were flattering it. County confusion on the 2,382 counties within 300 km of some storm (K12, cutoff 0.5):
  accuracy 84% vs 59% naive, recall 88%, precision 86%.
- The damaged-county rule's county matrix (precision 99.6%) is near-circular: a county with no damage in any
  training storm is set to $0, which is almost the same as its label. Do not report it as model skill.
- Recommendation: keep training on all pairs within 500 km; report metrics on the within-300 km set.

## Round 10: standalone dataset + ML tuning (2026-11-25)

    python3 sandbox/make_dataset.py          # data/hurricane_model_dataset.csv, data/hurricane_model_counties.csv
    python3 sandbox/round10.py screen 140    # rerun until it prints (each config cached)
    python3 sandbox/round10.py confirm 140   # rerun until it prints
    python3 sandbox/round10.py chart

**Dataset.** Only counties affected by, or within 500 km of, a 2000-2024 hurricane: 2,560 counties, 97,179 storm x
county pairs, 42 columns (storm/climate inputs, county traits, exposure, recorded + KNN labels, stratified folds).
Every county with recorded damage is inside 500 km, so this is the same population the models already used, now
as one self-contained file.

**Tuning.** 87 configurations screened on fold repeat 0 (D² on all pairs): LightGBM Tweedie (36), XGBoost Tweedie
(20), tuned hybrid classifier (16), all-tree two-part (8), ensembles (5). The best of each family was re-run on
repeats 1-2 and scored on all 3 with a 1,000-draw storm bootstrap. Out: results/round10_screen.csv,
round10_final.csv, round10_summary.png. Two threads per model (4 oversubscribed this machine).

| Model (best of family) | D² | MAE EAL $M | Gini | PR-AUC | Bias (TS / C1-2 / C3+) | vs Y4 |
|---|---|---|---|---|---|---|
| K12 (current) | 0.732 | 6.27 | 0.966 | 0.408 | 0.76 (1.71 / 0.97 / 0.65) | PR-AUC worse |
| Y4 (round 8) | 0.750 | 6.23 | 0.966 | 0.449 | 0.74 (1.57 / 0.98 / 0.63) | - |
| LightGBM Tweedie p=1.2, 7 leaves, 100 rows | 0.726 | 5.21 | 0.978 | 0.420 | 1.02 (2.08 / 1.92 / 0.67) | PR-AUC worse |
| XGBoost Tweedie p=1.3, depth 3, mcw 10 | 0.738 | 5.80 | 0.962 | 0.429 | 0.81 (1.20 / 0.91 / 0.77) | tie |
| Hybrid tuned (XGBoost depth 2, 500 trees) | 0.752 | 6.20 | 0.966 | 0.448 | 0.73 (1.54 / 0.97 / 0.61) | tie (same as Y4) |
| Tree two-part (LightGBM gamma size) + by-type | 0.741 | 5.46 | 0.970 | 0.424 | 0.62 (1.05 / 0.96 / 0.48) | MAE better, PR-AUC worse |
| **Ensemble: average of best L, X, H, S** | **0.765** | 5.33 | 0.974 | **0.453** | 0.79 (1.47 / 1.19 / 0.63) | tie (all metrics) |

- **No tuned model beats Y4 beyond the noise on D².** The equal-weight ensemble of the four family winners has the
  best point scores (D² 0.765, PR-AUC 0.453, MAE $5.33M), and it is clearly better than K12 on D² and PR-AUC.
- **Trees alone improve county MAE but break the storm-tier balance.** LightGBM over-predicts weak storms 2x;
  the tree two-part is the only clear MAE gain vs Y4 (-$0.8M) but under-predicts majors (0.48x) and the total (0.62x).
- **Screening scores are optimistic.** Repeat-0 D² for the ensemble was 0.770, 0.765 on all repeats.
- XGBoost Tweedie needs a large min_child_weight on loss ratios: mcw 0.01-1 overfits (D² down to 0.19).
- Recommendation: the ensemble for the best point estimate, Y4 for the simplest defensible model; K12 is now
  behind both on spotting damage.

## Round 11 (2026-11-27): rural / crop focus. Step 1: where is the held-out bias?

`round11.py diag` -> `results/round11_diag_bias.csv`, `results/round11_diag_fema.csv`. No refitting: round 10 cached
held-out predictions (Y4, 4-model ensemble; 3 x 5-fold, property, scored on recorded). 95% storm-bootstrap intervals.

| County population | Counties | Damaged pairs | Recorded $ | Training weight | Ensemble bias (95%) | FEMA / recorded |
|---|---|---|---|---|---|---|
| <10k | 458 | 9% | 2% | 0.9% | 0.30 (0.13-0.70) | 0.18 |
| 10-50k | 1,259 | 46% | 17% | 13% | 0.54 (0.23-1.79) | 0.42 |
| 50-250k | 621 | 30% | 22% | 25% | 0.93 (0.54-1.78) | 0.99 |
| 250k+ | 222 | 14% | 59% | 61% | 0.84 (0.46-1.92) | 0.63 |

- Small counties are under-predicted by our model AND by FEMA, in the same direction (FEMA more so). Crop: FEMA is
  0.18x NOAA crop records in <10k counties.
- Fragile: Cameron Parish (Rita) is 56% of <10k recorded dollars; without it, ours 0.54x, FEMA 0.40x; median storm
  ratio 0.88 (0.35-1.84). 10-50k gap is Katrina (without it: ours 1.20x, FEMA 0.95x).
- Density groups are distorted by marsh/water area (St. Bernard, Plaquemines count as <25/sq mi); use population.
- Training weights: <10k counties have 9% of damaged pairs but 0.9% of weight.
- No forecast-office field in the NY Fed file, so the WFO reporting design (idea A) needs another source.

### Round 11, step 2 (2026-11-27): FEMA-style model on the same held-out storms

`round11.py fema [--thr 17.5] [--radius 196] [--levels county,surround,region,nation] [--kcounty -1] [--target prop|wind]`
-> `results/round11_fema_style_<config>.csv` (held-out scores) and `results/round11_fema_style_eal_<config>.csv`
(county EAL, 2024 exposure). `round11.py sweep --thrs 15,17.5,20,25,33` -> `results/round11_fema_style_sweep_prop.csv`.

Method: hit = county wind >= thr. HLR = mean loss / building value over training-storm hits (zero-loss hits = 0),
blended county -> counties within 196 km -> region -> nation with Buhlmann-Straub credibility. Held-out prediction =
HLR x building value on hits of the held-out storm (actual track, so only the loss-ratio step is compared).

| Model | D² (pairs with TS wind) | Storm median pred/rec | Storm spread (sd log) | Total | TD/TS | Cat 3+ | <10k counties |
|---|---|---|---|---|---|---|---|
| FEMA-style, county mean only | very negative | 4.75 | 4.70 | 1.06 | 12.3 | 0.36 | 0.94 (0.46-4.23) |
| FEMA-style, blended | -0.02 | 6.33 | 4.77 | 1.44 | 15.5 | 0.54 | 0.33 (0.15-1.31) |
| FEMA published HLR x our hits | 0.12 | 6.68 | 4.82 | 1.55 | 18.3 | 0.61 | 0.42 (0.21-1.49) |
| Our ensemble (round 10) | 0.39 | 2.39 | 1.88 | 0.79 | 1.47 | 0.63 | 0.30 (0.14-0.71) |

- The intensity-blind loss ratio cannot tell storms apart: storm totals spread ~2.5x wider (sd log 4.8 vs 1.9), weak
  storms 12-18x too high, majors 0.4-0.6x. Totals look fine only because these errors cancel.
- County-EAL metrics (MAE, Gini) flatter any county-average method: across folds, held-out predictions add back up to
  the county's own record. Judge it on storm, tier and pair metrics.
- Shrinkage is what lowers small counties: county mean 0.94x -> blended 0.33x (FEMA's own HLR 0.42x). Without Cameron
  Parish: 1.03x -> 0.70x (ours 0.54x). The data give county history zero credibility (k_county = inf); fixing
  k = 20 gives 0.54x.
- Threshold: 15 -> 33 m/s changes national EAL only 25.9 -> 23.8 $B/yr (fewer hits, higher HLR), but small-county
  held-out bias falls 0.39 -> 0.25.

### Round 11, step 3 (2026-11-27): small-county fix, with a data basis

`round11.py basis` -> `results/round11_basis_by_wind_size.csv`; `round11.py weights [sec]` -> `results/round11_weights.csv`
(cached per repeat in `data/round11/`). `lib.two_part` gained `beta` (default 1 = unchanged; backup of the old file in
`data/round11/lib_backup_before_beta.py`). Fixes were fixed in advance (beta 0.5 primary, 0 sensitivity; log population
as the size input), not tuned on test storms. "Y4 refit" reproduces cached Y4 exactly.

Data basis: same storm and same wind band, counties <50k people record 1.73x the loss ratio of larger counties
(95% 1.14-2.48; 166 storm x wind cells; small higher in 60%). Not a labeling artifact: zone damage is split by housing
units, which pushes ratios toward equal, and value per housing unit is not lower in small counties. Small counties also
have fewer damage records at the same wind (33-43 m/s: 36% vs 83% of pairs), which a model reproduces if they are
under-reports.

| Model | D² | Gini | Total | <10k | 10-50k | 50-250k | 250k+ |
|---|---|---|---|---|---|---|---|
| Y4 refit | 0.750 | 0.966 | 0.74 | 0.16 | 0.40 | 0.60 | 0.93 |
| W: beta 0.5 | 0.756 | 0.966 | 0.75 | 0.18 | 0.42 | 0.60 | 0.93 |
| C: + log population | 0.749 | 0.967 | 0.78 | 0.23 | 0.50 | 0.65 | 0.94 |
| W+C | 0.753 | 0.967 | 0.72 | 0.24 | 0.49 | 0.63 | 0.84 |
| Ensemble (round 10) | 0.765 | 0.974 | 0.79 | 0.30 | 0.66 | 0.76 | 0.86 |

- Paired vs Y4: W+C raises <10k bias x1.3-1.8 and <50k x1.17-1.30 (intervals exclude 0); D² unchanged
  (-0.005 to +0.013); 50k+ counties fall x0.93-0.98.
- What remains: 81% of small-county recorded dollars come from Cat 3+ storms, where every model is 0.3-0.5x (and
  2.7-3.6x on tropical storms). The small-county gap is mostly the major-hurricane gap, landing on rural counties hit
  directly (71% wind damage there vs 53% in larger counties).

### Round 11, steps 4-6 (2026-11-28): final explainable property model, FEMA factors, crop model

Decision log for review: `ROUND11_DECISIONS.md`. Chart: `results/round11_summary.png`.

**Model 2/3, explainable property model** (`round11_explain.py run | score | final`): K12 structure (GLMs only),
fully nested (inner storm CV chooses / calibrates inside each training fold). Final = V12: within-storm weights
exposure^0.5, log population in the share-lost step only (not in the any-damage step, so it does not learn
under-reporting), wind held flat above 55 m/s, x one multiplier per storm tier learned inside training storms
(all-storm factors TS 0.63, Cat 1-2 1.16, Cat 3+ 1.28).

| Model | D² | Gini | Total | TD/TS | Cat 1-2 | Cat 3+ | <10k | 10-50k | 50-250k | 250k+ |
|---|---|---|---|---|---|---|---|---|---|---|
| K12 (current group file) | 0.732 | 0.966 | 0.76 | 1.71 | 0.97 | 0.65 | 0.17 | 0.42 | 0.61 | 0.94 |
| **V12 x tier factor (final)** | **0.736** | 0.965 | 0.89 | **1.03** | **0.97** | **0.85** | 0.38 | 0.65 | 0.81 | 1.01 |
| Ensemble (round 10) | 0.765 | 0.974 | 0.79 | 1.47 | 1.19 | 0.63 | 0.30 | 0.66 | 0.76 | 0.86 |

- Paired vs K12: <10k bias x1.7-2.6 (interval excludes 0), D² -0.008 to +0.015 (tie). <10k without Cameron Parish 0.81.
- Rejected: cap 70 (balanced tiers only by over-predicting the 12 pairs above 60 m/s 3.2x: compensating errors);
  storm minimum pressure (lifetime minimum, one value per storm, pushed large counties to 2x); automatic nested
  variant selection (picked 7 different variants across 15 folds: not explainable).
- Still missed: water-driven giants (Katrina 0.11, Harvey 0.08, Sandy 0.07) offset by over-prediction of Ian (2.8x;
  NOAA records for 2022+ are known to be incomplete) and Wilma/Charley.
- Data integrity: 3 pairs record more damage than the county's building value (Cameron/Rita 2.9x, Plaquemines and
  St. Bernard/Katrina 1.4-1.5x; $29B). Kept as truth, reported with and without.

**Model 1, FEMA factors** (`round11.py factors`, `fema --target wind`): FEMA hurricane EAL vs NOAA WIND records
(FEMA's scope): 250k+ 1.36x, 50-250k 1.32x, 10-50k 0.70x, <10k 0.18x. FEMA's published loss ratios on held-out
storms: weak storms 18x, Cat 3+ 0.61x. FEMA counts 0.43x as many hits per year as our 17.5 m/s rule with 1.7x the
loss per hit, so only the product is comparable.

**Model 5, crop** (`round11_crop.py labels | run | final`):
- Independent label: USDA crop-insurance indemnity coded hurricane / tropical storm, matched to storms by county and
  month (94% of $4.4B matched). 90% of storm x county pairs with insured hurricane losses have NO NOAA crop record
  (3,790 of 4,206); 128 storms have insured losses vs 55 with NOAA crop records (Ian: $293M insured, $0.5M NOAA).
- Label used: best = max(NOAA, insurance) per pair (both are lower bounds).
- Final = C3: crop inputs (wind cap 55, hours of strong wind, late season, rain proxies, forest and crop share,
  latitude, log population in share-lost step) on the best label, x nested tier factor. Held out vs best label:
  total 0.98, tiers 1.05 / 1.01 / 0.96, by size 0.53 / 1.05 / 0.92 / 1.24; Gini 0.91; D² ~0 (pair-level crop loss
  is not predictable; county totals are).
- Crop EAL ($M/yr): FEMA 438, ours 785, recorded best 769, NOAA only 651, insured only 164. FEMA / recorded by county
  size: <10k 0.17, 10-50k 0.48, 50-250k 0.88, 250k+ 0.86. Ours: 0.62, 1.23, 0.81, 1.08.

## Round 12 (2026-11-29): simple frequency x severity EAL for property, crop and people

`round12.py heldout | eal | compare | chart` -> `results/round12_heldout.csv`, `round12_eal_by_county.csv`,
`round12_eal_summary.csv`, `round12_vs_fema.csv`, `round12_ensemble_by_county.csv`, `round12_summary.png`.

Goal: spread extreme storms over every county with the same odds of such a storm, instead of pinning them to the
counties they hit in 2000-2024 (in the median county with recorded damage, ONE storm is 96% of its property record).
- Severity table: pooled share of value lost (sum of losses / sum of value, 2000-2024) per county wind band x storm
  category x coastal x county size (people: no size split), with fallback to coarser cells below 5 damaging storms
  or 20 pairs. Storm category was essential: wind band alone gave tropical storms 4x, Cat 3+ 0.76x.
- Frequency: storm passages per band over 51 seasons, 1975-2025 (374 storms).
- EAL = sum over bands of storms per year x share lost x 2024 value. 90% intervals: 200 bootstrap draws of
  storms (severity) and seasons (frequency).

Held out (whole storms, 3 x 5 folds):

| Model | D² | Gini | Total | TD/TS | Cat 1-2 | Cat 3+ | <10k | 250k+ |
|---|---|---|---|---|---|---|---|---|
| Property: table | 0.679 | 0.957 | 1.06 | 0.97 | 1.23 | 1.00 | 0.32 | 1.32 |
| Property: table x credibility (cap 5) | 0.686 | 0.982 | 0.98 | 0.71 | 1.65 | 0.76 | 0.33 | 1.18 |
| Property: round-11 GLM (V12) | 0.736 | 0.965 | 0.89 | 1.03 | 0.97 | 0.85 | 0.38 | 1.01 |
| Crop: table | ~0 | 0.851 | 0.95 | 1.41 | 1.09 | 0.88 | 0.29 | 1.62 |
| Crop: round-11 GLM (C3) | ~0 | 0.907 | 0.98 | 1.05 | 1.01 | 0.96 | 0.53 | 1.24 |
| People: table | 0.515 | 0.928 | 1.15 | 1.16 | 3.30 | 0.74 | 1.21 | 1.50 |

Decisions: the table alone is the core estimate (least tier bias, simplest). County credibility (Z = n/(n+k),
Buhlmann k, large losses capped at 5x expected, rescaled to keep the total) improves ranking (Gini 0.98) but distorts
tiers (Harvey's rain in Houston-area counties carried into Ike), so it is a reported variant only. Spatial smoothing
lowered small counties further: dropped.

EAL ($B/yr, 2024 values): property 14.24 (90%: 8.73-26.26), crop 0.57 (0.37-0.99), people 1.03 (0.34-2.45).
2000-2024 tracks alone would give 16.70 / 0.71 / 1.16 (a more active period). Dropping Katrina from the table
lowers property 16%, crop 15%, people 56%.

vs FEMA (sum over counties): property table 1.31x (by size <10k 0.98, 10-50k 0.99, 50-250k 0.95, 250k+ 1.55);
crop table 1.31x (1.43 / 1.65 / 1.14 / 1.05), ensemble of table + C3 + proxy A* 1.64x (3.6 / 2.3 / 1.1 / 1.1);
people table 1.59x. Recorded small-county property is 5.5x FEMA but smoothed EAL ~1x: the rural property gap is one
or two storms (Rita in Cameron Parish), not a steady understatement. The crop gap in small counties survives smoothing.

## Round 13 (2026-11-29): how far from the storm to keep counties (100-500 km)

`round13.py run | score | eal | chart` -> `results/round13_radius.csv`, `round13_radius_eal.csv`, `round13_radius.png`.
Final models unchanged (property V12 x tier, crop C3 x tier, people group GLM, round-12 table for all three), trained
only on pairs within R km, $0 predicted beyond R, all scored on the same held-out storms and the same pairs.

| Radius | Recorded property / crop / people inside | Property GLM bias / D² near | Crop GLM bias / <10k | People GLM bias / TS | Table EAL property / crop / people $B |
|---|---|---|---|---|---|
| 100 km | 84% / 82% / 85% | 0.86 / 0.63 | 0.85 / 0.59 | 0.44 / 2.1 | 12.0 / 0.43 / 0.87 |
| 200 km | 99% / 96% / 98% | 0.89 / 0.67 | 0.96 / 0.70 | 0.53 / 3.1 | 14.0 / 0.53 / 1.00 |
| 300 km | 100% / 99% / 100% | 0.89 / 0.67 | 0.93 / 0.56 | 0.61 / 3.8 | 14.2 / 0.56 / 1.02 |
| 400 km | 100% / 100% / 100% | 0.89 / 0.67 | 0.96 / 0.51 | 0.63 / 4.0 | 14.2 / 0.57 / 1.03 |
| 500 km | 100% / 100% / 100% | 0.89 / 0.67 | 0.98 / 0.53 | 0.63 / 4.0 | 14.2 / 0.57 / 1.03 |

- 100 km drops 15-18% of recorded losses and 36% of damaged pairs: all models run low. Don't use it.
- From 200-300 km on, property results are flat (bias 0.89, D² near 0.67, Gini 0.965; category and size bias
  unchanged) and table EAL stops growing at 300 km. Counties 300-500 km out add rows, not losses.
- Crop GLM: total bias improves toward 500 km (0.93 -> 0.98) and tropical storms 0.92 -> 1.01; small counties are
  best at 200 km (0.70) but noisy. People GLM: a smaller radius cuts its tropical-storm over-prediction (4.0 -> 3.1
  at 200 km) only by losing total (0.63 -> 0.53).
- The table's fit near the storm falls as the radius grows (D² within 100 km 0.57 -> 0.47 property), because far,
  low-wind pairs share its cells; the GLMs, which use distance, are unaffected.
- D² over all pairs is not usable below 500 km ($0 predicted where some damage is recorded = infinite deviance).
- Decision: keep 500 km for training (results equal to 300 km within noise, nothing lost), report within 300 km as
  before; 300 km is a fine lighter alternative (47% fewer rows).

## Round 14 (2026-11-29): robustness of the findings to definitions and settings

`round14.py crop | wind | beta | cap | groups | chart` -> `results/round14_crop_defs.csv`, `round14_wind_only.csv`,
`round14_beta.csv`, `round14_cap_cuts.csv`, `round14_groups.csv`, `round14_robustness.png`. Final models with ONE
setting changed each, same held-out test; EAL = 2000-2024 storms on 2024 values; ratios vs FEMA by county population.

1. **Crop label and exposure.** Crop GLM EAL / FEMA, counties <10k / 10-50k / 50-250k / 250k+:
   NOAA only 3.2 / 2.0 / 0.95 / 1.6; NOAA hurricane records only 4.1 / 2.4 / 0.58 / 0.86; max (current) 3.6 / 2.8 /
   0.95 / 1.16; sum 3.7 / 2.9 / 1.0 / 1.3; **insurance only 0.45 / 0.45 / 0.22 / 0.41**. Farm-only exposure changes
   nothing. The small-county crop gap holds for every NOAA-based label. Insurance alone (insured share, after
   deductibles) sits below FEMA everywhere, so it cannot prove FEMA is low by itself; relative to FEMA it is still
   highest in the smallest counties. The claim rests on NOAA's crop records (incl. timber) plus insurance.
2. **Wind-only property (FEMA's scope).** Wind-only GLM: D² 0.76, tiers 1.01 / 1.00 / 0.82, EAL $8.1B = 0.74x
   FEMA (0.98 / 0.68 / 0.62 / 0.81 by size); wind-only table 0.90x. Recorded wind / FEMA: 5.4 / 1.5 / 0.82 / 0.70.
   On FEMA's own definition our property EAL is at or below FEMA; the earlier "large counties above FEMA" was
   surge and rain, which FEMA files under flooding.
3. **Beta 0-1.** Held-out small-county bias barely moves (property 0.33-0.40, crop 0.47-0.56): weak lever. But small-
   county property EAL / FEMA swings 0.92-1.65x with beta (rural property not robust); crop stays 3.2-3.7x.
4. **Wind cap 45-70.** Cat 3+ bias 0.80 -> 0.97, total 0.85 -> 0.97, D² 0.746 -> 0.725, EAL $14.4-15.0B; tropical
   storms 1.03 throughout. **Category cuts** 30/47, 33/50, 36/53: the GLM's factors and the table both balance best
   at 33/50 (current); worst case 1.5-1.7x on one tier, vs FEMA's 15-18x.
5. **Groupings.** Crop GLM / FEMA: smallest population quintile 3.8x, density <25/sq mi 2.9x, inland <50k 3.65x.
   Georgia split from the Carolinas: Georgia crop 4.5x (recorded 5.1x), Florida 4.0x, Carolinas 0.46x. Crop above
   FEMA in FL, GA, LA, AL, MS, TX; below in NC, SC, VA, NY. FEMA's property EAL is far above both records and our
   models in NC, SC, VA, NY (recorded wind 0.01-0.13x FEMA).

## Round 15 (2026-11-29): wind + surge models vs FEMA hurricane + coastal flooding

`round15.py labels | run | report` -> `results/round15_heldout.csv`, `results/round15_vs_fema.csv`. Losses split by NOAA
event type from `clean/loss_records.csv` + `clean/loss_match.csv` (totals match the dataset exactly). Rain (Flood,
Flash Flood) removed from training and scoring; wind + surge = 85% of property, 91% of crop, 87% of people losses.
FEMA comparator = NRI Hurricane + Coastal Flooding (Inland Flooding, $60B/yr, is mostly not hurricanes and can't be
split). Crop label = max(NOAA wind + surge crop, insurance payout) - insurance assumed wind + surge.

| Model | D² | Tiers TS / 1-2 / 3+ | <10k held-out | EAL $B | EAL / FEMA (hrcn+cfld) | by size <10k / 10-50k / 50-250k / 250k+ |
|---|---|---|---|---|---|---|
| Property GLM V12 | 0.787 | 1.00 / 0.98 / 0.94 | 0.37 | 12.4 | 1.04 | 1.21 / 0.90 / 0.88 / 1.14 |
| Property table | 0.758 | 0.97 / 1.24 / 0.96 | 0.30 | 12.3 | 1.03 | 0.78 / 0.84 / 0.74 / 1.21 |
| Property ML ensemble | 0.815 | 1.03 / 1.09 / 0.74 | 0.30 | 13.3 | 1.12 | 1.37 / 1.08 / 0.94 / 1.21 |
| Property K12 | 0.797 | 1.43 / 0.99 / 0.85 | 0.16 | 12.1 | 1.02 | 0.52 / 0.50 / 0.66 / 1.30 |
| Crop GLM C3 | ~0 | 0.92 / 0.96 / 0.91 | 0.55 | 0.72 | 1.63 | 4.05 / 2.79 / 0.71 / 0.79 |
| Crop table | ~0 | 1.43 / 1.10 / 0.88 | 0.28 | 0.51 | 1.16 | 1.30 / 1.53 / 0.91 / 0.95 |
| Crop K12 | ~0 | 1.23 / 0.82 / 2.04 | 0.40 | 1.03 | 2.33 | 2.10 / 3.39 / 1.15 / 2.38 |
| People K12 | 0.599 | 4.75 / 1.68 / 0.25 | 0.80 | 0.60 | 0.82 | 0.90 / 0.91 / 0.69 / 0.87 |
| People table | 0.581 | 1.47 / 3.90 / 0.71 | 1.11 | 0.92 | 1.27 | 0.71 / 0.76 / 0.99 / 1.45 |

Recorded wind + surge / FEMA: property 1.17 (4.8 / 2.2 / 0.96 / 1.06), crop 1.61 (5.6 / 2.2 / 0.98 / 0.89),
people 1.21. Dropping rain raises every property model's D² (0.74 -> 0.79 for V12): Harvey-type rain is the least
predictable part. Like for like, property EAL = FEMA within 2-12% overall, rural property vs FEMA depends on the model
(0.5-1.4x); crop stays above FEMA in small counties for every model (1.3-4.1x).

## Round 16 (2026-11-29): our EAL on FEMA's terms (FEMA value at risk + hurricane records only)

`round16.py labels | run | report` -> `results/round16_heldout.csv`, `round16_fema_terms.csv`,
`round16_eal_on_fema_value_by_county.csv`. Trained/scored only on NOAA records filed as Hurricane/TS/TD (no surge,
flood, other wind, tornado, insurance or KNN fill); each county's loss rate priced on FEMA's own hurricane exposure.

Ours / FEMA hurricane EAL (GLM, table): property 0.58, 0.66; crop 1.20, 0.86; people 0.56, 1.21.

| Region | Property | Crop | Recorded hurricane-record crop / FEMA |
|---|---|---|---|
| Florida | 1.00 / 0.86 | 2.97 / 1.28 | 2.14 |
| Georgia | 0.27 / 0.44 | 2.61 / 1.01 | 4.56 |
| Gulf: MS-AL | 0.51 / 0.86 | 1.20 / 1.29 | 2.93 |
| Gulf: TX-LA | 0.59 / 0.54 | 0.74 / 0.83 | 1.21 |
| Carolinas: SC-NC | 0.17 / 0.42 | 0.37 / 0.79 | 0.18 |
| Mid-Atlantic: VA-NY | 0.19 / 0.71 | 0.02 / 0.27 | 0.05 |
| New England | 0.06 / 0.61 | 0.00 / 0.32 | 0.00 |

- FEMA's value at risk is 80-98% of ours in coastal regions, so check 1 moves little; the event definition (check 2)
  moves a lot: hurricane-filed records are 56% of property losses.
- Pattern: Florida and the eastern Gulf (crop) at or above FEMA; the Atlantic coast north of Florida (Carolinas,
  Georgia property, Mid-Atlantic, New England) far below FEMA in both models and in the records.
- Small-county crop: GLM 3.2x FEMA, table 0.93x. The table is unreliable on this label (held-out tropical-storm bias
  11x, <10k 0.19), the GLM is fair (tiers 1.2-1.3, <10k 0.52).

## Round 17 (2026-11-30): three presentation models on FEMA's damage definition, train 2000-2019 / test 2020-2024

`round17.py run` -> `results/round17_test.csv`, `round17_vs_fema.csv`, `round17_eal_by_county.csv`. y = NOAA records
filed as Hurricane/TS/TD (model 3: wind + surge vs FEMA hurricane + coastal flooding); zeros kept; FEMA value at risk.
1 = county average yearly loss rate 2000-19; 2 = round-16 GLMs; 3 = round-15 wind + surge GLMs (people table).

EAL / FEMA (1 / 2 / 3): property 0.82 / 0.91 / 1.64; crop 1.32 / 1.81 / 2.13; people 1.13 / 0.80 / 1.73.
Crop <10k: 5.5 / 5.2 / 5.7. Crop by region: Georgia 4.0-7.9, Florida 1.9-5.0, MS-AL 1.2-4.2, TX-LA 1.2-1.5;
Carolinas 0.18-0.54, Mid-Atlantic <= 0.09, New England 0. Property: Carolinas 0.09-0.38, Mid-Atlantic 0.15-0.43.
Test on 2020-24 storms: models rank well (property Gini 0.97-0.98, D² 0.77-0.79) but predict 1.8-3.2x the recorded
2020-24 damage (tropical storms 8x); baseline 0.87x, FEMA x 5 years 1.03x (small counties 0.17x). Recorded loss per
unit of hazard is much lower in 2020-24 than 2000-19 (incomplete recent records, e.g. Ian $17B in NOAA), which is why
the storm-fold test stays the main one. Training on 2000-19 only also raises model 3 property EAL (1.04 -> 1.64x).
