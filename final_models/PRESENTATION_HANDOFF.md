# Handoff: Data, Methods, Models & Results for the presentation

**Your job:** organize the Data, Methods, Models and Results sections of a capstone presentation on hurricane damage
vs FEMA's National Risk Index (NRI). Work from the files in this folder. Take every number from the CSVs, not from
memory; this document gives the story and where to find each figure.

**Project goal:** build an unbiased model of hurricane damage (property, crop, people) from recorded losses and use it
to find where FEMA NRI hurricane Expected Annual Loss (EAL) is off, especially **understated crop and rural damage**.
Every claim should rest on the data and be explainable.

## Ground rules
- Do not edit `pipeline/`, `final/` or `source/`. Write new files only (deleting is blocked in this folder).
- Do not commit or push unless the user asks.
- Numbers below were checked on 2026-11-30 against `final_models/outputs/`. If a CSV disagrees, the CSV wins.
- The user prefers concise, high-level wording. Check in before building big deliverables.

## Folder map (what matters)
| Path | What it is |
|---|---|
| `final_models/` | **The presentation set.** 3 self-contained model scripts, `README.md`, `data/`, `outputs/`. Start here. |
| `final_models/outputs/modelN_*.csv` | Test scores, EAL vs FEMA (all / region / size), county EAL, for models 1-3 |
| `final_models/data/` | Model inputs (`model_data.csv`, `counties.csv`, ...), built by `build_data.py` |
| `sandbox/README.md` | Lab notebook for every modelling round (1-17), incl. robustness checks |
| `sandbox/ROUND11_DECISIONS.md` | Why the explainable model choices were made |
| `sandbox/results/round1x_*.csv/.png` | Results from earlier rounds (radius test = round 13, robustness = 14, wind+surge = 15, FEMA checks = 16) |
| `shared_models/` | Earlier notebooks shared with the code group (FEMA replica, explainable property, crop, proxies). Older rounds; not the final set |
| `PROJECT_README.md`, `SOURCES.md` | Project and data-source descriptions |

## 1. Data
- **Unit:** one row per storm × county pair where the storm passed within 500 km. 2000-2024: **97,179 rows, 194 storms,
  2,560 counties.** No recorded damage = **$0** (keeping zeros is what makes the averages unbiased).
- **Damage (y):** NY Fed / NOAA Storm Events records matched to a storm, in 2023 $.
  - Property damage; crop damage; people = deaths + injuries/10, priced at FEMA's value of a statistical life
    (VSL 2023 = $13.7M × 0.9713).
  - Crop in model 3 also uses USDA RMA crop-insurance payouts coded as hurricane: `best_ws = max(NOAA, RMA)`.
- **Value at risk:** building value, farm + timber value, population (county by year; 2024 for EAL).
- **Hazard features:** modelled county peak wind (capped at 55 m/s), distance to track, coastal flag, coastal×wind
  (surge stand-in), storm duration and forward speed, latitude, density/population, land mix (crop/forest share).
- **Storm history:** 1975-2025 storm tracks (`storm_history.csv`) for long-run frequency checks.
- **FEMA NRI v1.20:** Hurricane, Coastal Flooding EAL and FEMA value at risk, converted from Dec-2024 $ to 2023 $
  (× 0.971325).
- **Two damage definitions:**
  - *FEMA hurricane definition:* records filed as Hurricane / Tropical Storm / Tropical Depression (`prop_hur`,
    `crop_hur`, `people_hur`).
  - *Wind + surge:* those plus High/Strong Wind, Tornado, Storm Surge, Coastal Flood. Rain floods are excluded because
    FEMA puts them under Inland Flooding, which can't be split by cause. Compared with FEMA Hurricane + Coastal Flooding.
- **Known data limits:**
  - NOAA undercounts crop damage and recent storms; for example, Ian shows ~$17B in NOAA vs ~$113B in other estimates.
  - Rural reporting is sparse.
  - People counts are small and lumpy.

## 2. Methods (shared by all models)
- **Target:** share of value lost (damage ÷ value at risk) per storm×county.
- **Split:** train on 2000-2019 storms (148), test on 2020-2024 storms (46). (Earlier rounds used storm-held-out
  cross-validation, 3×5 folds; the final set uses this time split.)
- **EAL:** fit on 2000-2019, apply to every 2000-2024 storm on 2024 values, sum by county, ÷ 25 years.
- **Fair comparison with FEMA:** convert our county EAL into a loss rate (÷ our value at risk), then × FEMA's own value
  at risk. Both sides then share the same value at risk, so the gap is due to hazard and vulnerability.
- **Metrics:**
  - D² (Tweedie 1.5 deviance explained) on storm×county pairs.
  - Bias ratio = predicted ÷ recorded: overall, by storm category, by county size (<10k, 10-50k, 50-250k, 250k+).
  - Gini on county totals (ranking).
- **Seed 42** everywhere; results reproduce exactly.
- **Data prep, identical in models 2 and 3: KNN fill of suspicious $0 records** for property, crop and people.
  - Suspicious zero: $0 recorded, wind >= 25 m/s, and at least half of the 10 most similar counties hit by the same storm
    recorded damage (similar = wind, distance, coastal, density, value per person).
  - Fill (cautious) = neighbours' share with damage x their median share lost x value at risk.
  - Same storm only, so no leakage across the time split. Models train on filled labels; all test scores use recorded labels.
  - Rows filled: model 2: property 172 (+$2.5B on $218B), crop 44 (+$0.57B on $14.2B), people 29 (+62 on 1,462 people-equiv.).
    Model 3: property 212 (+$2.5B on $347B), crop 199 (+$0.15B on $17.9B), people 39. Every filled row: `outputs/modelN_knn_filled.csv`.
  - Effect: small. Model 2 property and people EAL fall slightly: filled losses are 3-5x smaller than typical damaged
    rows at the same wind, so they flatten the share-lost curve. Crop rises slightly. `--no-knn` = recorded labels only.
  - Caveat: KNN only finds gaps next to counties that did record damage; whole storms or areas with missing records
    stay missing, so labels remain a lower bound.

## 3. The three models
**Model 1: naive baseline** (`model1_naive_baseline.py`)
- Each county's average yearly loss rate over 2000-2019 (zeros included). FEMA hurricane definition. No fitting.
- Role: the "just average history" benchmark.

**Model 2: Hurricane GLM** (`model2_fema_like_glm.py`)
- FEMA hurricane definition, compared with FEMA Hurricane EAL (narrow FEMA match).
- **Two-part GLM:** P(any damage) (ridge logistic) × share lost if damaged (gamma GLM).
- **Property:** average of two GLMs.
  - A = wind, coastal×wind, distance, coastal, latitude, log pop.
  - B = adds a high-wind term, wind exposure and density.
- **Crop:** 13 features, adding season timing, storm duration, forward speed, forest share and crop share.
- **People:** lean 5-feature GLM.
- **Unbiasedness controls (key talking points):**
  - Within-storm weights of value^0.5, so big metros don't dominate the fit.
  - `log_pop` only in the share-lost step, so small counties' reporting gaps aren't read as "no damage".
  - One multiplier per storm category (TD/TS, Cat 1-2, Cat 3+), learned on held-out folds inside the training storms.
    Property 1.11 / 0.70 / 0.68; crop 0.03 / 0.28 / 0.44. **These show that one flat loss ratio misprices storms by
    strength**, which is FEMA's approach in effect.

**Model 3: Wind + surge GLM** (`model3_best_wind_surge.py`)
- Wind + surge definition, compared with FEMA Hurricane + Coastal Flooding (broad FEMA match: also like-for-like, on a wider pair of FEMA hazards).
- **Property:** separate wind and surge GLMs (surge on coastal counties only), averaged with a total-damage GLM.
- **Crop:** max(NOAA, crop-insurance) label, using the model-2 crop GLM.
- **People:** frequency × severity table (wind band × storm category × coastal; pooled share; fallback to coarser cells
  below 5 storms or 20 rows). Its EAL uses the same 25-year window as the GLMs. `--history` gives a 1975-2025 version:
  $1,102M instead of $1,249M.
- Role: more complete damage capture (surge, other wind types, crop insurance). It overpredicts the incomplete 2020-24 records.

## 4. Results
**EAL vs FEMA ($M/yr, ours ÷ FEMA)** (from `outputs/modelN_vs_fema.csv`, `by == all`)
| | FEMA (hurricane) | Model 1 | Model 2 | Model 3 (vs FEMA hurricane + coastal flooding) |
|---|---|---|---|---|
| Property | 10,993 | 8,979 (0.82) | 9,421 (0.86) | 19,493 (1.64; FEMA 11,883) |
| Crop | 443 | 586 (1.32) | 831 (1.88) | 932 (2.10; FEMA 443) |
| People | 653 | 736 (1.13) | 444 (0.68) | 1,301 (1.80; FEMA 723) |

**Ours ÷ FEMA by county size** (models 1 / 2 / 3)
| | Crop | Property | People |
|---|---|---|---|
| <10k | 5.5 / 5.5 / 5.7 | 4.7 / 2.5 / 1.9 | 0.4 / 1.0 / 1.5 |
| 10-50k | 1.8 / 3.2 / 4.0 | 1.3 / 1.5 / 1.4 | 2.8 / 0.9 / 1.5 |
| 50-250k | 0.8 / 0.7 / 0.8 | 0.7 / 0.8 / 1.4 | 1.1 / 0.4 / 1.1 |
| 250k+ | 0.7 / 0.8 / 0.6 | 0.7 / 0.8 / 1.8 | 1.0 / 0.8 / 2.1 |

**Ours ÷ FEMA by region, crop** (models 1 / 2 / 3)
- Georgia 4.0 / 4.8 / 7.8
- Florida 1.9 / 4.3 / 4.8
- Gulf MS-AL 4.2 / 2.1 / 1.3
- Gulf TX-LA 1.5 / 1.5 / 1.3
- Carolinas 0.2 / 0.6 / 0.3
- Mid-Atlantic ≈0.1
- New England ≈0

The full region tables for all categories are in the CSVs.

**2020-24 test** (`outputs/modelN_test_2020_2024.csv`)
- Ranking is strong: property Gini 0.97-0.98, crop 0.94-0.95.
- Model 2 D²: property 0.77, crop 0.79, people 0.54. Model 3: 0.79 / 0.44 / 0.48.
- Bias > 1 (models predict more than recorded): property 1.67 (model 2) and 3.23 (model 3). The baseline is 0.87 and
  FEMA×5 is 1.03.
- Read this mostly as **incomplete recent records**, not pure model error (the Ian example).
- Ignore model 2's crop TD/TS bias (35,000×). Recorded tropical-storm crop damage in 2020-24 is almost zero.

## 5. Key findings (what the slides should say)
1. **Crop is understated by FEMA, and this holds across all three models and both damage definitions.** The gap is
   concentrated in the Southeast (Georgia, Florida, Mississippi-Alabama) and in counties under 10k people (~5×).
2. **FEMA misprices storms by strength.** The storm-category multipliers show losses don't scale the way one fixed
   per-hit loss ratio assumes.
3. **Property is at or below FEMA like-for-like** (models 1-2). It only exceeds FEMA once surge and other wind types are
   counted (model 3).
4. **North of Florida on the Atlantic coast we are far below FEMA**, possibly because FEMA uses a longer record. Treat it
   as an open question.
5. **Not robust:** rural property excess and the people estimates. Present these as indicative only.

## 6. Robustness already done (details in `sandbox/README.md`)
- **Round 13:** county radius 100-500 km sensitivity (charts in `sandbox/results/round13_*`).
- **Round 14:** five robustness checks.
- **Round 15:** wind+surge vs FEMA hurricane + coastal flooding.
- **Round 16:** FEMA value-at-risk and FEMA event-definition checks by region.
- **Simple proxies:** property-ratio-to-crop (A) and neighbour average (B), in `shared_models/proxy_simple_estimates.ipynb`.

## 7. Suggested slide flow (for the user to approve)
1. **Data:** sources, the storm×county unit, zeros, the two damage definitions.
2. **Methods:** share-lost target, time split, EAL construction, pricing on FEMA's value at risk.
3. **Models:** baseline → hurricane GLM → wind + surge GLM. One slide each: what it is, label, role.
4. **Results:** headline table, crop by size, crop by region (map), category multipliers, test metrics.
5. **Limits and robustness:** data gaps, recent records, people, North Atlantic.

Good visuals to build:
- Ours÷FEMA county map (county EAL CSVs + `counties.csv`).
- Crop by size bar chart.
- Category-multiplier chart.

## Open questions with the user
- Should model 3 switch to hurricane-filed records only, so all three use FEMA's definition?
- Default vs `--history` people EAL for model 3. Say which one the slides use.
