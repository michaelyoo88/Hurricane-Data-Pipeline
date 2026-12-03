# Round 11 decisions for review (2026-11-28)

Each decision: what was chosen, why (explainability / data integrity / bias), and what to tweak if you disagree.
Numbers: held-out storms, 3 x 5-fold, predicted / recorded (1.0 = unbiased). Details in README "Round 11".

## Model set
1. FEMA replica (`round11.py fema`) - FEMA's method on our storms. Knobs: --thr, --radius, --levels, --kcounty, --target.
2/3. Explainable property model (`round11_explain.py`, final V12 x tier factor). One model serves 2 and 3: the ensemble
   has higher D² (0.765 vs 0.736; the ensemble beat K12 beyond noise, V12 ties K12), but V12 is far less biased by
   storm tier and county size, and every coefficient is readable. Ensemble kept as the accuracy reference.
5. Crop model (`round11_crop.py`, final C3 x tier factor) on a combined NOAA + crop-insurance label.

## Decisions
| # | Decision | Reason | Tweak if you disagree |
|---|---|---|---|
| 1 | Within-storm weights exposure^0.5 (was exposure) | Small counties had 9% of damaged pairs but 0.9% of weight; they lose 1.73x the share at the same storm and wind | `beta` in VARIANTS |
| 2 | County population only in the share-lost step, never in the any-damage step | Small counties have fewer records at the same wind (36% vs 83% at 33-43 m/s); a chance model with population learns that under-reporting | `size_only` |
| 3 | Wind cap 55 m/s (was 50) | 50: majors 0.65x. 70: tiers look balanced but the 12 pairs above 60 m/s are 3.2x (extrapolation). 55: above-60 band 1.21x | `cap` |
| 4 | One factor per storm tier, learned inside training storms, shrunk (kappa 5) | Weak storms 1.7-1.8x before; tier is known from the track; one number per tier is easy to explain | KAPPA, or drop |
| 5 | Dropped storm minimum pressure | Lifetime minimum (often at sea), one value per storm: overfits storms, large counties 2x | - |
| 6 | No automatic variant selection | Nested selection chose 7 different variants in 15 folds | - |
| 7 | Crop label = max(NOAA crop, insured hurricane indemnity) | 90% of insured hurricane crop losses have no NOAA record; both are lower bounds, max avoids double counting | `CVARIANTS` label |
| 8 | Crop exposure = farm + timber annual value, share lost capped at 10 | Timber damage is a stock, can exceed a year's sales (99 pairs) | cap |
| 9 | FEMA comparisons by county population (<10k, 10-50k, 50-250k, 250k+) | Density is distorted by marsh/water area | POP edges |
| 10 | Recorded damage kept even where it exceeds building value (3 pairs, $29B) | It is the truth both models face; reported with and without | - |

## Headline results (candidates for the viz)
- FEMA's per-hit loss ratio ignores storm strength: on held-out storms it is 18x too high on tropical storms and
  0.61x on Cat 3+; ours 1.03 / 0.97 / 0.85.
- FEMA vs recorded wind damage by county size: 1.36x (250k+) down to 0.18x (<10k). Small-county losses come from rare
  direct major hits; FEMA's blending toward regional averages lowers them (county history 0.94x -> blended 0.33x).
  Our property model improves small counties (0.17 -> 0.38; 0.81 without Cameron Parish) but is not yet unbiased there.
- Crop: FEMA's agriculture EAL is 0.57x recorded crop losses overall and 0.17x in counties under 10k people (0.48x
  at 10-50k). Its source (NOAA via SHELDUS) misses 90% of insured hurricane crop losses. Our crop model: 0.62 / 1.23 /
  0.81 / 1.08 by size.

## Open items
- Giant water storms (Katrina, Harvey, Sandy) still ~0.1x; offset by Ian (records incomplete for 2022+).
- Crop pair-level skill ~0; claims should be at county / group level.
- Not yet done: rebuild group EAL file (`export_eal.py`) with V12 + C3; people model unchanged.
