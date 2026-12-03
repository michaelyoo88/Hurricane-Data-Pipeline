"""Model 1: naive baseline - historical average on FEMA's damage definition.

    python3 final_models/model1_naive_baseline.py

What it is: each county's average yearly hurricane loss RATE over 2000-2019 (sum over storms of loss / value at risk
that year, divided by 20 years; storms and years with no recorded loss count as 0), priced on FEMA's own value at
risk. No model, no fitting.
Damage (y): NY Fed / NOAA records filed as Hurricane / Tropical Storm / Tropical Depression (FEMA's hurricane hazard):
  property = prop_hur, crop = crop_hur, people = people_hur (deaths + injuries / 10, x FEMA's value of a life).
Test: the 2000-2019 rate x each county's value at risk in 2020-2024 (5 years) vs damage recorded for 2020-2024
storms, at county level. Also shown for context: FEMA's own hurricane EAL x 5 years against the same records.
Compared with: FEMA NRI hurricane EAL (building, agriculture, population equivalence), 2023 $.
Outputs (outputs/): model1_test_2020_2024.csv, model1_vs_fema.csv (all / region / county size), model1_eal_by_county.csv
"""
