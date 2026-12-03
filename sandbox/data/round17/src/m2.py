"""Model 2: FEMA-like model - two-part GLMs trained on FEMA's damage definition.

    python3 final_models/model2_fema_like_glm.py

Damage (y): NY Fed / NOAA records filed as Hurricane / Tropical Storm / Tropical Depression (FEMA's hurricane hazard),
matched to a storm; every storm x county pair within 500 km is a row, so no recorded damage = $0.
  property = prop_hur, crop = crop_hur, people = people_hur (deaths + injuries / 10, x FEMA's value of a life).
Model, for each: share of value lost = P(any damage) (logistic) x share lost if damaged (gamma GLM).
  property  average of two halves, both on prop_hur:
            A = wind_cap55, coastal_x_wind_cap55, log_dist_km, coastal, pop_lat, log_pop
            B = wind_cap55, wind_excess_cap55, coastal_x_wind_cap55, log_wind_exposure, log_dist_km, coastal, log_density, log_pop
            value at risk = building value; damaged rows weighted value^0.5 within each storm; log_pop in the
            share-lost step only; one multiplier per storm category (learned inside the training storms)
  crop      wind_cap55, wind_excess_cap55, coastal_x_wind_cap55, log_wind_exposure, log_dist_km, coastal, pop_lat, late,
            log_h100, log_fwd_speed, forest_share, crop_share, log_pop; value = farm + timber; share capped at 10;
            same weighting and category multipliers
  people    wind_cap, coastal_x_wind_cap, log_dist_km, coastal, pop_lat; value = population; no multipliers
Split: train on 2000-2019 storms (148), test on 2020-2024 storms (46).
EAL: fitted on 2000-2019 damage, applied to every 2000-2024 storm on 2024 values, / 25; the county loss rate is then
priced on FEMA's own value at risk and compared with FEMA NRI hurricane EAL.
Outputs (outputs/): model2_test_2020_2024.csv, model2_vs_fema.csv (all / region / county size), model2_eal_by_county.csv
"""
