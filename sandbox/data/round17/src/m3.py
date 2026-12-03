"""Model 3: best overall - wind + surge GLMs (people: frequency x severity table).

    python3 final_models/model3_best_wind_surge.py

Damage (y): NY Fed / NOAA records matched to a storm, wind-type (Hurricane / Tropical Storm / Tropical Depression,
High Wind, Strong Wind, Tornado) + surge (Storm Surge/Tide, Coastal Flood). Rain floods (Flood, Flash Flood) are
excluded because FEMA files them under Inland Flooding, which cannot be split by cause. Compared with FEMA's
Hurricane + Coastal Flooding EAL, the two FEMA hazards these records belong to. No recorded damage = $0.
  property = prop_ws (trained on prop_ws_imp = with KNN fill, as wind part + surge part)
  crop     = best_ws = max(NOAA wind + surge crop damage, hurricane-coded crop-insurance payout)
  people   = people_ws (deaths + injuries / 10 from wind + surge records, x FEMA's value of a life)
Models:
  property  two-part GLM (P(any damage) x share lost), average of two halves:
            A = on prop_ws_imp: wind_cap55, coastal_x_wind_cap55, log_dist_km, coastal, pop_lat, log_pop
            B = wind part (prop_wind_usd_imp) + surge part (prop_surge_usd, coastal counties only), each on
                wind_cap55, wind_excess_cap55, coastal_x_wind_cap55, log_wind_exposure, log_dist_km, coastal, log_density, log_pop
            damaged rows weighted value^0.5 within each storm; log_pop in the share-lost step only;
            one multiplier per storm category (learned inside the training storms)
  crop      the model-2 crop GLM on best_ws, with category multipliers
  people    frequency x severity table: pooled share of population lost per cell of county wind band x storm category
            x coastal (2000-2019 storms). EAL as for the GLMs (2000-2024 storms on 2024 values / 25), which is what
            the round-17 run did; `--history` instead uses 1975-2025 storm tracks (51 seasons) -> people about 12% lower
Split: train on 2000-2019 storms (148), test on 2020-2024 storms (46).
EAL priced on FEMA's own value at risk. Outputs (outputs/): model3_test_2020_2024.csv, model3_vs_fema.csv,
model3_eal_by_county.csv
"""
