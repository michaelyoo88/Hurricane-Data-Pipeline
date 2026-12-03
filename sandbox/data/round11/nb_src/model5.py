# %% [markdown]
# # Model 5: hurricane crop (and timber) damage, compared with FEMA
# **Purpose.** Estimate each county's expected annual crop loss from hurricanes and compare it with FEMA's National
# Risk Index agriculture EAL, with attention to rural counties.
#
# **Labels.** Two independent records, both lower bounds of the true loss:
# - **NOAA** crop damage matched to the storm (NY Fed). FEMA's loss data (SHELDUS) is built from the same NOAA records.
# - **Crop insurance**: USDA RMA indemnities with cause hurricane / tropical storm / tropical depression, matched to
#   the storm that passed the county in the month of loss (or the month before). Insured crops only, no timber.
# - **Best** = the larger of the two per storm x county (a max avoids double counting). The model trains on this.
#
# **Model.** Two-part GLM on share of farm + timber value lost: chance of any damage x share lost if damaged.
# Inputs: county wind (flat above 55 m/s), hours of strong wind, distance, coastal, latitude, late season (Sep-Nov:
# harvest, open cotton bolls, mature trees), rain proxies (hours within 100 km, forward speed), forest and crop share
# of farm value, and county population (share-lost step only). One multiplier per storm category, learned inside
# training storms. Tested on whole held-out storms (3 repeats x 5 folds).

# %%
#INCLUDE common.py

# %% [markdown]
# ## 1. Build the crop-insurance label

# %%
df = pd.read_csv(DATA / "model_data.csv", dtype={"fips": str})
rma = pd.read_csv(DATA / "rma_hurricane_county_month.csv", dtype={"fips": str})
keys = df[["storm_id", "fips", "year", "month", "wind_ms"]]
same = keys.sort_values("wind_ms", ascending=False).drop_duplicates(["fips", "year", "month"])
a = rma.merge(same, on=["fips", "year", "month"], how="left")
miss = a.storm_id.isna()                                   # no storm that month: try a storm the month before
prev = keys.assign(month=keys.month + 1).sort_values("wind_ms", ascending=False).drop_duplicates(["fips", "year", "month"])
a = pd.concat([a[~miss], a[miss].drop(columns=["storm_id", "wind_ms"]).merge(prev, on=["fips", "year", "month"], how="left")])
lab = a[a.storm_id.notna()].groupby(["storm_id", "fips"]).usd.sum().clip(lower=0).rename("rma_usd").reset_index()  # a few net-negative adjustments -> 0
df = df.merge(lab, on=["storm_id", "fips"], how="left").fillna({"rma_usd": 0})
df["noaa_usd"] = df.crop_usd
df["best_usd"] = np.maximum(df.noaa_usd, df.rma_usd)
print(f"insured hurricane indemnity ${rma.usd.sum() / 1e9:.2f}B; matched to a storm ${df.rma_usd.sum() / 1e9:.2f}B")

# %% [markdown]
# ## 2. Label audit: how much does NOAA (FEMA's source) miss?

# %%
both = (df.rma_usd > 0)
print(f"pairs with insured hurricane crop loss: {both.sum():,}; of these with NO NOAA crop record: "
      f"{(both & (df.noaa_usd == 0)).sum():,} ({(both & (df.noaa_usd == 0)).sum() / both.sum():.0%})")
s = df.groupby(["storm_id", "name"]).agg(noaa_musd=("noaa_usd", "sum"), insured_musd=("rma_usd", "sum")) / 1e6
print(f"storms with NOAA crop damage: {(s.noaa_musd > 0).sum()}, with insured losses: {(s.insured_musd > 0).sum()}")
s.sort_values("insured_musd", ascending=False).head(10).round(1)

# %% [markdown]
# ## 3. Inputs and model

# %%
CAP = 55
df["wind_cap55"] = df.wind_ms.clip(upper=CAP)
df["wind_excess_cap55"] = df.wind_excess.clip(upper=CAP - 17.5)
df["coastal_x_wind_cap55"] = df.coastal * df.wind_excess_cap55
ft = df.farm_timber_value.replace(0, np.nan)
df["forest_share"] = (df.forest_value_usd2023 / ft).fillna(0).clip(0, 1)
df["crop_share"] = (df.crop_value_usd2023 / ft).fillna(0).clip(0, 1)
df["late"] = (df.month >= 9).astype(float)
df["log_h100"] = np.log1p(df.hours_within_100km.fillna(0))
df["log_pop"] = np.log(np.maximum(df.population, 1))
df["tier"] = df.storm_strength.map({t: i for i, t in enumerate(TIERS)})

FEATS = ["wind_cap55", "wind_excess_cap55", "coastal_x_wind_cap55", "log_wind_exposure", "log_dist_km", "coastal",
         "pop_lat", "late", "log_h100", "log_fwd_speed", "forest_share", "crop_share", "log_pop"]
LABEL, BETA, SIZE_ONLY, KAPPA = "best_usd", 0.5, ["log_pop"], 5.0
EXPO = "farm_timber_value"


def model(df, fit, label=LABEL):
    """Share of farm + timber value lost (capped at 10: timber is a stock and can exceed a year's sales)."""
    return two_part(df, fit, label, FEATS, exposure=EXPO, beta=BETA, size_only=SIZE_ONLY, cap=10.0)


def baseline(df, fit):
    """Current group-file crop model: NOAA label, wind flat above 50 m/s, 5 inputs, exposure weights."""
    return two_part(df, fit, "noaa_usd", ["wind_cap", "coastal_x_wind_cap", "log_dist_km", "coastal", "pop_lat"],
                    exposure=EXPO, cap=10.0)


def tier_factors(rec, pred, tier, sid):
    f = np.ones(3)
    for t in range(3):
        m = tier == t; n = len(np.unique(sid[m]))
        if pred[m].sum() > 0 and n:
            f[t] = (rec[m].sum() / pred[m].sum()) ** (n / (n + KAPPA))
    return f


def inner_folds(df, fit, k=5, seed=SEED):
    s = df[fit].groupby("storm_id").agg(tier=("tier", "first"), rec=("prop_usd", "sum"))
    rng, out = np.random.default_rng(seed), {}
    for _, g in s.sort_values("rec", ascending=False).groupby("tier"):
        off = rng.integers(k)
        for i, sid in enumerate(g.index):
            out[sid] = (i + off) % k
    return df.storm_id.map(out).fillna(-1).to_numpy()

# %% [markdown]
# ## 4. Held-out test

# %%
e, tier, sid = df[EXPO].to_numpy(float), df.tier.to_numpy(), df.storm_id.to_numpy()
rec = df[LABEL].to_numpy(float)
pred, pred_base = np.zeros(len(df)), np.zeros(len(df))
for r in range(3):
    fold = df[f"fold_all_r{r}"].to_numpy()
    for k in range(5):
        held, fit = fold == k, fold != k
        inner, ioof = inner_folds(df, fit, seed=SEED + 10 * r + k), np.zeros(len(df))
        for j in range(5):
            ih, ifit = fit & (inner == j), fit & (inner != j)
            ioof[ih] = (model(df, ifit) * e)[ih]
        tf = tier_factors(rec[fit], ioof[fit], tier[fit], sid[fit])
        pred[held] += (model(df, fit) * e * tf[tier])[held] / 3
        pred_base[held] += (baseline(df, fit) * e)[held] / 3
    print(f"repeat {r + 1}/3 done")

res = {}
for lab_ in ("best_usd", "noaa_usd", "rma_usd"):
    for n, p in (("current crop model", pred_base), ("final crop model", pred)):
        res[(f"scored on {lab_}", n)] = scores(df, p, df[lab_].to_numpy(float), exposure=EXPO)
pd.DataFrame(res)

# %% [markdown]
# **Reading the table.** D² is near 0: crop loss for a single storm x county is essentially unpredictable (labels
# are sparse and Hurricane Michael alone is a third of NOAA crop dollars). County totals are well ranked (Gini) and,
# against the best label, unbiased by storm category. Against insurance alone, both models are far above 1 because
# insurance covers only insured crops and no timber.

# %% [markdown]
# ## 5. Final model on all storms and county crop EAL

# %%
allfit = np.ones(len(df), bool)
raw = np.zeros(len(df))
for r in range(3):
    fold = df[f"fold_all_r{r}"].to_numpy()
    for k in range(5):
        raw[fold == k] += (model(df, fold != k) * e)[fold == k] / 3
TF = tier_factors(rec, raw, tier, sid)
print("category multipliers:", dict(zip(TIERS, TF.round(3))))
_, coef = two_part(df, allfit, LABEL, FEATS, exposure=EXPO, beta=BETA, size_only=SIZE_ONLY, cap=10.0, details=True)
coef.set_index("feature").round(3)

# %%
new = df.copy()
new[EXPO], new["population"] = df.farm_timber_value_2024, df.population_2024
new["log_pop"] = np.log(np.maximum(new.population, 1))
both_ = pd.concat([df, new], ignore_index=True)
share = model(both_, np.r_[allfit, np.zeros(len(new), bool)])[len(df):]
dollars = share * df.farm_timber_value_2024.to_numpy(float) * TF[tier]
eal = pd.DataFrame({"fips": df.fips, "crop_eal_usd": dollars, "noaa_usd": df.noaa_usd, "insured_usd": df.rma_usd,
                    "best_usd": df.best_usd}).groupby("fips").sum() / YEARS
print(f"crop EAL (2024 farm + timber value): ${eal.crop_eal_usd.sum() / 1e6:.0f}M/yr; recorded best "
      f"${eal.best_usd.sum() / 1e6:.0f}M/yr, NOAA only ${eal.noaa_usd.sum() / 1e6:.0f}M/yr, insured only ${eal.insured_usd.sum() / 1e6:.0f}M/yr")

# %% [markdown]
# ## 6. Compare with FEMA's agriculture EAL

# %%
cty = pd.read_csv(DATA / "counties.csv", dtype={"fips": str}).set_index("fips")
t = eal.reindex(cty.index).fillna(0).join(cty[["population", "nri_hrcn_eal_ag_usd2023", "nri_hrcn_exp_ag_usd2023"]])
t["group"] = pd.cut(t.population, POP_EDGES, labels=POP_LAB)
g = t.groupby("group", observed=True).sum(numeric_only=True)
g.loc["all"] = t.sum(numeric_only=True)
pd.DataFrame({"FEMA ag EAL $M/yr": g.nri_hrcn_eal_ag_usd2023 / 1e6, "our crop EAL $M/yr": g.crop_eal_usd / 1e6,
              "recorded best $M/yr": g.best_usd / 1e6, "NOAA only $M/yr": g.noaa_usd / 1e6,
              "FEMA / recorded": g.nri_hrcn_eal_ag_usd2023 / g.best_usd,
              "ours / recorded": g.crop_eal_usd / g.best_usd}).round(2)

# %%
t.drop(columns=["group"]).round(0).to_csv("model5_crop_eal_by_county.csv")
print("saved model5_crop_eal_by_county.csv")
