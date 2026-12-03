# %% [markdown]
# # Model 2/3: explainable hurricane property-damage model
# **Purpose.** Predict property damage for every storm x county pair (2000-2024) from storm physics, test it on
# storms the model never saw, and turn it into each county's expected annual loss (EAL). Every coefficient is
# readable, so each difference from FEMA can be explained.
#
# **Model** (two-part GLMs, average of two members):
# - **A**: chance of any damage (logistic) x share of building value lost if damaged (gamma), total property
# - **B**: the same two-part model fitted separately to wind, surge (coastal counties only) and rain damage, summed
#
# **Choices, each with a data reason** (details in `sandbox/ROUND11_DECISIONS.md`):
# 1. Wind effect held flat above 55 m/s (few pairs above it; 50 under-predicted major hurricanes).
# 2. Within each storm, damaged counties weighted by exposure^0.5, so small counties help shape the curve.
# 3. County population enters the share-lost step only (small counties lose a larger share at the same wind),
#    not the any-damage step (small counties have fewer damage records, which may be under-reporting).
# 4. One multiplier per storm category (TD/TS, Cat 1-2, Cat 3+), learned only from training storms.
#
# **Test.** Whole storms held out: 3 repeats x 5 folds (storms balanced by category and damage). Inside every
# training set, a second (inner) split of storms learns the category multipliers, so nothing sees test storms.
# Trained on KNN-filled labels (`prop_usd_imp`), scored on recorded NOAA damage (`prop_usd`).

# %%
#INCLUDE common.py

# %% [markdown]
# ## 1. Load data and build inputs

# %%
df = pd.read_csv(DATA / "model_data.csv", dtype={"fips": str})
df["log_pop"] = np.log(np.maximum(df.population, 1))
CAP = 55
df["wind_cap55"] = df.wind_ms.clip(upper=CAP)
df["wind_excess_cap55"] = df.wind_excess.clip(upper=CAP - 17.5)
df["coastal_x_wind_cap55"] = df.coastal * df.wind_excess_cap55
df["tier"] = df.storm_strength.map({t: i for i, t in enumerate(TIERS)})
print(f"{len(df):,} storm x county pairs, {df.storm_id.nunique()} storms, {df.fips.nunique():,} counties; "
      f"{(df.prop_usd == 0).mean():.0%} have $0 recorded")

# %% [markdown]
# ## 2. Data basis: do small counties lose a larger share at the same storm and wind?
# Within each storm and wind band, compare the loss ratio (damage / building value) of counties under 50k people
# with larger ones.

# %%
d = df[df.wind_ms >= 17.5].assign(small=lambda x: x.population < 5e4,
                                   band=lambda x: pd.cut(x.wind_ms, [17.5, 25, 33, 43, 99]))
cell = d.groupby(["storm_id", "band", "small"], observed=True).agg(L=("prop_usd", "sum"), E=("bldg_value", "sum")).unstack("small").dropna()
cell = cell[(cell[("L", True)] > 0) & (cell[("L", False)] > 0)]
lr = np.log((cell[("L", True)] / cell[("E", True)]) / (cell[("L", False)] / cell[("E", False)])).to_numpy()
rng = np.random.default_rng(SEED)
ci = np.exp(np.percentile([np.median(rng.choice(lr, len(lr))) for _ in range(N_BOOT)], [2.5, 97.5]))
print(f"{len(lr)} storm x wind-band cells: small counties lose {np.exp(np.median(lr)):.2f}x the share "
      f"(95% {ci[0]:.2f}-{ci[1]:.2f}); higher in {np.mean(lr > 0):.0%} of cells")

# %% [markdown]
# ## 3. The model

# %%
A = ["wind_cap55", "coastal_x_wind_cap55", "log_dist_km", "coastal", "pop_lat", "log_pop"]
B = ["wind_cap55", "wind_excess_cap55", "coastal_x_wind_cap55", "log_wind_exposure", "log_dist_km", "coastal",
     "log_density", "log_pop"]
BETA, SIZE_ONLY, KAPPA = 0.5, ["log_pop"], 5.0


def model(df, fit):
    """Share of building value lost, per row (fitted on `fit` rows)."""
    kw = dict(beta=BETA, size_only=SIZE_ONLY)
    a = two_part(df, fit, "prop_usd_imp", A, **kw)
    b = (two_part(df, fit, "prop_wind_usd_imp", B, **kw)
         + two_part(df, fit, "prop_surge_usd", B, rows=(df.coastal == 1).to_numpy(), **kw)
         + two_part(df, fit, "prop_rain_usd", B, **kw))
    return np.minimum((a + b) / 2, 1.0)


def baseline_k12(df, fit):
    """Current group-file model (K12): wind flat above 50 m/s, exposure weights, no population, no tier factor."""
    a = two_part(df, fit, "prop_usd_imp", ["wind_cap", "coastal_x_wind_cap", "log_dist_km", "coastal", "pop_lat"])
    Bk = ["wind_cap", "wind_excess_cap", "coastal_x_wind_cap", "log_wind_exposure", "log_dist_km", "coastal", "log_density"]
    b = (two_part(df, fit, "prop_wind_usd_imp", Bk) + two_part(df, fit, "prop_surge_usd", Bk, rows=(df.coastal == 1).to_numpy())
         + two_part(df, fit, "prop_rain_usd", Bk))
    return np.minimum((a + b) / 2, 1.0)


def tier_factors(rec, pred, tier, sid):
    """One multiplier per storm category = (recorded / predicted)^(n / (n + KAPPA)), n = storms in that category."""
    f = np.ones(3)
    for t in range(3):
        m = tier == t; n = len(np.unique(sid[m]))
        if pred[m].sum() > 0 and n:
            f[t] = (rec[m].sum() / pred[m].sum()) ** (n / (n + KAPPA))
    return f


def inner_folds(df, fit, k=5, seed=SEED):
    """Split the training storms into k folds, balanced by category and recorded damage."""
    s = df[fit].groupby("storm_id").agg(tier=("tier", "first"), rec=("prop_usd", "sum"))
    rng, out = np.random.default_rng(seed), {}
    for _, g in s.sort_values("rec", ascending=False).groupby("tier"):
        off = rng.integers(k)
        for i, sid in enumerate(g.index):
            out[sid] = (i + off) % k
    return df.storm_id.map(out).fillna(-1).to_numpy()

# %% [markdown]
# ## 4. Held-out test (whole storms held out, nested category multipliers)

# %%
e, rec = df.bldg_value.to_numpy(float), df.prop_usd.to_numpy(float)
tier, sid = df.tier.to_numpy(), df.storm_id.to_numpy()
pred_final, pred_k12 = np.zeros(len(df)), np.zeros(len(df))
for r in range(3):
    fold = df[f"fold_all_r{r}"].to_numpy()
    for k in range(5):
        held, fit = fold == k, fold != k
        inner, ioof = inner_folds(df, fit, seed=SEED + 10 * r + k), np.zeros(len(df))
        for j in range(5):                                   # inner held-out predictions on training storms only
            ih, ifit = fit & (inner == j), fit & (inner != j)
            ioof[ih] = (model(df, ifit) * e)[ih]
        tf = tier_factors(rec[fit], ioof[fit], tier[fit], sid[fit])
        pred_final[held] += (model(df, fit) * e * tf[tier])[held] / 3
        pred_k12[held] += (baseline_k12(df, fit) * e)[held] / 3
    print(f"repeat {r + 1}/3 done")

res = pd.DataFrame({"K12 (current)": scores(df, pred_k12, rec), "Final model": scores(df, pred_final, rec)})
res

# %% [markdown]
# **Reading the table.** Bias = predicted / recorded (1 = unbiased). Small-county intervals are wide: Cameron
# Parish (Hurricane Rita, recorded damage 2.9x its building value) is about half of the <10k group's dollars.

# %%
band = pd.cut(df.wind_ms, [0, 17.5, 33, 43, 50, 60, 99]).astype(str)
pd.DataFrame({"pairs": df.groupby(band).size(),
              "recorded $B": pd.Series(rec).groupby(band.to_numpy()).sum() / 1e9,
              "K12 pred/rec": pd.Series(pred_k12).groupby(band.to_numpy()).sum() / pd.Series(rec).groupby(band.to_numpy()).sum(),
              "final pred/rec": pd.Series(pred_final).groupby(band.to_numpy()).sum() / pd.Series(rec).groupby(band.to_numpy()).sum()}).round(2)

# %%
st = pd.DataFrame({"storm": df.name, "pred": pred_final, "rec": rec}).groupby("storm").sum().sort_values("rec", ascending=False).head(10)
st.assign(pred=st.pred / 1e9, rec=st.rec / 1e9, ratio=st.pred / st.rec).round(2).rename(columns={"pred": "pred $B", "rec": "recorded $B"})

# %% [markdown]
# ## 5. Final model on all storms: coefficients, damage curves, county EAL

# %%
allfit = np.ones(len(df), bool)
raw = np.zeros(len(df))
for r in range(3):
    fold = df[f"fold_all_r{r}"].to_numpy()
    for k in range(5):
        raw[fold == k] += (model(df, fold != k) * e)[fold == k] / 3
TF = tier_factors(rec, raw, tier, sid)
print("category multipliers:", dict(zip(TIERS, TF.round(3))))
coef = []
for name, tgt, F, rows in [("A total", "prop_usd_imp", A, None), ("B wind", "prop_wind_usd_imp", B, None),
                           ("B surge", "prop_surge_usd", B, (df.coastal == 1).to_numpy()), ("B rain", "prop_rain_usd", B, None)]:
    _, c = two_part(df, allfit, tgt, F, beta=BETA, size_only=SIZE_ONLY, rows=rows, details=True)
    coef.append(c.assign(member=name))
pd.concat(coef).set_index(["member", "feature"]).round(3)

# %% [markdown]
# Coefficients are on standardized inputs (per 1 standard deviation). `chance` = log-odds of any damage; `size` =
# log share lost if damaged. `log_pop` has no chance coefficient by design.

# %%
def predict_rows(new):
    """Fit on all storms, predict share lost for new rows (appended, never fitted on)."""
    both = pd.concat([df, new[df.columns]], ignore_index=True)
    return model(both, np.r_[allfit, np.zeros(len(new), bool)])[len(df):]

base = df[df.prop_usd > 0].median(numeric_only=True)
grid = []
for coastal in (0, 1):
    for pop in (5e3, 1e5, 1e6):
        for w in (22, 30, 38, 46, 54):
            r_ = base.copy(); r_["coastal"], r_["population"], r_["wind_ms"] = coastal, pop, w
            r_["wind_cap55"] = min(w, CAP); r_["wind_excess_cap55"] = min(max(w - 17.5, 0), CAP - 17.5)
            r_["coastal_x_wind_cap55"] = coastal * r_["wind_excess_cap55"]; r_["log_pop"] = np.log(pop); r_["bldg_value"] = 1
            grid.append(r_)
grid = pd.DataFrame(grid)
for col in df.columns:
    if col not in grid:
        grid[col] = df[col].iloc[0]
grid["share lost %"] = predict_rows(grid) * 100
grid.pivot_table(index=["coastal", "population"], columns="wind_ms", values="share lost %").round(3)

# %%
new = df.copy()
new["bldg_value"], new["population"] = df.bldg_value_2024, df.population_2024
new["log_pop"] = np.log(np.maximum(new.population, 1))
dollars = predict_rows(new) * df.bldg_value_2024.to_numpy(float) * TF[tier]
kw = dict(beta=BETA, size_only=SIZE_ONLY)
def member(tgt, rows=None):
    both = pd.concat([df, new], ignore_index=True)
    rr = None if rows is None else (both.coastal == 1).to_numpy()
    return two_part(both, np.r_[allfit, np.zeros(len(new), bool)], tgt, B, rows=rr, **kw)[len(df):]
bw, bs, br = member("prop_wind_usd_imp"), member("prop_surge_usd", True), member("prop_rain_usd")
wind_share = np.divide(bw, bw + bs + br, out=np.ones_like(bw), where=(bw + bs + br) > 0)
eal = pd.DataFrame({"fips": df.fips, "property_eal_usd": dollars, "property_wind_eal_usd": dollars * wind_share,
                    "recorded_eal_usd": rec, "recorded_wind_eal_usd": df.prop_wind_usd}).groupby("fips").sum() / YEARS
print(f"Property EAL (2024 exposure): ${eal.property_eal_usd.sum() / 1e9:.2f}B/yr "
      f"(wind part ${eal.property_wind_eal_usd.sum() / 1e9:.2f}B); recorded average ${eal.recorded_eal_usd.sum() / 1e9:.2f}B/yr")

# %% [markdown]
# ## 6. Compare with FEMA (NRI hurricane building EAL, wind only by FEMA's definition)

# %%
cty = pd.read_csv(DATA / "counties.csv", dtype={"fips": str}).set_index("fips")
t = eal.reindex(cty.index).fillna(0).join(cty[["population", "nri_hrcn_eal_bldg_usd2023"]])
t["group"] = pd.cut(t.population, POP_EDGES, labels=POP_LAB)
g = t.groupby("group", observed=True).sum(numeric_only=True)
g.loc["all"] = t.sum(numeric_only=True)
pd.DataFrame({"counties": t.groupby("group", observed=True).size().reindex(g.index).fillna(len(t)).astype(int),
              "FEMA $M/yr": g.nri_hrcn_eal_bldg_usd2023 / 1e6, "ours (wind) $M/yr": g.property_wind_eal_usd / 1e6,
              "recorded wind $M/yr": g.recorded_wind_eal_usd / 1e6,
              "FEMA / recorded wind": g.nri_hrcn_eal_bldg_usd2023 / g.recorded_wind_eal_usd,
              "ours / recorded wind": g.property_wind_eal_usd / g.recorded_wind_eal_usd,
              "ours total $M/yr (wind+surge+rain)": g.property_eal_usd / 1e6}).round(2)

# %%
eal.reset_index().round(0).to_csv("model2_property_eal_by_county.csv", index=False)
print("saved model2_property_eal_by_county.csv")
