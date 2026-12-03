# %% [markdown]
# # Group-file model (K12): hurricane EAL for property, crop and people, compared with FEMA
# **Purpose.** The model behind the group's county file (`hurricane_eal_by_county.csv`): it predicts property, crop
# and people losses for every storm x county pair (2000-2024) from storm physics, and turns them into each county's
# expected annual loss (EAL). Compared with FEMA's National Risk Index it found hurricane crop losses about 2x
# FEMA's (FEMA's agriculture EAL is low, most of all in rural counties).
#
# **Model.** For each loss type: **chance of any damage (logistic) x share of value lost if damaged (gamma)**,
# every storm weighted equally. Inputs (4 + latitude): wind at the county (held flat above 50 m/s), coastal x wind,
# distance to the storm, coastal, population-weighted latitude.
# - **Property** = average of that model and the same two-part model fitted separately to wind, surge (coastal
#   counties only) and rain damage (with also hours of strong wind and density), summed. Exposure = building value.
# - **Crop** (incl. timber): exposure = farm + timber sales. **People**: deaths + injuries/10, exposure = population,
#   priced at FEMA's value of a statistical life (2023 dollars).
# - Labels with likely missing damage are filled from similar counties hit by the same storm (KNN), section 2.
#
# **Test.** Whole storms held out: 3 repeats x 5 folds (storms balanced by category and damage). Trained on the
# KNN-filled labels, scored on recorded damage.

# %%
#INCLUDE common.py

# %% [markdown]
# ## 1. Load data

# %%
df = pd.read_csv(DATA / "model_data.csv", dtype={"fips": str})
df["log_value_pc"] = np.log(df.bldg_value / df.population)
VSL_2023 = 13.7e6 * 0.971325408872329           # FEMA NRI v1.20 value of a statistical life, Dec-2024 -> 2023 dollars
print(f"{len(df):,} storm x county pairs, {df.storm_id.nunique()} storms, {df.fips.nunique():,} counties")
pd.DataFrame({"recorded $B (2000-2024)": [df.prop_usd.sum() / 1e9, df.crop_usd.sum() / 1e9, df.people_equiv.sum() * VSL_2023 / 1e9],
              "share of pairs with any": [(df.prop_usd > 0).mean(), (df.crop_usd > 0).mean(), (df.people_equiv > 0).mean()]},
             index=["property", "crop", "people"]).round(3)

# %% [markdown]
# ## 2. Fill likely missing damage (KNN within each storm)
# NOAA records $0 for some counties that clearly had damage. For each storm x county, look at its 10 most similar
# counties hit by the same storm (wind, distance, coastal, density, value per person).
# - **Property**: $0 at 25+ m/s wind and at least half of the neighbours recorded damage -> add
#   (share of neighbours with damage) x (their median share lost) x building value.
# - **Crop**: $0 at 17.5+ m/s, the county has farms, at least half of the neighbours recorded crop damage -> same rule.
# The fill adds about 0.7% to recorded property dollars; it mainly fixes which counties count as damaged.

# %%
K, KNN_FEATS = 10, ["wind_ms", "log_dist_km", "coastal", "log_density", "log_value_pc"]


def knn_stats(df, label, k=K):
    X = df[KNN_FEATS].to_numpy(float); X = (X - X.mean(0)) / X.std(0)
    ratio = (df[label] / df.bldg_value).to_numpy()
    share, med = np.full(len(df), np.nan), np.full(len(df), np.nan)
    for _, idx in df.groupby("storm_id").indices.items():
        if len(idx) < 3:
            continue
        D = ((X[idx][:, None, :] - X[idx][None]) ** 2).sum(-1); np.fill_diagonal(D, np.inf)
        r = ratio[idx][np.argsort(D, axis=1)[:, :min(k, len(idx) - 1)]]
        share[idx] = (r > 0).mean(1)
        pos = np.where(r > 0, r, np.nan); anyp = np.isfinite(pos).any(1)
        with np.errstate(all="ignore"):
            med[idx] = np.where(anyp, np.nanmedian(np.where(anyp[:, None], pos, 0), axis=1), np.nan)
    return pd.DataFrame({"nb_share": share, "nb_median_pos": med}, index=df.index)


nb = knn_stats(df, "prop_usd")
p_flag = ((df.prop_usd == 0) & (df.wind_ms >= 25) & (nb.nb_share >= 0.5) & nb.nb_median_pos.notna()).to_numpy()
p_add = np.where(p_flag, nb.nb_median_pos.fillna(0) * nb.nb_share.fillna(0) * df.bldg_value, 0.0)
df["prop_usd_imp"] = df.prop_usd + p_add
df["prop_wind_usd_imp"] = df.prop_wind_usd + p_add          # unrecorded damage counted as wind damage
nc = knn_stats(df, "crop_usd")
c_flag = ((df.crop_usd == 0) & (df.farm_timber_value > 0) & (df.wind_ms >= 17.5) & (nc.nb_share >= 0.5) & nc.nb_median_pos.notna()).to_numpy()
c_add = np.where(c_flag, (nc.nb_share * nc.nb_median_pos).fillna(0) * df.farm_timber_value, 0.0)
df["crop_usd_imp"] = df.crop_usd + c_add
print(f"filled: property {p_flag.sum()} pairs (+${p_add.sum() / 1e9:.2f}B), crop {c_flag.sum()} pairs (+${c_add.sum() / 1e6:.1f}M)")

# %% [markdown]
# ## 3. The model

# %%
J2 = ["wind_cap", "coastal_x_wind_cap", "log_dist_km", "coastal"]
FEATS = J2 + ["pop_lat"]
CAPPED = ["wind_cap", "wind_excess_cap", "coastal_x_wind_cap", "log_wind_exposure", "log_dist_km", "coastal", "log_density"]


def property_share(df, fit):
    a = two_part(df, fit, "prop_usd_imp", FEATS)
    b = (two_part(df, fit, "prop_wind_usd_imp", CAPPED)
         + two_part(df, fit, "prop_surge_usd", CAPPED, rows=(df.coastal == 1).to_numpy())
         + two_part(df, fit, "prop_rain_usd", CAPPED))
    return np.minimum((a + b) / 2, 1.0)


def crop_share(df, fit):
    return two_part(df, fit, "crop_usd_imp", FEATS, exposure="farm_timber_value", cap=10.0)


def people_share(df, fit):
    return two_part(df, fit, "people_equiv", FEATS, exposure="population", cap=1.0)


PARTS = {"property": (property_share, "bldg_value", "prop_usd", 1.0),
         "crop": (crop_share, "farm_timber_value", "crop_usd", 1.0),
         "people": (people_share, "population", "people_equiv", VSL_2023)}

# %% [markdown]
# ## 4. Held-out test (whole storms held out)

# %%
held = {p: np.zeros(len(df)) for p in PARTS}
for r in range(3):
    fold = df[f"fold_all_r{r}"].to_numpy()
    for k in range(5):
        h, fit = fold == k, fold != k
        for p, (fn, expo, _, _) in PARTS.items():
            held[p][h] += (fn(df, fit) * df[expo].to_numpy(float))[h] / 3
    print(f"repeat {r + 1}/3 done")

res = {}
for p, (_, expo, rec_col, usd) in PARTS.items():        # people scored in dollars (x value of a statistical life)
    res[p] = scores(df, held[p] * usd, df[rec_col].to_numpy(float) * usd, exposure=expo)
pd.DataFrame(res)

# %% [markdown]
# **Reading the table.** Bias = predicted / recorded on storms the model never saw (1 = unbiased). Known pattern:
# property is low overall because major water-driven storms (Katrina surge, Harvey rain) are missed, and weak storms
# are over-predicted. Crop and people labels are sparse, so their pair-level skill (D²) is low; county ranking (Gini)
# is the more useful check.

# %% [markdown]
# ## 5. Fit on all storms and build the county EAL file

# %%
allfit = np.ones(len(df), bool)
rows = pd.DataFrame({"fips": df.fips,
                     "property": property_share(df, allfit) * df.bldg_value_2024,
                     "crop": crop_share(df, allfit) * df.farm_timber_value_2024,
                     "people": people_share(df, allfit) * df.population_2024 * VSL_2023})
eal = rows.groupby("fips")[["crop", "property", "people"]].sum() / YEARS     # 25 seasons, 2024 exposure

cty = pd.read_csv(DATA / "counties.csv", dtype={"fips": str})
out = cty[["fips"]].set_index("fips").join(eal).fillna(0.0).round(0).astype("int64")
out = out.rename(columns={"crop": "crop_eal_usd", "property": "property_eal_usd", "people": "people_eal_usd"})
out["total_eal_usd"] = out.crop_eal_usd + out.property_eal_usd + out.people_eal_usd
out.insert(0, "hazard", "hurricane")
out = out.reset_index()[["fips", "hazard", "crop_eal_usd", "property_eal_usd", "people_eal_usd", "total_eal_usd"]]
assert len(out) == 3_109 and out.fips.is_unique and (out.total_eal_usd >= 0).all()
recorded = {"crop": df.crop_usd.sum(), "property": df.prop_usd.sum(), "people": df.people_equiv.sum() * VSL_2023}
pd.DataFrame({"EAL $B/yr (2024 exposure)": [out[f"{c}_eal_usd"].sum() / 1e9 for c in ("property", "crop", "people")] + [out.total_eal_usd.sum() / 1e9],
              "recorded average $B/yr (that year's exposure)": [recorded[c] / YEARS / 1e9 for c in ("property", "crop", "people")] + [sum(recorded.values()) / YEARS / 1e9]},
             index=["property", "crop", "people", "total"]).round(2)

# %% [markdown]
# ## 6. Compare with FEMA's National Risk Index (hurricane)

# %%
f = out.merge(cty, on="fips")
f["group"] = pd.cut(f.population, POP_EDGES, labels=POP_LAB)
fema = {"property": "nri_hrcn_eal_bldg_usd2023", "crop": "nri_hrcn_eal_ag_usd2023"}
tot = pd.DataFrame({"ours $B/yr": [f.property_eal_usd.sum() / 1e9, f.crop_eal_usd.sum() / 1e9],
                    "FEMA $B/yr": [f[fema["property"]].sum() / 1e9, f[fema["crop"]].sum() / 1e9]}, index=["property", "crop"])
tot["ours / FEMA"] = tot["ours $B/yr"] / tot["FEMA $B/yr"]
tot.round(2)

# %% [markdown]
# Our property EAL includes surge and rain damage; FEMA's hurricane EAL covers wind (FEMA treats coastal and riverine
# flooding as separate hazards). Crop: ours includes timber; FEMA's agriculture value does not.

# %%
g = f.groupby("group", observed=True)
pd.DataFrame({"counties": g.size(),
              "crop: ours $M/yr": g.crop_eal_usd.sum() / 1e6, "crop: FEMA $M/yr": g[fema["crop"]].sum() / 1e6,
              "crop: ours / FEMA": g.crop_eal_usd.sum() / g[fema["crop"]].sum(),
              "property: ours / FEMA": g.property_eal_usd.sum() / g[fema["property"]].sum(),
              "rank agreement (Spearman, total)": {k: x.total_eal_usd.rank().corr(x[fema["property"]].rank()) for k, x in g}}).round(2)

# %%
f["crop_gap"] = f.crop_eal_usd - f[fema["crop"]]
f.sort_values("crop_gap", ascending=False)[["fips", "county_name", "state", "population", "crop_eal_usd", fema["crop"]]].head(15) \
    .assign(crop_eal_usd=lambda x: (x.crop_eal_usd / 1e6).round(2), **{fema["crop"]: lambda x: (x[fema["crop"]] / 1e6).round(2)}) \
    .rename(columns={"crop_eal_usd": "ours crop $M/yr", fema["crop"]: "FEMA ag $M/yr"})

# %%
out.to_csv("group_model_hurricane_eal_by_county.csv", index=False)
print("saved group_model_hurricane_eal_by_county.csv (same columns as the group file)")
