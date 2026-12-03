# %% [markdown]
# # Simple proxy estimates (side model): crop and small-county damage from ratios
# **Purpose.** Two transparent, no-model estimates that can be explained in one sentence each, to present next to the
# statistical models as a rough check on where FEMA (and NOAA records) may understate losses.
#
# - **Proxy A: crop from the property loss ratio.** If a storm destroyed x% of a county's building value, assume it
#   also destroyed x% of its farm + timber value: `crop proxy = (property damage / building value) x farm value`.
#   Variant A2 leaves out storm-surge damage (surge hits coastal buildings, not inland fields).
# - **Proxy B: small counties from nearby larger counties.** Larger counties (50k+ people) are better reported. For
#   each storm and each smaller county (<50k), take the loss ratio of larger counties within `RADIUS` km that felt
#   similar wind (within `DWIND` m/s), and apply it to the small county's building value (and, scaled like A*, its farm value).
#
# Both use recorded damage only (no fitting), so they inherit NOAA's gaps in the counties they borrow from. They are
# checked against independent crop-insurance records, against recorded damage, and against FEMA.

# %%
RADIUS = 150.0     # km: how far to look for larger "donor" counties (Proxy B)
DWIND = 5.0        # m/s: donors must have felt wind within this of the small county
SMALL = 5e4        # population below which a county is "small"

# %%
#INCLUDE common.py

# %% [markdown]
# ## 1. Data, and the crop-insurance check label

# %%
df = pd.read_csv(DATA / "model_data.csv", dtype={"fips": str})
cty = pd.read_csv(DATA / "counties.csv", dtype={"fips": str}).set_index("fips")
rma = pd.read_csv(DATA / "rma_hurricane_county_month.csv", dtype={"fips": str})
keys = df[["storm_id", "fips", "year", "month", "wind_ms"]]
same = keys.sort_values("wind_ms", ascending=False).drop_duplicates(["fips", "year", "month"])
a = rma.merge(same, on=["fips", "year", "month"], how="left")
miss = a.storm_id.isna()
prev = keys.assign(month=keys.month + 1).sort_values("wind_ms", ascending=False).drop_duplicates(["fips", "year", "month"])
a = pd.concat([a[~miss], a[miss].drop(columns=["storm_id", "wind_ms"]).merge(prev, on=["fips", "year", "month"], how="left")])
lab = a[a.storm_id.notna()].groupby(["storm_id", "fips"]).usd.sum().clip(lower=0).rename("insured_usd").reset_index()
df = df.merge(lab, on=["storm_id", "fips"], how="left").fillna({"insured_usd": 0})
df["best_crop_usd"] = np.maximum(df.crop_usd, df.insured_usd)          # max of NOAA crop and insurance
df["group"] = pd.cut(df.population, POP_EDGES, labels=POP_LAB).astype(str)
print(f"{len(df):,} storm x county pairs; recorded crop: NOAA ${df.crop_usd.sum() / 1e9:.1f}B, "
      f"insured ${df.insured_usd.sum() / 1e9:.1f}B, best ${df.best_crop_usd.sum() / 1e9:.1f}B (2000-2024)")

# %% [markdown]
# ## 2. Proxy A: crop loss = property loss ratio x farm value

# %%
share_all = np.minimum(df.prop_usd / df.bldg_value.where(df.bldg_value > 0), 1).fillna(0)
share_ns = np.minimum((df.prop_usd - df.prop_surge_usd).clip(lower=0) / df.bldg_value.where(df.bldg_value > 0), 1).fillna(0)
df["proxyA_crop"] = share_all * df.farm_timber_value
df["proxyA2_crop"] = share_ns * df.farm_timber_value


def compare(col_pred, cols_rec, by="group"):
    g = df.groupby(by)
    out = pd.DataFrame({"proxy $M/yr": g[col_pred].sum() / YEARS / 1e6})
    for c in cols_rec:
        out[f"{c} $M/yr"] = g[c].sum() / YEARS / 1e6
        out[f"proxy / {c}"] = g[col_pred].sum() / g[c].sum()
    tot = out.sum(); tot[[c for c in out if c.startswith("proxy / ")]] = [df[col_pred].sum() / df[c].sum() for c in cols_rec]
    out.loc["all"] = tot
    return out.reindex(POP_LAB + ["all"]).round(2)


print("Proxy A (all property damage):"); display(compare("proxyA_crop", ["crop_usd", "insured_usd", "best_crop_usd"]))
print("Proxy A2 (property damage without surge):"); display(compare("proxyA2_crop", ["crop_usd", "insured_usd", "best_crop_usd"]))

# %% [markdown]
# **Crops lose a far larger share of their value than buildings** (a storm that damages 0.1% of a county's buildings
# can flatten a large share of a standing cotton or pecan crop), so the raw proxy is much too low. **Proxy A\*** scales
# it by one national factor k so its total equals the recorded best crop total. One factor cannot change how the
# estimate is spread across counties, so the comparison by county size below is still informative. k is learned on
# training storms only (held-out storms get a k from the other folds).

# %%
kA = np.zeros(len(df))
for r in range(3):
    fold = df[f"fold_all_r{r}"].to_numpy()
    for k_ in range(5):
        h, fit = fold == k_, fold != k_
        kA[h] += df.best_crop_usd[fit].sum() / df.proxyA2_crop[fit].sum() / 3
K_ALL = df.best_crop_usd.sum() / df.proxyA2_crop.sum()
df["proxyAstar_crop"] = df.proxyA2_crop * kA
print(f"k (all storms) = {K_ALL:.1f}: crops lose about {K_ALL:.0f}x the share of value that buildings lose in the same storm")
display(compare("proxyAstar_crop", ["crop_usd", "insured_usd", "best_crop_usd"]))

# %% [markdown]
# **Does it point at the right storms and counties?** Rank agreement with the independent insurance record
# (Spearman), and how often the proxy is positive where insurance paid but NOAA recorded no crop damage.

# %%
st = df.groupby("storm_id")[["proxyA2_crop", "crop_usd", "insured_usd"]].sum()
st = st[(st.insured_usd > 0) | (st.crop_usd > 0)]
ins_only = (df.insured_usd > 0) & (df.crop_usd == 0)
pd.Series({"storms compared": len(st),
           "storm totals: rank corr proxy vs insurance": st.proxyA2_crop.rank().corr(st.insured_usd.rank()),
           "storm totals: rank corr NOAA crop vs insurance": st.crop_usd.rank().corr(st.insured_usd.rank()),
           "pairs insured but NOAA crop = 0": int(ins_only.sum()),
           "  of these, proxy > 0": f"{(df.proxyA2_crop[ins_only] > 0).mean():.0%}"}).to_frame("value")

# %% [markdown]
# ## 3. Proxy B: small counties take the loss ratio of nearby larger counties

# %%
codes, counties = pd.factorize(df.fips)
c = cty.reindex(counties)
lat, lon = np.radians(c.pop_lat.to_numpy()), np.radians(c.pop_lon.to_numpy())
dist = 6371 * 2 * np.arcsin(np.sqrt(np.sin((lat[:, None] - lat) / 2) ** 2
                                    + np.cos(lat[:, None]) * np.cos(lat) * np.sin((lon[:, None] - lon) / 2) ** 2))
P, E, W = df.prop_usd.to_numpy(float), df.bldg_value.to_numpy(float), df.wind_ms.to_numpy(float)
pop = df.population.to_numpy()


def donor_ratio(targets, donors_ok):
    """Per row in `targets`: sum of donors' damage / sum of donors' building value, donors = rows of the same storm
    with donors_ok, within RADIUS km and within DWIND m/s of the target's wind (the target itself excluded)."""
    ratio, n_donor = np.full(len(df), np.nan), np.zeros(len(df), int)
    for _, idx in df.groupby("storm_id").indices.items():
        t, d = idx[targets[idx]], idx[donors_ok[idx]]
        if len(t) == 0 or len(d) == 0:
            continue
        near = (dist[codes[t]][:, codes[d]] <= RADIUS) & (np.abs(W[t][:, None] - W[d][None]) <= DWIND) & (t[:, None] != d[None])
        num, den = near @ P[d], near @ E[d]
        ok = den > 0
        ratio[t[ok]], n_donor[t[ok]] = num[ok] / den[ok], near.sum(1)[ok]
    return ratio, n_donor


large, small = pop >= SMALL, pop < SMALL
# validation where reporting is best: estimate LARGE counties from OTHER large counties, compare with their records
v_ratio, _ = donor_ratio(large, large)
vm = large & np.isfinite(v_ratio)
print(f"check on large counties ({vm.sum():,} pairs with donors): proxy / recorded = {(v_ratio[vm] * E[vm]).sum() / P[vm].sum():.2f}; "
      f"county-total rank corr = {pd.Series(np.bincount(codes[vm], weights=v_ratio[vm] * E[vm])).rank().corr(pd.Series(np.bincount(codes[vm], weights=P[vm])).rank()):.2f}")
ratio_b, n_d = donor_ratio(small, large)
has = small & np.isfinite(ratio_b)
df["proxyB_prop"] = np.where(has, ratio_b * E, np.nan)
df["proxyB_crop"] = np.where(has, ratio_b * df.farm_timber_value * K_ALL, np.nan)   # crop: scaled by k as in A*
print(f"small-county pairs: {small.sum():,}; with at least one donor: {has.sum():,} ({has.sum() / small.sum():.0%})")

# %%
m = has
g = df[m].groupby("group")
outB = pd.DataFrame({"pairs with donors": g.size(),
                     "recorded property $M/yr": g.prop_usd.sum() / YEARS / 1e6,
                     "proxy B property $M/yr": g.proxyB_prop.sum() / YEARS / 1e6,
                     "proxy / recorded property": g.proxyB_prop.sum() / g.prop_usd.sum(),
                     "best crop $M/yr": g.best_crop_usd.sum() / YEARS / 1e6,
                     "proxy B crop $M/yr": g.proxyB_crop.sum() / YEARS / 1e6,
                     "proxy / best crop": g.proxyB_crop.sum() / g.best_crop_usd.sum()}).reindex(["<10k", "10-50k"])
zero_rec = m & (df.prop_usd == 0) & (df.proxyB_prop > 0)
display(outB.round(2))
print(f"small-county pairs with $0 recorded property but proxy > 0: {zero_rec.sum():,} "
      f"(proxy ${df.proxyB_prop[zero_rec].sum() / YEARS / 1e6:.0f}M/yr), of which wind >= 25 m/s: {(zero_rec & (W >= 25)).sum():,}")

# %% [markdown]
# **Reading Proxy B.** Proxy / recorded > 1 means larger neighbours lost a bigger share than the small county
# reported (possible under-reporting); < 1 means the small county lost more (in line with small counties losing a
# larger share at the same wind, round 11). The check on large counties shows how well the method works where records
# are most complete.

# %% [markdown]
# ## 4. County EAL from the proxies vs FEMA (2024 values, 25 seasons)

# %%
fv = df.farm_timber_value_2024.to_numpy(float); bv = df.bldg_value_2024.to_numpy(float)
dfe = pd.DataFrame({"fips": df.fips,
                    "proxyAstar_crop": share_ns * fv * K_ALL,
                    "proxyB_prop": np.where(has, ratio_b * bv, 0), "proxyB_crop": np.where(has, ratio_b * fv * K_ALL, 0),
                    "recorded_prop": P, "best_crop": df.best_crop_usd}).groupby("fips").sum() / YEARS
t = dfe.reindex(cty.index).fillna(0).join(cty[["population", "nri_hrcn_eal_bldg_usd2023", "nri_hrcn_eal_ag_usd2023"]])
t["group"] = pd.cut(t.population, POP_EDGES, labels=POP_LAB)
g = t.groupby("group", observed=True)
pd.DataFrame({"FEMA ag $M/yr": g.nri_hrcn_eal_ag_usd2023.sum() / 1e6, "proxy A* crop $M/yr": g.proxyAstar_crop.sum() / 1e6,
              "recorded best crop $M/yr": g.best_crop.sum() / 1e6,
              "FEMA ag / proxy A*": g.nri_hrcn_eal_ag_usd2023.sum() / g.proxyAstar_crop.sum(),
              "FEMA bldg $M/yr": g.nri_hrcn_eal_bldg_usd2023.sum() / 1e6, "proxy B property $M/yr (small only)": g.proxyB_prop.sum() / 1e6,
              "recorded property $M/yr": g.recorded_prop.sum() / 1e6}).round(1)

# %%
t.drop(columns=["group"]).round(0).to_csv("proxy_estimates_by_county.csv")
print("saved proxy_estimates_by_county.csv")
