# %% [markdown]
# # Model 1: FEMA-style replica (benchmark)
# **Purpose.** Run FEMA's National Risk Index method on our data and our held-out storms, so its built-in flaws can
# be measured against recorded damage rather than just "we differ from FEMA".
#
# FEMA: **EAL = exposure x hits per year x historic loss ratio (HLR)**. The HLR is the average share of value lost per
# hit (hits with no recorded loss count as 0), blended from county -> surrounding area -> region -> nation with
# Bayesian credibility: a county with few past hits mostly gets the regional average.
#
# **Our replica.**
# - Hit = wind at the county >= `THR` m/s.
# - HLR per county from training storms only, blended with Buhlmann-Straub credibility (weight = n / (n + k),
#   k = within-county variance / between-county variance), the standard actuarial form of FEMA's step.
# - Held-out prediction = HLR x building value on every county the held-out storm hits (its real track, so only
#   the loss-ratio step is compared). The HLR ignores how strong the storm was at the county: that is the flaw.
#
# Change the settings in the next cell and rerun to see their effect.

# %%
THR = 17.5          # wind (m/s) that counts as a hit
RADIUS = 196.0      # km: "surrounding area" (FEMA uses a 196 km fishnet)
LEVELS = ["county", "surround", "region", "nation"]   # drop levels to switch off blending, e.g. ["county", "nation"]
KCOUNTY = None      # None = estimate county credibility from the data; a number fixes k (weight = n / (n + k))
TARGET = "prop"     # "prop" = all property damage; "wind" = wind damage only (FEMA's hurricane scope)

# %%
#INCLUDE common.py

# %% [markdown]
# ## 1. Load data

# %%
df = pd.read_csv(DATA / "model_data.csv", dtype={"fips": str})
cty = pd.read_csv(DATA / "counties.csv", dtype={"fips": str}).set_index("fips")
TRAIN_COL, REC_COL = {"prop": ("prop_usd_imp", "prop_usd"), "wind": ("prop_wind_usd_imp", "prop_wind_usd")}[TARGET]
codes, counties = pd.factorize(df.fips)
c = cty.reindex(counties)
lat, lon = np.radians(c.pop_lat.to_numpy()), np.radians(c.pop_lon.to_numpy())
dist = 6371 * 2 * np.arcsin(np.sqrt(np.sin((lat[:, None] - lat) / 2) ** 2
                                    + np.cos(lat[:, None]) * np.cos(lat) * np.sin((lon[:, None] - lon) / 2) ** 2))
rcodes, regions = pd.factorize(c.region.fillna("other"))
NC = len(counties)
hit = df.wind_ms.to_numpy() >= THR
rec = df[REC_COL].to_numpy(float)
print(f"hits: {hit.sum():,} pairs. Recorded $ outside hits: {rec[~hit].sum() / rec.sum():.1%}; "
      f"damaged pairs outside hits: {((rec > 0) & ~hit).sum() / (rec > 0).sum():.1%}")

# %% [markdown]
# ## 2. The FEMA-style loss ratio

# %%
def buhlmann(n, s1, s2):
    """Unit means and credibility weights Z = n / (n + k), Buhlmann-Straub method of moments."""
    m = np.divide(s1, n, out=np.zeros_like(s1), where=n > 0)
    ok = n >= 2
    epv = np.sum((s2 - s1 ** 2 / np.maximum(n, 1))[ok]) / max(np.sum(n[ok] - 1), 1)
    N, mu = n.sum(), s1.sum() / n.sum()
    vhm = (np.sum(n * (m - mu) ** 2) - (np.sum(n > 0) - 1) * epv) / (N - np.sum(n ** 2) / N)
    k = epv / vhm if vhm > 0 else np.inf
    return m, (n / (n + k) if np.isfinite(k) else np.zeros_like(n)), k


def fema_hlr(fit, levels=LEVELS):
    """Blended HLR per county from the hits among the `fit` rows."""
    h = fit & hit & (df.bldg_value.to_numpy() > 0)
    lr = np.where(h, df[TRAIN_COL].to_numpy(float) / np.maximum(df.bldg_value.to_numpy(float), 1), 0)
    n = np.bincount(codes[h], minlength=NC).astype(float)
    s1 = np.bincount(codes[h], weights=lr[h], minlength=NC); s2 = np.bincount(codes[h], weights=lr[h] ** 2, minlength=NC)
    est, info = np.full(NC, s1.sum() / n.sum()), {}
    if "region" in levels:
        nr, s1r, s2r = (np.bincount(rcodes, weights=x, minlength=len(regions)) for x in (n, s1, s2))
        m, z, info["k region"] = buhlmann(nr, s1r, s2r)
        est = (z * m + (1 - z) * est[0])[rcodes]
    if "surround" in levels:
        Aw = (dist <= RADIUS).astype(float)
        m, z, info["k surround"] = buhlmann(Aw @ n, Aw @ s1, Aw @ s2)
        est = z * m + (1 - z) * est
    if "county" in levels:
        m, z, info["k county"] = buhlmann(n, s1, s2)
        if KCOUNTY is not None:
            z = n / (n + KCOUNTY) if KCOUNTY > 0 else (n > 0).astype(float)
        if levels == ["county", "nation"]:
            z = (n > 0).astype(float)                       # no blending: the county's own average
        est = z * m + (1 - z) * est
    return est, n, info


def heldout(levels=LEVELS, hlr_fixed=None):
    e, pred = df.bldg_value.to_numpy(float), np.zeros(len(df))
    for r in range(3):
        fold = df[f"fold_all_r{r}"].to_numpy()
        for k in range(5):
            held, fit = fold == k, fold != k
            h = hlr_fixed if hlr_fixed is not None else fema_hlr(fit, levels)[0]
            pred[held] += (h[codes] * e * hit)[held] / 3
    return pred

# %% [markdown]
# ## 3. Held-out test

# %%
preds = {"county average only (no blending)": heldout(["county", "nation"]),
         "FEMA-style, blended": heldout(LEVELS),
         "FEMA's published HLR x our hits (not held out)": heldout(hlr_fixed=c.nri_hrcn_hlr_bldg.fillna(0).to_numpy())}
res = pd.DataFrame({n: scores(df, p, rec) for n, p in preds.items()})
res

# %% [markdown]
# **Reading the table.**
# - D² is very negative: the method predicts $0 outside hits, and every hit in a county costs the same, so it can't
#   tell a tropical storm from a Cat 4. Storm totals spread far more than a physical model's.
# - Category bias shows the flaw directly: weak storms far too high, major hurricanes too low. They cancel in the total.
# - County-EAL metrics (MAE, Gini) flatter any county-average method: across folds, held-out predictions add back up
#   to the county's own record. Judge it on category, size and storm-level rows.
# - Small counties: blending pulls counties with few hits toward regional averages (compare rows 1 and 2).

# %%
_, _, info = fema_hlr(np.ones(len(df), bool))
print("credibility constants (all storms):", {k: round(v, 1) if np.isfinite(v) else "inf (county history gets 0 weight)" for k, v in info.items()})

# %% [markdown]
# ## 4. FEMA-style EAL and sensitivity to the hit threshold

# %%
def eal_for(thr):
    global hit
    old, hit = hit, df.wind_ms.to_numpy() >= thr
    hlr, n, _ = fema_hlr(np.ones(len(df), bool))
    hits = np.bincount(codes[hit], minlength=NC)
    e24 = df.groupby("fips").bldg_value_2024.first().reindex(counties).to_numpy(float)
    out = pd.DataFrame({"fips": counties, "hits": hits, "hlr": hlr, "eal_usd": hlr * e24 * hits / YEARS})
    p = heldout(); m = df.population.to_numpy() < 1e4
    summary = {"threshold m/s": thr, "hit pairs": int(hit.sum()), "EAL $B/yr": out.eal_usd.sum() / 1e9,
               "held-out bias": p.sum() / rec.sum(), "held-out bias <10k": p[m].sum() / rec[m].sum()}
    hit = old
    return out, summary

rows = [eal_for(t)[1] for t in (15, 17.5, 20, 25, 33)]
pd.DataFrame(rows).round(3)

# %% [markdown]
# ## 5. FEMA's published factors vs ours, by county size
# FEMA's published EAL = its exposure x annual frequency x HLR. Our hits/yr use the `THR` rule over 2000-2024, so
# frequency and loss per hit are defined differently; only their product (EAL) is directly comparable.

# %%
eal_ours, _ = eal_for(THR)
t = cty.join(eal_ours.set_index("fips"), how="left").fillna({"hits": 0, "eal_usd": 0})
t["recorded_usd"] = (df.groupby("fips")[REC_COL].sum() / YEARS).reindex(t.index).fillna(0)
t["group"] = pd.cut(t.population, POP_EDGES, labels=POP_LAB)
g = t.groupby("group", observed=True)
pd.DataFrame({"counties": g.size(),
              "FEMA EAL $M/yr": g.nri_hrcn_eal_bldg_usd2023.sum() / 1e6,
              "FEMA-style replica $M/yr": g.eal_usd.sum() / 1e6,
              "recorded $M/yr": g.recorded_usd.sum() / 1e6,
              "FEMA / recorded": g.nri_hrcn_eal_bldg_usd2023.sum() / g.recorded_usd.sum(),
              "FEMA hits/yr (exposure-wtd)": {k: np.average(x.nri_hrcn_afreq.fillna(0), weights=x.nri_hrcn_exp_bldg_usd2023.fillna(0) + 1) for k, x in g},
              "our hits/yr (exposure-wtd)": {k: np.average(x.hits / YEARS, weights=x.nri_hrcn_exp_bldg_usd2023.fillna(0) + 1) for k, x in g}}).round(3)

# %%
eal_ours.round(6).to_csv(f"model1_fema_style_eal_thr{THR:g}_{TARGET}.csv", index=False)
print("saved", f"model1_fema_style_eal_thr{THR:g}_{TARGET}.csv")
