# %% [markdown]
# ## Shared helpers (identical in every notebook)
# Small, dependency-free versions of the model pieces: ridge logistic regression, gamma regression (log link), the
# two-part model (chance of any damage x share of value lost if damaged), and the scores.

# %%
import numpy as np
import pandas as pd
from pathlib import Path

DATA = Path("data")                     # folder written by build_data.py
YEARS, SEED, N_BOOT = 25, 42, 1000      # 2000-2024 seasons; random seed; storm bootstrap draws
TIERS = ["TD / TS", "Cat 1-2", "Cat 3+"]
POP_EDGES, POP_LAB = [-1, 1e4, 5e4, 2.5e5, 1e9], ["<10k", "10-50k", "50-250k", "250k+"]


def fit_logistic(X1, y, pen, iters=50):
    """Logistic regression by Newton steps. X1 includes the intercept column; pen = ridge penalty per column."""
    b, P = np.zeros(X1.shape[1]), np.diag(pen)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(X1 @ b, -30, 30)))
        step = np.linalg.solve((X1 * (p * (1 - p))[:, None]).T @ X1 + P, X1.T @ (y - p) - P @ b)
        b += step
        if np.abs(step).max() < 1e-8:
            break
    return b


def fit_gamma(X1, y, w, pen, iters=200):
    """Gamma regression, log link, by iteratively reweighted least squares with step halving. w = row weights."""
    w, P = w / w.mean(), np.diag(pen)
    b = np.zeros(X1.shape[1]); b[0] = np.log(np.sum(w * y) / np.sum(w))
    def loss(b):
        mu = np.exp(np.clip(X1 @ b, -40, 10))
        return 2 * np.sum(w * ((y - mu) / mu - np.log(y / mu))) + b @ P @ b
    current = loss(b)
    for _ in range(iters):
        eta = np.clip(X1 @ b, -40, 10)
        z = eta + (y - np.exp(eta)) / np.exp(eta)
        step = np.linalg.solve((X1 * w[:, None]).T @ X1 + P, X1.T @ (w * z)) - b
        for _ in range(30):
            new = loss(b + step)
            if new <= current:
                break
            step /= 2
        b, previous, current = b + step, current, new
        if abs(previous - current) < 1e-9 * abs(previous):
            break
    return b


def two_part(df, fit, target, features, exposure="bldg_value", beta=1.0, size_only=(), rows=None, cap=1.0,
             details=False):
    """Share of `exposure` lost = P(any damage) x share lost if damaged.
    fit        rows used for fitting (training storms)
    beta       weight of a damaged row in the size model = exposure^beta / sum over its storm of exposure^beta
               (every storm counts equally; beta < 1 lets small counties shape the curve)
    size_only  features used in the size model but not in the chance model
    rows       optional mask: model applies only to these rows (others predict 0), e.g. coastal counties for surge
    cap        maximum predicted share lost"""
    e = df[exposure].to_numpy(float)
    usable = e > 0 if rows is None else (e > 0) & rows
    ratio = np.where(usable, df[target].to_numpy(float) / np.where(e > 0, e, 1), 0.0)
    fit = fit & usable
    X = df[features].to_numpy(float)
    mean, sd = X[fit].mean(0), X[fit].std(0)
    X1 = np.column_stack([np.ones(len(X)), (X - mean) / np.where(sd > 0, sd, 1)])
    pen = np.r_[0.0, np.ones(len(features))]
    keep = np.ones(X1.shape[1], bool)
    for f in size_only:
        keep[1 + list(features).index(f)] = False
    b_chance = np.zeros(X1.shape[1])
    b_chance[keep] = fit_logistic(X1[fit][:, keep], (ratio[fit] > 0).astype(float), pen[keep])
    pos = fit & (ratio > 0)
    eb = e[pos] ** beta
    w = eb / pd.Series(eb).groupby(df.storm_id.to_numpy()[pos]).transform("sum").to_numpy()
    b_size = fit_gamma(X1[pos], ratio[pos], w, pen)
    chance = 1 / (1 + np.exp(-np.clip(X1 @ b_chance, -30, 30)))
    pred = np.where(usable, np.minimum(chance * np.exp(np.clip(X1 @ b_size, -40, 10)), cap), 0.0)
    if details:
        return pred, pd.DataFrame({"feature": ["intercept"] + list(features), "chance": b_chance, "size": b_size})
    return pred


def row_dev(y, mu, p=1.5):
    """Tweedie deviance per row (power 1.5): the skill score for zero-heavy, skewed losses."""
    mu = np.maximum(mu, 1e-12)
    return 2 * (y ** (2 - p) / ((1 - p) * (2 - p)) - y * mu ** (1 - p) / (1 - p) + mu ** (2 - p) / (2 - p))


def gini(actual, pred):
    """Normalized Gini: are the dollars in the counties the model ranks riskiest? 1 = perfect ranking."""
    def raw(a, p):
        a = np.asarray(a, float)[np.lexsort((np.arange(len(p)), -np.asarray(p, float)))]
        return (a.cumsum().sum() / a.sum() - (len(a) + 1) / 2) / len(a)
    return raw(actual, pred) / raw(actual, actual)


def pr_auc(y, score):
    """Average precision of 'any damage' at the storm x county level."""
    o = np.argsort(-score, kind="mergesort"); y = y[o]
    tp = np.cumsum(y); prec = tp / np.arange(1, len(y) + 1)
    return float(np.sum(prec * y) / np.sum(y))


def ratio_ci(df, pred, rec, mask, n_boot=N_BOOT, seed=SEED):
    """predicted / recorded within `mask`, with a 95% interval from resampling whole storms."""
    s, ns = pd.factorize(df.storm_id)[0], df.storm_id.nunique()
    P = np.bincount(s[mask], weights=pred[mask], minlength=ns); R = np.bincount(s[mask], weights=rec[mask], minlength=ns)
    W = np.random.default_rng(seed).multinomial(ns, np.ones(ns) / ns, size=n_boot)
    b = (W @ P) / np.maximum(W @ R, 1)
    return P.sum() / R.sum(), *np.percentile(b, [2.5, 97.5])


def scores(df, pred, rec, exposure="bldg_value"):
    """Held-out scores. pred and rec in dollars per storm x county row."""
    e = df[exposure].to_numpy(float)
    null = np.zeros(len(df))                     # baseline: one national loss ratio from the training storms
    for r in range(3):
        fold = df[f"fold_all_r{r}"].to_numpy()
        for k in range(5):
            held, fit = fold == k, fold != k
            null[held] += rec[fit].sum() / e[fit].sum() * e[held] / 3
    out = {"D2 (Tweedie 1.5)": 1 - row_dev(rec / 1e6, pred / 1e6).sum() / row_dev(rec / 1e6, null / 1e6).sum()}
    out["bias total"] = pred.sum() / rec.sum()
    for t in TIERS:
        m = (df.storm_strength == t).to_numpy(); out[f"bias {t}"] = pred[m].sum() / rec[m].sum()
    pop = df.population.to_numpy()
    for lab, lo, hi in zip(POP_LAB, POP_EDGES[:-1], POP_EDGES[1:]):
        m = (pop > lo) & (pop <= hi)
        pt, l, h = ratio_ci(df, pred, rec, m)
        out[f"bias pop {lab}"], out[f"  95% CI {lab}"] = round(pt, 3), f"{l:.2f}-{h:.2f}"
    c = pd.factorize(df.fips)[0]
    pe, re_ = np.bincount(c, weights=pred) / YEARS, np.bincount(c, weights=rec) / YEARS
    out["MAE county EAL ($M/yr)"] = np.mean(np.abs(pe - re_)) / 1e6
    out["Gini county EAL"] = gini(re_, pe)
    out["PR-AUC any damage"] = pr_auc((rec > 0).astype(float), pred / np.maximum(e, 1))
    st = pd.DataFrame({"s": df.storm_id, "p": pred, "r": rec}).groupby("s").sum(); st = st[st.r > 1e7]
    out["storm total spread (sd log pred/rec)"] = np.log(np.maximum(st.p, 1) / st.r).std()
    return pd.Series(out)


# ---- shared data preparation and test loop ----
_cpi = pd.read_csv(DATA / "cpi_monthly.csv", parse_dates=["observation_date"])
_cpi = _cpi.groupby(_cpi.observation_date.dt.year).CPIAUCSL.mean()
VSL_2023 = 13.7e6 * _cpi[2023] / _cpi[2024]   # FEMA NRI value of a statistical life (2024 $) in 2023 $; 10 injuries = 1 death
KAPPA = 5.0                                    # shrinkage of the storm-category multipliers toward 1


def load_data():
    """Storm x county table with the inputs every model uses."""
    df = pd.read_csv(DATA / "model_data.csv", dtype={"fips": str})
    df["log_pop"] = np.log(np.maximum(df.population, 1))
    df["wind_cap55"] = df.wind_ms.clip(upper=55)
    df["wind_excess_cap55"] = df.wind_excess.clip(upper=55 - 17.5)
    df["coastal_x_wind_cap55"] = df.coastal * df.wind_excess_cap55
    ft = df.farm_timber_value.replace(0, np.nan)
    df["forest_share"] = (df.forest_value_usd2023 / ft).fillna(0).clip(0, 1)
    df["crop_share"] = (df.crop_value_usd2023 / ft).fillna(0).clip(0, 1)
    df["late"] = (df.month >= 9).astype(float)
    df["log_h100"] = np.log1p(df.hours_within_100km.fillna(0))
    df["tier"] = df.storm_strength.map({t: i for i, t in enumerate(TIERS)})
    df["people_usd"] = df.people_equiv * VSL_2023         # recorded deaths + injuries/10, in dollars
    return df


def add_rma_label(df):
    """Crop-insurance hurricane indemnity given to the storm that passed the county in the month of loss (or the
    month before); best_usd = max(NOAA crop, insurance) per storm x county."""
    rma = pd.read_csv(DATA / "rma_hurricane_county_month.csv", dtype={"fips": str})
    keys = df[["storm_id", "fips", "year", "month", "wind_ms"]]
    same = keys.sort_values("wind_ms", ascending=False).drop_duplicates(["fips", "year", "month"])
    a = rma.merge(same, on=["fips", "year", "month"], how="left")
    miss = a.storm_id.isna()
    prev = keys.assign(month=keys.month + 1).sort_values("wind_ms", ascending=False).drop_duplicates(["fips", "year", "month"])
    a = pd.concat([a[~miss], a[miss].drop(columns=["storm_id", "wind_ms"]).merge(prev, on=["fips", "year", "month"], how="left")])
    lab = a[a.storm_id.notna()].groupby(["storm_id", "fips"]).usd.sum().clip(lower=0).rename("rma_usd").reset_index()
    df = df.drop(columns=[c for c in ("rma_usd",) if c in df]).merge(lab, on=["storm_id", "fips"], how="left").fillna({"rma_usd": 0})
    df["best_usd"] = np.maximum(df.crop_usd, df.rma_usd)
    return df


def tier_factors(rec, pred, tier, sid):
    """One multiplier per storm category = (recorded / predicted)^(n / (n + KAPPA)), n = storms in the category."""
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


def heldout(df, fn, expo, rec_col, tier_factor=True):
    """Held-out dollars for every row: whole storms held out (3 repeats x 5 folds, averaged). If tier_factor, one
    multiplier per storm category is learned from inner held-out predictions on the training storms only.
    Also returns the raw (no multiplier) held-out dollars, used to set the final multipliers."""
    e, rec = df[expo].to_numpy(float), df[rec_col].to_numpy(float)
    tier, sid = df.tier.to_numpy(), df.storm_id.to_numpy()
    out, raw = np.zeros(len(df)), np.zeros(len(df))
    for r in range(3):
        fold = df[f"fold_all_r{r}"].to_numpy()
        for k in range(5):
            held, fit = fold == k, fold != k
            p = fn(df, fit) * e
            tf = np.ones(3)
            if tier_factor:
                inner, ioof = inner_folds(df, fit, seed=SEED + 10 * r + k), np.zeros(len(df))
                for j in range(5):
                    ih, ifit = fit & (inner == j), fit & (inner != j)
                    ioof[ih] = (fn(df, ifit) * e)[ih]
                tf = tier_factors(rec[fit], ioof[fit], tier[fit], sid[fit])
            out[held] += (p * tf[tier])[held] / 3
            raw[held] += p[held] / 3
    return out, raw


def eal_2024(df, fn, expo, expo24, tf, scale=1.0):
    """Fit on all storms; predict every 2000-2024 storm on 2024 exposure (and 2024 population); x category
    multiplier; / 25 seasons. Returns $ per county per year."""
    new = df.copy()
    new[expo], new["population"] = df[expo24], df.population_2024
    new["log_pop"] = np.log(np.maximum(new.population, 1))
    both = pd.concat([df, new], ignore_index=True)
    share = fn(both, np.r_[np.ones(len(df), bool), np.zeros(len(new), bool)])[len(df):]
    dollars = share * df[expo24].to_numpy(float) * scale * tf[df.tier.to_numpy()]
    return pd.Series(dollars).groupby(df.fips.to_numpy()).sum() / YEARS


def group_file(prop, crop, people):
    """Group deliverable columns, one row per county (all 3,109 counties; 0 where never within 500 km)."""
    cty = pd.read_csv(DATA / "counties.csv", dtype={"fips": str})
    out = pd.DataFrame({"fips": cty.fips, "hazard": "hurricane"})
    for name, s in (("crop_eal_usd", crop), ("property_eal_usd", prop), ("people_eal_usd", people)):
        out[name] = out.fips.map(s).fillna(0).round(0)
    out["total_eal_usd"] = out.crop_eal_usd + out.property_eal_usd + out.people_eal_usd
    return out


def vs_fema(gf, df, crop_rec_col="crop_usd"):
    """Our EAL vs FEMA's published EAL vs the recorded average (that year's exposure), by county population."""
    cty = pd.read_csv(DATA / "counties.csv", dtype={"fips": str}).set_index("fips")
    t = gf.set_index("fips").join(cty)
    rec = df.groupby("fips")[["prop_usd", crop_rec_col, "people_usd"]].sum() / YEARS
    t = t.join(rec).fillna(0)
    t["group"] = pd.cut(t.population, POP_EDGES, labels=POP_LAB).astype(str)
    rows = []
    for lab, g in [("all", t)] + [(l, t[t.group == l]) for l in POP_LAB]:
        for what, ours, fema, recd in (("property", "property_eal_usd", "nri_hrcn_eal_bldg_usd2023", "prop_usd"),
                                       ("crop", "crop_eal_usd", "nri_hrcn_eal_ag_usd2023", crop_rec_col),
                                       ("people", "people_eal_usd", "nri_hrcn_eal_pope_usd2023", "people_usd")):
            o, f, r = g[ours].sum() / 1e6, g[fema].sum() / 1e6, g[recd].sum() / 1e6
            rows.append({"group": lab, "damage": what, "ours $M/yr": o, "FEMA $M/yr": f, "recorded $M/yr": r,
                         "ours / recorded": o / r, "FEMA / recorded": f / r, "FEMA / ours": f / o})
    return pd.DataFrame(rows).set_index(["damage", "group"]).round(2)
