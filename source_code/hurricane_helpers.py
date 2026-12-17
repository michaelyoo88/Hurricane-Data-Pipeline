"""Settings and functions shared by the notebooks in source_code/.

Everything that encodes a project decision (years, distances, wind thresholds, the random seed) is set here once,
so every notebook uses the same values.
"""
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------------------------- folders
HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "source"      # raw downloads (not in git; see README for links)
DATA = HERE / "data"                 # tables written by 01_data_preparation
OUTPUTS = HERE / "outputs"           # result tables written by the model notebooks
FIGURES = HERE / "figures"           # figures written by 05_visualizations
for folder in (DATA, OUTPUTS, FIGURES):
    folder.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------------------------- random seed
SEED = 42

# ---------------------------------------------------------------------------------------------- years
STORM_YEARS = (1975, 2025)        # storms read from HURDAT2
LABEL_YEARS = (1996, 2024)        # years with NY Fed damage records
MODEL_YEARS = (2000, 2024)        # storms used for modeling (yearly exposure starts in 2000)
TRAIN_YEARS = (2000, 2019)
TEST_YEARS = (2020, 2024)
DOLLAR_YEAR = 2023                # every dollar amount is in 2023 dollars
NRI_DOLLAR_MONTH = "2024-12"      # FEMA NRI v1.20 values are in December 2024 dollars

# ---------------------------------------------------------------------------------------------- distances and wind
MATCH_RADIUS_KM = 500             # a storm "reaches" a county if its center passes this close
NEAR_KM = 100                     # for "hours within 100 km"
KT_TO_MS = 0.514444
WIND_DECAY = 0.5                  # Rankine vortex: how fast wind fades outside the eyewall
TROPICAL_STORM_MS = 17.5          # 34 knots
HURRICANE_MS = 32.9               # 64 knots

# ---------------------------------------------------------------------------------------------- scope and damage records
DROP_STATES = {"02", "15", "60", "66", "69", "72", "78"}      # Alaska, Hawaii, territories
CT_OLD_COUNTIES = {"09001", "09003", "09005", "09007", "09009", "09011", "09013", "09015"}
HURRICANE_GROUP = "Hurricane/Tropical Storm"   # NY Fed group: hurricane, tropical storm, tropical depression
PROPERTY_WEIGHT = "Housing"                    # NY Fed weighting scheme for property and crop damage
PEOPLE_WEIGHT = "Population"                   # NY Fed weighting scheme for deaths and injuries

# ---------------------------------------------------------------------------------------------- money
VSL = 13.7e6                                   # FEMA NRI value of a statistical life (2024 dollars)
TO_2023_FROM_2024 = 0.971325408872329          # 2023 / 2024 annual-average CPI-U
VSL_2023 = VSL * TO_2023_FROM_2024

# ---------------------------------------------------------------------------------------------- modeling
TIERS = ["TD / TS", "Cat 1-2", "Cat 3+"]       # storm category, from the strongest wind any county felt
KAPPA = 5.0                                    # shrinkage of the storm-category multipliers toward 1
POP_EDGES = [-1, 1e4, 5e4, 2.5e5, 1e9]
POP_LAB = ["<10k", "10-50k", "50-250k", "250k+"]
EXPO_2024 = {"bldg_value": "bldg_value_2024", "farm_timber_value": "farm_timber_value_2024",
             "population": "population_2024"}
LABEL = {"property": "prop_hur", "crop": "crop_hur", "people": "people_hur"}
EXPOSURE = {"property": "bldg_value", "crop": "farm_timber_value", "people": "population"}
REGIONS = {"Gulf: TX-LA": ["TX", "LA"], "Gulf: MS-AL": ["MS", "AL"], "Florida": ["FL"], "Georgia": ["GA"],
           "Carolinas: SC-NC": ["SC", "NC"], "Mid-Atlantic: VA-NY": ["VA", "MD", "DE", "DC", "NJ", "PA", "NY"],
           "New England": ["CT", "RI", "MA", "NH", "VT", "ME"]}


# ============================================================================================== geography and storms
def haversine_km(lat1, lon1, lat2, lon2):
    """Distance in km between points on the Earth (degrees in, works on numpy arrays)."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def willoughby_rmax_km(vmax_ms, lat):
    """Radius of maximum wind (storm size), Willoughby, Darling & Rahn (2006), Monthly Weather Review 134:1102-1120."""
    return 46.4 * np.exp(-0.0155 * vmax_ms + 0.0169 * lat)


def rankine_wind_ms(vmax_ms, rmax_km, dist_km):
    """Modified Rankine vortex: full Vmax inside Rmax, then fading as (Rmax / distance) ** WIND_DECAY."""
    return vmax_ms * np.minimum(1.0, rmax_km / dist_km) ** WIND_DECAY


def region_of(state):
    """Region name for a two-letter state code (states outside the hurricane coast -> 'Inland / other')."""
    for name, states in REGIONS.items():
        if state in states:
            return name
    return "Inland / other"


# ============================================================================================== inflation
def cpi_factors():
    """factor[year] converts that year's dollars to 2023 dollars (yearly average of monthly CPI-U)."""
    cpi = pd.read_csv(SOURCE / "cpi_monthly.csv")
    cpi["year"] = cpi["observation_date"].str[:4].astype(int)
    by_year = cpi.groupby("year")["CPIAUCSL"]
    yearly = by_year.mean()[by_year.size() == 12]
    return yearly[DOLLAR_YEAR] / yearly


def cpi_month_factor(month):
    """Converts dollars of one month (e.g. '2024-12') to 2023 dollars."""
    cpi = pd.read_csv(SOURCE / "cpi_monthly.csv")
    cpi["year"] = cpi["observation_date"].str[:4].astype(int)
    base = cpi.loc[cpi.year == DOLLAR_YEAR, "CPIAUCSL"].mean()
    return base / cpi.loc[cpi.observation_date.str[:7] == month, "CPIAUCSL"].iloc[0]


# ============================================================================================== two-part GLM
def fit_logistic(X1, y, pen, iters=50):
    """Ridge-penalized logistic regression (Newton steps). X1 includes the intercept column."""
    b, P = np.zeros(X1.shape[1]), np.diag(pen)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(X1 @ b, -30, 30)))
        step = np.linalg.solve((X1 * (p * (1 - p))[:, None]).T @ X1 + P, X1.T @ (y - p) - P @ b)
        b += step
        if np.abs(step).max() < 1e-8:
            break
    return b


def fit_gamma(X1, y, w, pen, iters=200):
    """Ridge-penalized gamma GLM with log link (weighted IRLS with step halving)."""
    w, P = w / w.mean(), np.diag(pen)
    b = np.zeros(X1.shape[1])
    b[0] = np.log(np.sum(w * y) / np.sum(w))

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


def two_part(df, fit, target, features, exposure="bldg_value", beta=1.0, size_only=None, cap=1.0,
             return_parts=False):
    """Share of `exposure` lost = P(any damage) x share lost if damaged.

    Stage 1: ridge logistic regression on "any damage" (features minus size_only).
    Stage 2: gamma GLM (log link) on the share lost, damaged rows only; each damaged row is weighted
             exposure**beta / (sum over its storm), so every storm counts equally.
    fit: boolean mask of the training rows. Returns a predicted share for every row.
    """
    e = df[exposure].to_numpy(float)
    usable = e > 0
    ratio = np.where(usable, df[target].to_numpy(float) / np.where(e > 0, e, 1), 0.0)
    fit = fit & usable

    # standardize inputs on the training rows
    X = df[features].to_numpy(float)
    mean, sd = X[fit].mean(axis=0), X[fit].std(axis=0)
    X1 = np.column_stack([np.ones(len(X)), (X - mean) / np.where(sd > 0, sd, 1)])
    pen = np.r_[0.0, np.ones(len(features))]                     # ridge penalty 1, intercept unpenalized

    # stage 1: chance of any damage (size_only inputs left out)
    keep = np.ones(X1.shape[1], bool)
    for name in (size_only or []):
        keep[1 + list(features).index(name)] = False
    b_chance = np.zeros(X1.shape[1])
    b_chance[keep] = fit_logistic(X1[fit][:, keep], (ratio[fit] > 0).astype(float), pen[keep])

    # stage 2: share lost if damaged
    damaged = fit & (ratio > 0)
    storm = df.storm_id.to_numpy()[damaged]
    eb = e[damaged] ** beta
    w = eb / pd.Series(eb).groupby(storm).transform("sum").to_numpy()
    b_size = fit_gamma(X1[damaged], ratio[damaged], w, pen)

    chance = 1 / (1 + np.exp(-np.clip(X1 @ b_chance, -30, 30)))
    share = np.exp(np.clip(X1 @ b_size, -40, 10))
    if return_parts:
        return np.where(usable, chance, 0.0), np.where(usable, np.minimum(share, cap), 0.0)
    return np.where(usable, np.minimum(chance * share, cap), 0.0)


def inner_folds(df, fit, k=5, seed=SEED):
    """Split the training storms into k folds, balanced by storm category and recorded damage."""
    s = df[fit].groupby("storm_id").agg(tier=("tier", "first"), rec=("prop_usd", "sum"))
    rng, out = np.random.default_rng(seed), {}
    for _, g in s.sort_values("rec", ascending=False).groupby("tier"):
        off = rng.integers(k)
        for i, sid in enumerate(g.index):
            out[sid] = (i + off) % k
    return df.storm_id.map(out).fillna(-1).to_numpy()


def tier_factors(rec, pred, tier, sid):
    """One multiplier per storm category = (recorded / predicted) ** (n / (n + KAPPA)), n = storms in the category."""
    f = np.ones(3)
    for t in range(3):
        m = tier == t
        n = len(np.unique(sid[m]))
        if pred[m].sum() > 0 and n:
            f[t] = (rec[m].sum() / pred[m].sum()) ** (n / (n + KAPPA))
    return f


def fit_with_multipliers(df, model, exposure, label, use_multipliers, train):
    """Fit `model` on the training storms; learn the category multipliers on 5 inner folds of those storms.
    Returns (predicted dollars for every row, multipliers)."""
    e, rec = df[exposure].to_numpy(float), df[label].to_numpy(float)
    tier, sid = df.tier.to_numpy(), df.storm_id.to_numpy()
    raw = model(df, train) * e
    multipliers = np.ones(3)
    if use_multipliers:
        inner, held_out = inner_folds(df, train), np.zeros(len(df))
        for j in range(5):
            held, fit_rows = train & (inner == j), train & (inner != j)
            held_out[held] = (model(df, fit_rows) * e)[held]
        multipliers = tier_factors(rec[train], held_out[train], tier[train], sid[train])
    return raw * multipliers[tier], multipliers


def predict_on(model, df, fit, new):
    """Fit `model` on df[fit] and predict the share lost for the rows of `new` (never fitted on)."""
    both = pd.concat([df, new], ignore_index=True)
    return model(both, np.r_[fit, np.zeros(len(new), bool)])[len(df):]


def predict_2024_values(model, df, exposure, train):
    """Predicted share lost for every storm x county row as if it happened on 2024 county values."""
    new = df.copy()
    new[exposure], new["population"] = df[EXPO_2024[exposure]], df.population_2024
    new["log_pop"] = np.log(np.maximum(new.population, 1))
    return predict_on(model, df, train, new)


# ============================================================================================== scores
def tweedie_deviance(y, mu, p=1.5):
    """Tweedie deviance of each row (p = 1.5), used for D2."""
    mu = np.maximum(mu, 1e-12)
    return 2 * (y ** (2 - p) / ((1 - p) * (2 - p)) - y * mu ** (1 - p) / (1 - p) + mu ** (2 - p) / (2 - p))


def gini(actual, pred):
    """Normalized Gini: 1 = predictions rank the actual losses perfectly."""
    def raw(a, p):
        a = np.asarray(a, float)[np.lexsort((np.arange(len(p)), -np.asarray(p, float)))]
        return (a.cumsum().sum() / a.sum() - (len(a) + 1) / 2) / len(a)
    return raw(actual, pred) / raw(actual, actual)


def test_scores(df, pred, rec, exposure, train, test):
    """D2, bias overall / by storm category / by county size, and Gini on the test storms.
    D2's null model = the training period's national loss ratio."""
    e = df[exposure].to_numpy(float)
    null = rec[train].sum() / e[train].sum() * e
    t = test
    out = {"D2 (pairs)": 1 - tweedie_deviance(rec[t] / 1e6, pred[t] / 1e6).sum()
                             / tweedie_deviance(rec[t] / 1e6, null[t] / 1e6).sum(),
           "bias": pred[t].sum() / rec[t].sum()}
    for k, name in enumerate(TIERS):
        m = t & (df.tier.to_numpy() == k)
        out[f"bias {name}"] = pred[m].sum() / rec[m].sum() if rec[m].sum() > 0 else np.nan
    pop = df.population.to_numpy()
    for name, lo, hi in zip(POP_LAB, POP_EDGES[:-1], POP_EDGES[1:]):
        m = t & (pop > lo) & (pop <= hi)
        out[f"bias {name}"] = pred[m].sum() / rec[m].sum() if rec[m].sum() > 0 else np.nan
    county = df.fips[t].to_numpy()
    out["Gini (county totals)"] = gini(pd.Series(rec[t]).groupby(county).sum().to_numpy(),
                                       pd.Series(pred[t]).groupby(county).sum().to_numpy())
    return out


# ============================================================================================== FEMA comparison
def county_groups(cty):
    """Groupings used to report results: all counties, region, county population."""
    size = pd.cut(cty.population, POP_EDGES, labels=POP_LAB).astype(str)
    return {"all": pd.Series("all", index=cty.index), "region": cty.region, "county size": size}


def on_fema_value(eal, cty, category):
    """Turn a county EAL on our value at risk into a loss rate and price it on FEMA's own value at risk."""
    ours = cty[EXPOSURE[category]]
    fema = {"property": cty.fema_exp_bldg, "crop": cty.fema_exp_ag, "people": cty.fema_exp_pop}[category]
    return (eal.reindex(cty.index).fillna(0) / ours.replace(0, np.nan)).fillna(0) * fema


def compare_with_fema(eal, fema, cty, **labels):
    """Our EAL vs FEMA's, summed nationally, by region and by county size ($M per year)."""
    rows = []
    for dim, groups in county_groups(cty).items():
        for g, idx in pd.Series(cty.index, index=cty.index).groupby(groups.to_numpy()):
            i = idx.index
            f = fema[i].sum()
            rows.append({**labels, "by": dim, "group": g, "ours $M/yr": eal[i].sum() / 1e6, "FEMA $M/yr": f / 1e6,
                         "ours / FEMA": eal[i].sum() / f if f else np.nan})
    return rows
