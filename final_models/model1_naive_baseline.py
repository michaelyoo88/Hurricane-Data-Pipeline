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
# ============================================================================ shared helpers (identical in all 3 files)
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA, OUT = HERE / "data", HERE / "outputs"
OUT.mkdir(exist_ok=True)
SEED = 42                         # same seed as the original runs (inner storm folds)
KAPPA = 5.0                       # shrinkage of the storm-category multipliers
VSL_2023 = 13.7e6 * 0.971325408872329   # FEMA NRI value of a statistical life, 2023 $
TIERS = ["TD / TS", "Cat 1-2", "Cat 3+"]
POP_EDGES, POP_LAB = [-1, 1e4, 5e4, 2.5e5, 1e9], ["<10k", "10-50k", "50-250k", "250k+"]
SEASONS_LONG = 51                 # 1975-2025, for the frequency x severity table
EXPO_24 = {"bldg_value": "bldg_value_2024", "farm_timber_value": "farm_timber_value_2024", "population": "population_2024"}


def load():
    df = pd.read_csv(DATA / "model_data.csv", dtype={"fips": str})
    cty = pd.read_csv(DATA / "counties.csv", dtype={"fips": str}).set_index("fips")
    return df, cty


def fit_logistic(X1, y, pen, iters=50):
    b, P = np.zeros(X1.shape[1]), np.diag(pen)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(X1 @ b, -30, 30)))
        step = np.linalg.solve((X1 * (p * (1 - p))[:, None]).T @ X1 + P, X1.T @ (y - p) - P @ b)
        b += step
        if np.abs(step).max() < 1e-8:
            break
    return b


def fit_gamma(X1, y, w, pen, iters=200):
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


def two_part(df, fit, target, features, exposure="bldg_value", beta=1.0, size_only=None, rows=None, cap=1.0):
    """Share of `exposure` lost = P(any damage) (ridge logistic) x share lost if damaged (gamma GLM, log link).
    Damaged rows weighted exposure^beta / (sum over their storm of exposure^beta): every storm counts equally.
    size_only: features used in the share-lost step only. rows: model applies to these rows only (else 0)."""
    e = df[exposure].to_numpy(float)
    usable = e > 0 if rows is None else (e > 0) & rows
    ratio = np.where(usable, df[target].to_numpy(float) / np.where(e > 0, e, 1), 0.0)
    fit = fit & usable
    X = df[features].to_numpy(float)
    mean, sd = X[fit].mean(axis=0), X[fit].std(axis=0)
    X1 = np.column_stack([np.ones(len(X)), (X - mean) / np.where(sd > 0, sd, 1)])
    pen = np.r_[0.0, np.ones(len(features))]
    keep = np.ones(X1.shape[1], bool)
    for f_ in (size_only or []):
        keep[1 + list(features).index(f_)] = False
    b_chance = np.zeros(X1.shape[1])
    b_chance[keep] = fit_logistic(X1[fit][:, keep], (ratio[fit] > 0).astype(float), pen[keep])
    pos = fit & (ratio > 0)
    storm = df.storm_id.to_numpy()[pos]
    eb = e[pos] ** beta
    w = eb / pd.Series(eb).groupby(storm).transform("sum").to_numpy()
    b_size = fit_gamma(X1[pos], ratio[pos], w, pen)
    chance = 1 / (1 + np.exp(-np.clip(X1 @ b_chance, -30, 30)))
    return np.where(usable, np.minimum(chance * np.exp(np.clip(X1 @ b_size, -40, 10)), cap), 0.0)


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
    """One multiplier per storm category = (recorded / predicted)^(n / (n + KAPPA)), n = storms in the category."""
    f = np.ones(3)
    for t in range(3):
        m = tier == t; n = len(np.unique(sid[m]))
        if pred[m].sum() > 0 and n:
            f[t] = (rec[m].sum() / pred[m].sum()) ** (n / (n + KAPPA))
    return f


def fit_split(df, fn, expo, label, nested, train):
    """Fit on the training storms; category multipliers from inner storm folds inside the training storms."""
    e, rec, tier, sid = df[expo].to_numpy(float), df[label].to_numpy(float), df.tier.to_numpy(), df.storm_id.to_numpy()
    raw = fn(df, train) * e
    tf = np.ones(3)
    if nested:
        inner, ioof = inner_folds(df, train, seed=SEED), np.zeros(len(df))
        for j in range(5):
            ih, ifit = train & (inner == j), train & (inner != j)
            ioof[ih] = (fn(df, ifit) * e)[ih]
        tf = tier_factors(rec[train], ioof[train], tier[train], sid[train])
    return raw * tf[tier], tf


def predict_on(fn, df, fit, new):
    """Fit fn on df[fit] and predict share lost for the rows of `new` (appended, never fitted on)."""
    allr = pd.concat([df, new], ignore_index=True)
    return fn(allr, np.r_[fit, np.zeros(len(new), bool)])[len(df):]


def glm_eal(df, fn, expo, train, tf):
    """County EAL: fit on the training storms, apply to every 2000-2024 storm on 2024 values, x category factor, / 25."""
    new = df.copy()
    new[expo], new["population"] = df[EXPO_24[expo]], df.population_2024
    new["log_pop"] = np.log(np.maximum(new.population, 1))
    share = predict_on(fn, df, train, new)
    d = share * df[EXPO_24[expo]].to_numpy(float) * tf[df.tier.to_numpy()]
    return pd.Series(d).groupby(df.fips.to_numpy()).sum() / 25


def row_dev(y, mu, p=1.5):
    mu = np.maximum(mu, 1e-12)
    return 2 * (y ** (2 - p) / ((1 - p) * (2 - p)) - y * mu ** (1 - p) / (1 - p) + mu ** (2 - p) / (2 - p))


def gini(actual, pred):
    def raw(a, p):
        a = np.asarray(a, float)[np.lexsort((np.arange(len(p)), -np.asarray(p, float)))]
        return (a.cumsum().sum() / a.sum() - (len(a) + 1) / 2) / len(a)
    return raw(actual, pred) / raw(actual, actual)


def test_scores(df, pred, rec, expo, train, test):
    """Scores on the 2020-2024 storms. D2 null = the training period's national loss ratio."""
    e = df[expo].to_numpy(float)
    null = rec[train].sum() / e[train].sum() * e
    t = test
    o = {"D2 (pairs)": 1 - row_dev(rec[t] / 1e6, pred[t] / 1e6).sum() / row_dev(rec[t] / 1e6, null[t] / 1e6).sum(),
         "bias": pred[t].sum() / rec[t].sum()}
    for k, tn in enumerate(TIERS):
        m = t & (df.tier.to_numpy() == k)
        o[f"bias {tn}"] = pred[m].sum() / rec[m].sum() if rec[m].sum() > 0 else np.nan
    pop = df.population.to_numpy()
    for lab, lo, hi in zip(POP_LAB, POP_EDGES[:-1], POP_EDGES[1:]):
        m = t & (pop > lo) & (pop <= hi)
        o[f"bias {lab}"] = pred[m].sum() / rec[m].sum() if rec[m].sum() > 0 else np.nan
    c = df.fips[t].to_numpy()
    o["Gini (county totals)"] = gini(pd.Series(rec[t]).groupby(c).sum().to_numpy(), pd.Series(pred[t]).groupby(c).sum().to_numpy())
    return o


def groups(cty):
    region = cty.region.where(cty.state != "GA", "Georgia").replace({"Southeast Atlantic: GA-SC-NC": "Carolinas: SC-NC"})
    size = pd.cut(cty.population, POP_EDGES, labels=POP_LAB).astype(str)
    return {"all": pd.Series("all", index=cty.index), "region": region, "county size": size}


def compare(model, cat, eal, fema, fema_name, cty):
    rows = []
    for dim, g_ in groups(cty).items():
        for g, ix in pd.Series(cty.index, index=cty.index).groupby(g_.to_numpy()):
            i = ix.index; f = fema[i].sum()
            rows.append({"model": model, "category": cat, "FEMA compared": fema_name, "by": dim, "group": g,
                         "ours $M/yr": eal[i].sum() / 1e6, "FEMA $M/yr": f / 1e6, "ours / FEMA": eal[i].sum() / f if f else np.nan})
    return rows


def on_fema_value(eal, cty, cat):
    """Turn a county EAL on OUR value at risk into a loss rate and price it on FEMA's own value at risk."""
    ours = {"property": cty.bldg_value, "crop": cty.farm_timber_value, "people": cty.population}[cat]
    fema = {"property": cty.fema_exp_bldg, "crop": cty.fema_exp_ag, "people": cty.fema_exp_pop}[cat]
    return (eal.reindex(cty.index).fillna(0) / ours.replace(0, np.nan)).fillna(0) * fema


LABELS = {"1": "Naive baseline (2000-19 average, hurricane-filed records, vs FEMA Hurricane)",
          "2": "Hurricane GLM (hurricane-filed records, vs FEMA Hurricane)",
          "3": "Wind + surge GLM (wind + surge records + crop insurance, vs FEMA Hurricane + Coastal Flooding)"}


def relabel(d):
    """model = short name (Model 1/2/3, or FEMA for context rows); model_label = what it is."""
    d = d.copy()
    num = d.model.astype(str).str[0]
    lab = num.map(LABELS)
    d["model_label"] = lab.fillna(d.model)
    d["model"] = ("Model " + num).where(lab.notna(), "FEMA")
    return d[["model", "model_label"] + [c for c in d.columns if c not in ("model", "model_label")]]


def save(name, tests, fem, eal_cols):
    pd.DataFrame(tests).pipe(relabel).round(4).to_csv(OUT / f"{name}_test_2020_2024.csv", index=False)
    pd.DataFrame(fem).pipe(relabel).round(4).to_csv(OUT / f"{name}_vs_fema.csv", index=False)
    eal = pd.DataFrame(eal_cols).round(0)
    eal.insert(0, "model", MODEL)
    eal = relabel(eal)
    eal.index.name = "fips"
    eal.reset_index()[["fips", "model", "model_label"] + list(eal_cols)].to_csv(OUT / f"{name}_eal_by_county.csv", index=False)
    pd.set_option("display.width", 220)
    print(pd.DataFrame(tests).round(3).to_string(index=False))
    f = pd.DataFrame(fem)
    print(f[f.by == "all"][["category", "FEMA compared", "ours $M/yr", "FEMA $M/yr", "ours / FEMA"]].round(2).to_string(index=False))
    print(f"wrote outputs/{name}_test_2020_2024.csv, {name}_vs_fema.csv, {name}_eal_by_county.csv")


# ---------------------------------------------------------------- data prep: KNN fill of suspicious $0 records
# Same rule for every label (property, crop, people) in models 2 and 3 (round-7 design, sandbox/knn_impute.py):
#   a row is a suspicious zero if: $0 recorded, county wind >= 25 m/s, and at least half of its 10 most similar
#   counties hit by the SAME storm recorded damage (similar = wind, distance, coastal, density, value per person).
#   Filled amount (cautious): neighbours' share with damage x their median share lost x the row's value at risk.
# Neighbours come from the same storm only, so a test storm never informs a training row. Models train on the filled
# labels (incl. the storm-category multipliers); every test score is against the RECORDED labels.
# Run with --no-knn to train on recorded labels only.
KNN_K, KNN_MIN_WIND, KNN_MIN_SHARE = 10, 25.0, 0.5
KNN_FEATS = ["wind_ms", "log_dist_km", "coastal", "log_density", "log_value_pc"]
KNN = "--no-knn" not in sys.argv


def knn_fill(df, label, expo):
    """Return (filled label, amount added, flag) for one label."""
    import warnings
    X = df.assign(log_value_pc=np.log(np.maximum(df.bldg_value, 1) / np.maximum(df.population, 1)))[KNN_FEATS].to_numpy(float)
    X = (X - X.mean(0)) / X.std(0)
    y, e = df[label].to_numpy(float), df[expo].to_numpy(float)
    ratio = np.where(e > 0, y / np.where(e > 0, e, 1), 0.0)
    share, med = np.full(len(df), np.nan), np.full(len(df), np.nan)
    for idx in df.groupby("storm_id").indices.values():
        if len(idx) < 3:
            continue
        D = ((X[idx][:, None, :] - X[idx][None]) ** 2).sum(-1)
        np.fill_diagonal(D, np.inf)
        r = ratio[idx][np.argsort(D, axis=1)[:, :min(KNN_K, len(idx) - 1)]]
        share[idx] = (r > 0).mean(1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            med[idx] = np.nanmedian(np.where(r > 0, r, np.nan), axis=1)
    flag = (y == 0) & (df.wind_ms.to_numpy() >= KNN_MIN_WIND) & (share >= KNN_MIN_SHARE) & np.isfinite(med) & (e > 0)
    add = np.where(flag, share * med * e, 0.0)
    return y + add, add, flag


def add_knn(df, specs, name):
    """specs: {new column: (recorded label, value at risk)}. Writes outputs/{name}_knn_filled.csv (every filled row)."""
    df, log = df.copy(), []
    for new, (label, expo) in specs.items():
        if KNN:
            df[new], add, flag = knn_fill(df, label, expo)
            log.append(pd.DataFrame({"storm_id": df.storm_id[flag], "fips": df.fips[flag], "year": df.year[flag], "label": label,
                                     "recorded": 0.0, "filled": add[flag]}))
            unit, k = ("people-equivalents", 1) if expo == "population" else ("$M", 1e6)
            print(f"KNN {label}: {flag.sum()} rows filled, +{add.sum() / k:,.1f} on {df[label].sum() / k:,.1f} recorded ({unit})", flush=True)
        else:
            df[new] = df[label]
    if log:
        pd.concat(log).round(2).to_csv(OUT / f"{name}_knn_filled.csv", index=False)
    return df
# ============================================================================ end of shared helpers


# ============================================================================ model 1
MODEL = "1. Naive baseline (average 2000-19)"
LABEL = {"property": "prop_hur", "crop": "crop_hur", "people": "people_hur"}
EXPO = {"property": "bldg_value", "crop": "farm_timber_value", "people": "population"}


def main():
    df, cty = load()
    cy = pd.read_csv(DATA / "county_year_2020_2024.csv", dtype={"fips": str})
    train, test = (df.year <= 2019).to_numpy(), (df.year >= 2020).to_numpy()
    fema = {"property": cty.fema_hrcn_bldg, "crop": cty.fema_hrcn_ag, "people": cty.fema_hrcn_people}
    fexp = {"property": cty.fema_exp_bldg, "crop": cty.fema_exp_ag, "people": cty.fema_exp_pop}
    size = groups(cty)["county size"]
    tests, fem, eal_cols = [], [], {}
    for cat in ("property", "crop", "people"):
        mult = VSL_2023 if cat == "people" else 1.0
        lab, expo = LABEL[cat], EXPO[cat]
        tr = df[train]
        rate = (tr.assign(r=tr[lab] / tr[expo].replace(0, np.nan)).groupby("fips").r.sum() / 20).reindex(cty.index).fillna(0)
        eal = rate * fexp[cat] * mult                                   # EAL on FEMA's value at risk
        eal_cols[f"{cat}_eal_usd"] = eal
        fem += compare(MODEL, cat, eal, fema[cat], "hurricane", cty)
        # test on 2020-2024: rate x value at risk in each test year vs recorded
        yrs = cy.groupby("fips")[expo].sum()
        pred_c = (rate * yrs.reindex(cty.index).fillna(0)) * mult
        rec_c = (df[test].groupby("fips")[lab].sum() * mult).reindex(cty.index).fillna(0)
        for name, p in ((MODEL, pred_c), ("FEMA hurricane EAL x 5 (context)", fema[cat] * 5)):
            o = {"model": name, "category": cat, "bias": p.sum() / rec_c.sum(), "Gini (county totals)": gini(rec_c.to_numpy(), p.to_numpy())}
            for l in POP_LAB:
                m = size == l
                o[f"bias {l}"] = p[m].sum() / rec_c[m].sum() if rec_c[m].sum() > 0 else np.nan
            tests.append(o)
    save("model1", tests, fem, eal_cols)


if __name__ == "__main__":
    main()
