"""Round 12: simple, explainable "frequency x severity" EAL for property, crop and people (2026-11-29).

    python3 sandbox/round12.py heldout   # test on held-out storms -> results/round12_heldout.csv
    python3 sandbox/round12.py eal       # county EAL 1975-2025 + bootstrap + extremes -> results/round12_eal_by_county.csv
    python3 sandbox/round12.py compare   # vs FEMA and the round-11 models, ensemble -> results/round12_vs_fema*.csv

Idea: spread extreme storms over every county with the same odds of such a storm, instead of pinning them to the
counties they happened to hit in 25 years.
  1. Severity table: share of value lost per storm x county, pooled over all 2000-2024 storms (sum of losses / sum
     of value) in cells of county wind band x storm category x coastal x county size. Storm category = the storm's
     strongest county wind (<33 TD/TS, 33-50 Cat 1-2, 50+ Cat 3+): at the same county wind, a bigger storm lasts
     longer and pushes more surge. A cell needs >= MIN_STORMS damaging storms and >= MIN_PAIRS pairs, else it falls
     back to band x category x coastal, band x coastal, band. People: no county-size split.
  2. Frequency: how many storms put each county in each wind band, over 51 seasons 1975-2025 (HURDAT2 tracks; damage
     labels exist only for 2000-2024, the table carries them to the longer record).
  3. Credibility: county factor f = Z x (recorded / table-expected loss in 2000-2024) + (1 - Z), Z = n / (n + k),
     rescaled so the factors leave the table's total unchanged (actuarial off-balance correction), with each
     storm's loss in a county capped at CAP_AE x the table's expectation (large-loss capping: one Harvey-type
     rain event can't set a county's factor for every future storm),
     n = the county's hits (>= 17.5 m/s). k from Buhlmann-Straub on per-hit actual / expected (fixed K_DEFAULT if
     the data give no finite k). Property and crop only.
  4. Spatial smoothing (variant): log f averaged with neighbours (Gaussian, 50 km, within 150 km), weighted by hits.
  EAL = sum over bands of (storms per year in band) x (share lost in cell) x 2024 value x f.
Labels: property = KNN-filled NOAA property (prop_usd_imp); crop = max(NOAA crop, crop-insurance indemnity)
(round 11); people = deaths + injuries / 10 (people_equiv), priced at FEMA's VSL. Dollars 2023.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RES, OUT = HERE / "results", HERE / "data" / "round12"
OUT.mkdir(parents=True, exist_ok=True)
SEED, N_BOOT, SEASONS_LONG, SEASONS_LAB = 42, 200, 51, 25
BANDS, BAND_LAB = [0, 17.5, 25, 33, 43, 50, 999], ["<17.5", "17.5-25", "25-33", "33-43", "43-50", "50+"]
MIN_STORMS, MIN_PAIRS, K_DEFAULT, SMOOTH_KM = 5, 20, 20.0, 50.0
CAP_AE = 5.0            # large-loss cap: one storm counts at most 5x the table's expectation in a county's factor
VSL_2023 = 13.7e6 * 0.971325408872329
TIERS = ["TD / TS", "Cat 1-2", "Cat 3+"]
POP_EDGES, POP_LAB = [-1, 1e4, 5e4, 2.5e5, 1e9], ["<10k", "10-50k", "50-250k", "250k+"]
CATS = {"property": ("prop_usd_imp", "prop_usd", "bldg_value", True),      # train label, score label, exposure, size split
        "crop": ("best_usd", "best_usd", "farm_timber_value", True),
        "people": ("people_equiv", "people_equiv", "population", False)}


def band_of(w):
    return np.clip(np.searchsorted(BANDS, w, side="right") - 1, 0, len(BAND_LAB) - 1)


def load():
    df = pd.read_csv(HERE / "data" / "hurricane_model_dataset.csv", dtype={"fips": str})
    lab = pd.read_csv(HERE / "data" / "round11" / "crop_labels.csv", dtype={"fips": str})
    df = df.merge(lab[["storm_id", "fips", "best_usd", "noaa_usd", "rma_usd"]], on=["storm_id", "fips"], how="left")
    df["best_usd"] = df.best_usd.clip(lower=0)
    df["band"] = band_of(df.wind_ms.to_numpy())
    df["small"] = (df.population < 5e4).astype(int)
    df["coastal"] = df.coastal.astype(int)
    df["hit"] = (df.wind_ms >= 17.5).astype(int)
    df["tier"] = df.storm_strength.map({t: i for i, t in enumerate(TIERS)}).astype(int)
    return df


def counties():
    c = pd.read_csv(ROOT / "final" / "counties.csv", dtype={"fips": str})
    cy = pd.read_csv(ROOT / "final" / "county_year.csv", dtype={"fips": str})
    cy = cy[cy.year == 2024].set_index("fips")
    c = c.set_index("fips")
    reg = pd.read_csv(RES / "best_vs_fema_counties.csv", dtype={"fips": str}).set_index("fips").region
    out = pd.DataFrame({"county": c.county_name, "state": c.state, "region": reg.reindex(c.index).fillna("Inland / other"),
                        "lat": c.pop_lat, "lon": c.pop_lon,
                        "coastal": c.coastal.astype(str).str.lower().isin(["true", "1", "1.0"]).astype(int),
                        "population": cy.population.reindex(c.index), "bldg_value": cy.bldg_value_usd2023.reindex(c.index),
                        "farm_timber_value": (cy.farm_value_usd2023.fillna(0) + cy.forest_value_usd2023.fillna(0)).reindex(c.index),
                        "fema_bldg": c.nri_hrcn_eal_bldg_usd2023.fillna(0), "fema_ag": c.nri_hrcn_eal_ag_usd2023.fillna(0),
                        "fema_people_usd": c.nri_hrcn_eal_pope_usd2023.fillna(0)})
    out["small"] = (out.population < 5e4).astype(int)
    return out


# ------------------------------------------------------------------ severity table
def cell_keys(band, tier, coastal, small, size_split):
    base = band * 1000 + tier * 100 + coastal * 10
    keys = [base + small, base] if size_split else [base]
    return keys + [band * 1000 + 900 + coastal * 10, band * 1000 + 990]


def severity(df, fit, train_col, expo, size_split, w_storm=None):
    """Share lost per cell (pooled), with fallback full -> band x coastal -> band. w_storm: bootstrap weight per row."""
    d = df[fit]
    w = np.ones(len(d)) if w_storm is None else w_storm[fit]
    loss, e = d[train_col].to_numpy(float) * w, d[expo].to_numpy(float) * w
    keys = cell_keys(d.band.to_numpy(), d.tier.to_numpy(), d.coastal.to_numpy(), d.small.to_numpy(), size_split)
    tables = []
    for k in keys:
        g = pd.DataFrame({"k": k, "L": loss, "E": e, "s": d.storm_id.to_numpy(), "pos": (d[train_col].to_numpy() > 0) & (w > 0)})
        t = g.groupby("k").agg(L=("L", "sum"), E=("E", "sum"), n=("L", "size"),
                               storms=("s", lambda s: s[g.loc[s.index, "pos"]].nunique()))
        t["share"] = t.L / t.E.replace(0, np.nan)
        tables.append(t)
    return tables


def lookup(tables, band, tier, coastal, small, size_split):
    keys = cell_keys(band, tier, coastal, small, size_split)
    out = np.full(len(band), np.nan)
    for i, (t, k) in enumerate(zip(tables, keys)):
        ok = t[(t.storms >= MIN_STORMS) & (t.n >= MIN_PAIRS)].share if i < len(tables) - 1 else t.share
        v = pd.Series(k).map(ok).to_numpy(float)
        out = np.where(np.isnan(out), v, out)
    return np.nan_to_num(out)


# ------------------------------------------------------------------ credibility
def buhlmann_k(A, E, codes):
    """k for per-hit actual/expected ratios x = A/E with weights E, grouped by county (Buhlmann-Straub)."""
    ok = E > 0
    x, w, g = A[ok] / E[ok], E[ok] / E[ok].mean(), codes[ok]
    W = np.bincount(g, weights=w); S = np.bincount(g, weights=w * x); n = np.bincount(g)
    m = np.divide(S, W, out=np.zeros_like(S), where=W > 0)
    keep = n >= 2
    epv = np.sum((w * (x - m[g]) ** 2)[keep[g]]) / max(np.sum(n[keep] - 1), 1)
    xbar = S.sum() / W.sum()
    vhm = (np.sum(W * (m - xbar) ** 2) - (np.sum(W > 0) - 1) * epv) / (W.sum() - np.sum(W ** 2) / W.sum())
    return epv / vhm * W.sum() / ok.sum() if vhm > 0 else np.inf      # k in units of hits


def cred_factor(df, fit, pred_share, train_col, expo, nc, codes, k=None):
    """County factor f = Z * A/E + (1 - Z), from the fit rows. Returns f per county, Z, k."""
    E = np.where(fit, pred_share * df[expo].to_numpy(float), 0)
    A = np.where(fit, np.minimum(df[train_col].to_numpy(float), CAP_AE * E) if CAP_AE else df[train_col].to_numpy(float), 0)
    if k is None:
        hits = fit & (df.hit.to_numpy() == 1)
        k = buhlmann_k(A[hits], E[hits], codes[hits])
        if not np.isfinite(k):
            k = K_DEFAULT
    Ac, Ec = np.bincount(codes, weights=A, minlength=nc), np.bincount(codes, weights=E, minlength=nc)
    n = np.bincount(codes, weights=(fit & (df.hit.to_numpy() == 1)).astype(float), minlength=nc)
    Z = n / (n + k)
    f = np.where(Ec > 0, Z * Ac / np.where(Ec > 0, Ec, 1) + (1 - Z), 1.0)
    f = f * Ec.sum() / (f * Ec).sum()          # off-balance: factors keep the table's training total unchanged
    return f, Z, k, n


def smooth(f, n, lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    d = 6371 * 2 * np.arcsin(np.sqrt(np.sin((la[:, None] - la) / 2) ** 2 + np.cos(la[:, None]) * np.cos(la) * np.sin((lo[:, None] - lo) / 2) ** 2))
    W = np.exp(-(d / SMOOTH_KM) ** 2) * (d <= 3 * SMOOTH_KM) * np.maximum(n, 0.5)[None, :]
    return np.exp(W @ np.log(np.maximum(f, 1e-3)) / W.sum(1))


# ------------------------------------------------------------------ scoring (same definitions as the shared notebooks)
def row_dev(y, mu, p=1.5):
    mu = np.maximum(mu, 1e-12)
    return 2 * (y ** (2 - p) / ((1 - p) * (2 - p)) - y * mu ** (1 - p) / (1 - p) + mu ** (2 - p) / (2 - p))


def gini(actual, pred):
    def raw(a, p):
        a = np.asarray(a, float)[np.lexsort((np.arange(len(p)), -np.asarray(p, float)))]
        return (a.cumsum().sum() / a.sum() - (len(a) + 1) / 2) / len(a)
    return raw(actual, pred) / raw(actual, actual)


def score(df, pred, rec, expo):
    e = df[expo].to_numpy(float)
    null = np.zeros(len(df))
    for r in range(3):
        fold = df[f"fold_all_r{r}"].to_numpy()
        for k in range(5):
            h, fit = fold == k, fold != k
            null[h] += rec[fit].sum() / e[fit].sum() * e[h] / 3
    o = {"D2": 1 - row_dev(rec / 1e6, pred / 1e6).sum() / row_dev(rec / 1e6, null / 1e6).sum(), "bias": pred.sum() / rec.sum()}
    for t in TIERS:
        m = (df.storm_strength == t).to_numpy(); o[f"bias {t}"] = pred[m].sum() / rec[m].sum()
    s, ns = pd.factorize(df.storm_id)[0], df.storm_id.nunique()
    W = np.random.default_rng(SEED).multinomial(ns, np.ones(ns) / ns, size=1000)
    pop = df.population.to_numpy()
    for lab, lo, hi in zip(POP_LAB, POP_EDGES[:-1], POP_EDGES[1:]):
        m = (pop > lo) & (pop <= hi)
        P = np.bincount(s[m], weights=pred[m], minlength=ns); R = np.bincount(s[m], weights=rec[m], minlength=ns)
        b = (W @ P) / np.maximum(W @ R, 1)
        o[f"bias {lab}"], o[f"bias {lab} lo"], o[f"bias {lab} hi"] = P.sum() / R.sum(), *np.percentile(b, [2.5, 97.5])
    c = pd.factorize(df.fips)[0]
    o["gini county"] = gini(np.bincount(c, weights=rec), np.bincount(c, weights=pred))
    st = pd.DataFrame({"s": df.storm_id, "p": pred, "r": rec}).groupby("s").sum(); st = st[st.r > st.r.sum() * 1e-4]
    lr = np.log(np.maximum(st.p, 1) / st.r)
    o["storm sd log ratio"] = lr.std()
    return o


# ------------------------------------------------------------------ 1. held-out test
def heldout(argv):
    global CAP_AE
    if argv and argv[0].startswith("--cap"):
        CAP_AE = float(argv[1]); print("CAP_AE =", CAP_AE)
    df = load()
    codes, cnames = pd.factorize(df.fips)
    cty = counties().reindex(cnames)
    lat, lon = cty.lat.to_numpy(), cty.lon.to_numpy()
    rows, keep = [], {}
    for cat, (train_col, rec_col, expo, split) in CATS.items():
        e = df[expo].to_numpy(float)
        preds = {v: np.zeros(len(df)) for v in ("table only", "table x credibility", "table x credibility, smoothed")}
        ks = []
        for r in range(3):
            fold = df[f"fold_all_r{r}"].to_numpy()
            for k in range(5):
                h, fit = fold == k, fold != k
                t = severity(df, fit, train_col, expo, split)
                sh = lookup(t, df.band.to_numpy(), df.tier.to_numpy(), df.coastal.to_numpy(), df.small.to_numpy(), split)
                preds["table only"][h] += (sh * e)[h] / 3
                if cat == "people":
                    continue
                f, Z, kk, n = cred_factor(df, fit, sh, train_col, expo, len(cnames), codes)
                ks.append(kk)
                preds["table x credibility"][h] += (sh * e * f[codes])[h] / 3
                fs = smooth(f, n, lat, lon)
                preds["table x credibility, smoothed"][h] += (sh * e * fs[codes])[h] / 3
        mult = VSL_2023 if cat == "people" else 1.0
        rec = df[rec_col].to_numpy(float) * mult
        for v, p in preds.items():
            if cat == "people" and v != "table only":
                continue
            rows.append({"category": cat, "model": f"Round 12 {v}", "k (median)": np.median(ks) if ks and v != "table only" else np.nan,
                         **score(df, p * mult, rec, expo)})
            keep[(cat, v)] = p * mult
    # context: round-11 models and the FEMA-style replica on the same storms
    import round11_explain as X, round11 as R
    v = list(X.VARIANTS).index(X.FINAL)
    ctx = {("property", "Round 11 explainable model (V12 x tier)"): np.mean([np.load(HERE / "data" / "round11" / f"explain3_r{r}.npz")["cal"][v] for r in range(3)], 0),
           ("property", "FEMA-style replica (blended loss per hit)"): R.fema_heldout(R.fema_prep(), dict(R.FEMA_DEFAULT))}
    import round11_crop as C
    vc = list(C.CVARIANTS).index(C.CFINAL)
    ctx[("crop", "Round 11 crop model (C3 x tier)")] = np.mean([np.load(HERE / "data" / "round11" / f"crop2_r{r}.npz")["cal"][vc] for r in range(3)], 0)
    for (cat, name), p in ctx.items():
        train_col, rec_col, expo, _ = CATS[cat]
        rows.append({"category": cat, "model": name, **score(df, p, df[rec_col].to_numpy(float), expo)})
    out = pd.DataFrame(rows)
    out.round(4).to_csv(RES / "round12_heldout.csv", index=False)
    np.savez_compressed(OUT / "heldout.npz", **{f"{c}|{v}": p for (c, v), p in keep.items()})
    pd.set_option("display.width", 260); pd.set_option("display.max_colwidth", 44)
    print(out[["category", "model", "k (median)", "D2", "gini county", "storm sd log ratio", "bias", "bias TD / TS", "bias Cat 1-2",
               "bias Cat 3+"]].round(3).to_string(index=False))
    print(out[["category", "model"] + [f"bias {l}" for l in POP_LAB] + ["bias <10k lo", "bias <10k hi"]].round(2).to_string(index=False))


# ------------------------------------------------------------------ 2. county EAL from the long track record
def history(cty):
    """All storm x county passages 1975-2025 (within 500 km), with band, storm category, coastal and size (2024)."""
    sc = pd.read_csv(ROOT / "final" / "storm_county.csv", dtype={"fips": str}, usecols=["storm_id", "fips", "year", "wind_est_ms"])
    sc = sc[sc.fips.isin(cty.index)].copy()
    peak = sc.groupby("storm_id").wind_est_ms.transform("max")
    sc["tier"] = np.select([peak < 33, peak < 50], [0, 1], 2)
    sc["band"] = band_of(sc.wind_est_ms.to_numpy())
    sc["coastal"] = sc.fips.map(cty.coastal).to_numpy()
    sc["small"] = sc.fips.map(cty.small).to_numpy()
    return sc


def cell_index(keys_train, keys_hist):
    """Integer cell ids per level for training rows and history rows."""
    out = []
    for kt, kh in zip(keys_train, keys_hist):
        u = np.unique(np.r_[kt, kh])
        out.append((np.searchsorted(u, kt), np.searchsorted(u, kh), len(u)))
    return out


def eal(argv):
    df = load()
    cty = counties()
    sc = history(cty)
    s_codes, storms = pd.factorize(df.storm_id)
    years = np.arange(1975, 2026)
    yi = sc.year.to_numpy() - 1975
    hc = pd.Index(cty.index).get_indexer(sc.fips)
    nc = len(cty)
    rng = np.random.default_rng(SEED)
    Wst = rng.multinomial(len(storms), np.ones(len(storms)) / len(storms), size=N_BOOT)       # storm resamples
    Wyr = rng.multinomial(len(years), np.ones(len(years)) / len(years), size=N_BOOT)          # season resamples
    recent = (sc.year >= 2000) & (sc.year <= 2024)
    out = pd.DataFrame(index=cty.index)
    summary = []
    dcodes = pd.Index(cty.index).get_indexer(df.fips)
    for cat, (train_col, rec_col, expo, split) in CATS.items():
        mult = VSL_2023 if cat == "people" else 1.0
        e_c = cty[expo].to_numpy(float)
        kt = cell_keys(df.band.to_numpy(), df.tier.to_numpy(), df.coastal.to_numpy(), df.small.to_numpy(), split)
        kh = cell_keys(sc.band.to_numpy(), sc.tier.to_numpy(), sc.coastal.to_numpy(), sc.small.to_numpy(), split)
        levels = cell_index(kt, kh)
        L, E = df[train_col].to_numpy(float), df[expo].to_numpy(float)
        pos = (L > 0).astype(float)
        # per level: storm x cell sums of loss, exposure, rows, damaging rows
        mats = []
        for ti, hi_, nl in levels:
            idx = s_codes * nl + ti
            M = [np.bincount(idx, weights=x, minlength=len(storms) * nl).reshape(len(storms), nl) for x in (L, E, np.ones(len(df)), pos)]
            mats.append((M, hi_, nl))

        def shares(ws):
            share = np.full(len(sc), np.nan)
            for i, (M, hi_, nl) in enumerate(mats):
                Ls, Es, Ns = ws @ M[0], ws @ M[1], ws @ M[2]
                St = (ws[:, None] > 0).astype(float).T @ (M[3] > 0).astype(float) if ws.ndim == 1 else None
                St = ((ws > 0).astype(float) @ (M[3] > 0).astype(float))
                sh = np.divide(Ls, Es, out=np.full(nl, np.nan), where=Es > 0)
                ok = (St >= MIN_STORMS) & (Ns >= MIN_PAIRS) if i < len(mats) - 1 else np.isfinite(sh)
                v = np.where(ok, sh, np.nan)[hi_]
                share = np.where(np.isnan(share), v, share)
            return np.nan_to_num(share)

        sh = shares(np.ones(len(storms)))
        eal_long = np.bincount(hc, weights=sh * e_c[hc], minlength=nc) / SEASONS_LONG * mult
        eal_25 = np.bincount(hc[recent], weights=(sh * e_c[hc])[recent], minlength=nc) / SEASONS_LAB * mult
        boots = np.empty((N_BOOT, nc))
        for b in range(N_BOOT):
            shb = shares(Wst[b].astype(float))
            boots[b] = np.bincount(hc, weights=shb * e_c[hc] * Wyr[b][yi], minlength=nc) / SEASONS_LONG * mult
        lo, hi = np.percentile(boots, [5, 95], axis=0)
        tot_b = boots.sum(1)
        rec_c = np.bincount(dcodes, weights=df[rec_col].to_numpy(float), minlength=nc) / SEASONS_LAB * mult
        # top storm's share of each county's recorded loss (how much one event drives the record)
        g = pd.DataFrame({"c": dcodes, "s": df.storm_id, "x": df[rec_col].to_numpy(float)}).groupby(["c", "s"]).x.sum()
        top = g.groupby(level=0).max() / g.groupby(level=0).sum()
        out[f"{cat}_eal_usd"] = eal_long
        out[f"{cat}_eal_lo90_usd"], out[f"{cat}_eal_hi90_usd"] = lo, hi
        out[f"{cat}_eal_2000_2024_tracks_usd"] = eal_25
        out[f"{cat}_recorded_eal_usd"] = rec_c
        out[f"{cat}_top_storm_share_of_record"] = pd.Series(top.to_numpy(), index=cty.index[top.index]).reindex(cty.index)
        if cat != "people":
            dsh = lookup(severity(df, np.ones(len(df), bool), train_col, expo, split), df.band.to_numpy(), df.tier.to_numpy(),
                         df.coastal.to_numpy(), df.small.to_numpy(), split)
            codes_d, cn = pd.factorize(df.fips)
            f, Z, k, n = cred_factor(df, np.ones(len(df), bool), dsh, train_col, expo, len(cn), codes_d)
            fc = pd.Series(f, index=cn).reindex(cty.index).fillna(1.0).to_numpy()
            out[f"{cat}_credibility_factor"] = fc
            out[f"{cat}_eal_with_credibility_usd"] = eal_long * fc
        # leave out the 3 biggest storms (by recorded loss) from the severity table: national EAL change
        big = df.groupby("storm_id")[rec_col].sum().sort_values(ascending=False).index[:3]
        loo = {}
        for sid in big:
            w = np.ones(len(storms)); w[list(storms).index(sid)] = 0
            loo[df.loc[df.storm_id == sid, "name"].iloc[0]] = (np.bincount(hc, weights=shares(w) * e_c[hc], minlength=nc) / SEASONS_LONG * mult).sum() / eal_long.sum()
        summary.append({"category": cat, "EAL $B/yr (1975-2025 tracks)": eal_long.sum() / 1e9,
                        "90% interval": f"{np.percentile(tot_b, 5) / 1e9:.2f}-{np.percentile(tot_b, 95) / 1e9:.2f}",
                        "EAL $B/yr (2000-2024 tracks only)": eal_25.sum() / 1e9,
                        "recorded avg $B/yr (that year's values)": rec_c.sum() / 1e9,
                        **{f"without {k_} in table": v for k_, v in loo.items()}})
        print(f"{cat}: done", flush=True)
    out["total_eal_usd"] = out.property_eal_usd + out.crop_eal_usd + out.people_eal_usd
    out = cty[["county", "state", "region", "population", "coastal"]].join(out)
    out.round(4).to_csv(RES / "round12_eal_by_county.csv")
    sm = pd.DataFrame(summary)
    sm.round(3).to_csv(RES / "round12_eal_summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(sm.round(3).to_string(index=False))
    for cat in CATS:
        x = out[out[f"{cat}_recorded_eal_usd"] > 0]
        print(f"{cat}: counties with recorded loss {len(x)}; median share of the record from one storm "
              f"{x[f'{cat}_top_storm_share_of_record'].median():.0%}; 90%-interval width / EAL (median) "
              f"{((x[f'{cat}_eal_hi90_usd'] - x[f'{cat}_eal_lo90_usd']) / x[f'{cat}_eal_usd'].replace(0, np.nan)).median():.2f}")


# ------------------------------------------------------------------ 3. compare with FEMA, simple ensemble
def compare(argv):
    """Round-12 table EAL vs FEMA by county size and region; ensemble = plain average of the simple estimates we have
    for each category, and how many of them exceed FEMA."""
    t = pd.read_csv(RES / "round12_eal_by_county.csv", dtype={"fips": str}).set_index("fips")
    cty = counties()
    v12 = pd.read_csv(RES / "round11_explain_eal_by_county.csv", dtype={"fips": str}).set_index("fips").property_eal_usd
    c3 = pd.read_csv(RES / "round11_crop_eal_by_county.csv", dtype={"fips": str}).set_index("fips").crop_eal_usd
    pa = pd.read_csv(ROOT / "shared_models" / "proxy_estimates_by_county.csv", dtype={"fips": str}).set_index("fips").proxyAstar_crop
    k12 = pd.read_csv(RES / "hurricane_eal_by_county.csv", dtype={"fips": str}).set_index("fips").people_eal_usd
    members = {"property": {"frequency x severity table": t.property_eal_usd, "round-11 GLM (V12)": v12},
               "crop": {"frequency x severity table": t.crop_eal_usd, "round-11 crop GLM (C3)": c3, "proxy A*": pa},
               "people": {"frequency x severity table": t.people_eal_usd, "group-file GLM (K12)": k12}}
    fema = {"property": cty.fema_bldg, "crop": cty.fema_ag, "people": cty.fema_people_usd}
    rows, county_out = [], pd.DataFrame(index=cty.index)
    grp = pd.cut(cty.population, POP_EDGES, labels=POP_LAB).astype(str)
    for cat, mem in members.items():
        M = pd.DataFrame({k: v.reindex(cty.index).fillna(0) for k, v in mem.items()})
        ens = M.mean(axis=1)
        above = (M.gt(fema[cat], axis=0)).sum(axis=1)
        county_out[f"{cat}_ensemble_usd"], county_out[f"{cat}_members_above_fema"] = ens, above
        county_out[f"{cat}_fema_usd"] = fema[cat]
        for dim, labels in (("county size", grp), ("region", cty.region)):
            for lab, idx in pd.Series(cty.index, index=cty.index).groupby(labels.to_numpy()):
                ix = idx.index
                f = fema[cat][ix].sum()
                rows.append({"category": cat, "by": dim, "group": lab, "counties": len(ix), "FEMA $M/yr": f / 1e6,
                             **{f"{k} $M/yr": M.loc[ix, k].sum() / 1e6 for k in M},
                             "ensemble $M/yr": ens[ix].sum() / 1e6, "ensemble / FEMA": ens[ix].sum() / f if f else np.nan,
                             "table / FEMA": M.loc[ix, "frequency x severity table"].sum() / f if f else np.nan,
                             "recorded $M/yr": t.loc[ix, f"{cat}_recorded_eal_usd"].sum() / 1e6,
                             "share of counties: all members above FEMA": ((above[ix] == M.shape[1]) & (ens[ix] > 1e4)).mean()})
        rows.append({"category": cat, "by": "all", "group": "all", "counties": len(cty), "FEMA $M/yr": fema[cat].sum() / 1e6,
                     **{f"{k} $M/yr": M[k].sum() / 1e6 for k in M}, "ensemble $M/yr": ens.sum() / 1e6,
                     "ensemble / FEMA": ens.sum() / fema[cat].sum(), "table / FEMA": M["frequency x severity table"].sum() / fema[cat].sum(),
                     "recorded $M/yr": t[f"{cat}_recorded_eal_usd"].sum() / 1e6})
    out = pd.DataFrame(rows)
    out.round(3).to_csv(RES / "round12_vs_fema.csv", index=False)
    county_out.round(0).to_csv(RES / "round12_ensemble_by_county.csv")
    pd.set_option("display.width", 260); pd.set_option("display.max_colwidth", 30)
    for cat in members:
        g = out[out.category == cat]
        print(f"\n== {cat} ==")
        print(g[["by", "group", "counties", "FEMA $M/yr", "recorded $M/yr", "ensemble $M/yr", "table / FEMA", "ensemble / FEMA",
                 "share of counties: all members above FEMA"]].round(2).to_string(index=False))


def chart(argv):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    v = pd.read_csv(RES / "round12_vs_fema.csv")
    BLUE, ORANGE, GRAY, INK, INK2, GRID = "#257de0", "#f47230", "#9c9c9c", "#191919", "#666666", "#e6e6e6"
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))
    for ax, cat in zip(axes, ["property", "crop", "people"]):
        g = v[(v.category == cat) & (v.by == "county size")].set_index("group").reindex(POP_LAB)
        x = np.arange(len(POP_LAB))
        series = [("recorded 2000-2024 / FEMA", g["recorded $M/yr"] / g["FEMA $M/yr"], GRAY, "s", -0.18),
                  ("table (1975-2025) / FEMA", g["table / FEMA"], BLUE, "o", 0.0),
                  ("ensemble / FEMA", g["ensemble / FEMA"], ORANGE, "D", 0.18)]
        ax.axhline(1, color=INK2, lw=1, ls="--", zorder=1)
        for lab, y, col, mk, dx in series:
            ax.scatter(x + dx, y, s=60, color=col, marker=mk, label=lab, zorder=3, edgecolor="white", linewidth=1.5)
            for xi, yi in zip(x + dx, y):
                ax.annotate(f"{yi:.2g}", (xi, yi), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=7.5, color=INK2)
        ax.set_yscale("log"); ax.set_ylim(0.3, 12)
        ax.set_yticks([0.3, 0.5, 1, 2, 4, 8]); ax.set_yticklabels(["0.3x", "0.5x", "1x", "2x", "4x", "8x"])
        ax.set_xticks(x); ax.set_xticklabels(POP_LAB); ax.set_xlabel("county population", color=INK2, fontsize=9)
        ax.set_title(cat.capitalize(), loc="left", fontsize=11, color=INK)
        ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"): ax.spines[sp].set_color(GRID)
        ax.tick_params(colors=INK2, labelsize=9)
    axes[0].set_ylabel("ratio to FEMA's hurricane EAL", color=INK2, fontsize=9)
    axes[0].legend(frameon=False, fontsize=8, loc="upper right")
    fig.suptitle("Round 12: smoothed EAL vs FEMA by county size (records are dominated by single storms)", fontsize=12, color=INK, x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(RES / "round12_summary.png", dpi=150); print("saved results/round12_summary.png")


if __name__ == "__main__":
    {"heldout": heldout, "eal": eal, "compare": compare, "chart": chart}[sys.argv[1]](sys.argv[2:])
