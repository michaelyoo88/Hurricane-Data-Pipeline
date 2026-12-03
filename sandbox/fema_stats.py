"""Statistical comparison of our county hurricane EAL with FEMA NRI, by category (property, crop, people).

Ours = results/hurricane_eal_by_county.csv (group deliverable, current model). FEMA = NRI v1.20 hurricane EAL in 2023 $.
Per category: totals and shares; agreement in ranking (Spearman, Kendall) and in level (Pearson on log10, Lin's
concordance on log10); paired difference tests on counties with both > 0 (Wilcoxon signed-rank on log10 ratio,
median ratio with 2,000-draw bootstrap 95% CI, Bland-Altman limits of agreement on log10); share within 2x / 3x;
concentration (top-10 / top-50 share, Gini across counties); coastal vs inland and by region ratios; where each
model has losses the other has none. Out: results/fema_stats_*.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
ours = pd.read_csv(HERE / "results" / "hurricane_eal_by_county.csv", dtype={"fips": str}).set_index("fips")
co = pd.read_csv(HERE.parent / "final" / "counties.csv", dtype={"fips": str}).set_index("fips")
reg = pd.read_csv(HERE / "results" / "best_vs_fema_counties.csv", dtype={"fips": str}, index_col=0).region
CATS = {"property": ("property_eal_usd", "nri_hrcn_eal_bldg_usd2023"), "crop": ("crop_eal_usd", "nri_hrcn_eal_ag_usd2023"),
        "people": ("people_eal_usd", "nri_hrcn_eal_pope_usd2023")}
rng = np.random.default_rng(42)


def lin_ccc(x, y):
    sxy = np.cov(x, y, bias=True)[0, 1]
    return 2 * sxy / (x.var() + y.var() + (x.mean() - y.mean()) ** 2)


def gini(v):
    v = np.sort(v); n = len(v)
    return (2 * np.arange(1, n + 1) - n - 1) @ v / (n * v.sum())


rows, regs = [], []
for cat, (oc, fc) in CATS.items():
    d = pd.DataFrame({"ours": ours[oc], "fema": co[fc].fillna(0), "coastal": co.coastal, "region": reg}).fillna({"region": "Inland / other"})
    any_ = d[(d.ours > 0) | (d.fema > 0)]
    both = d[(d.ours > 0) & (d.fema > 0)]
    hi = both[(both.ours >= 1e5) | (both.fema >= 1e5)] if cat != "property" else both[(both.ours >= 1e6) | (both.fema >= 1e6)]
    lr = np.log10(both.ours / both.fema)
    boot = [np.median(rng.choice(lr.to_numpy(), len(lr))) for _ in range(2000)]
    w = stats.wilcoxon(lr)
    lo, hi_ = lr.mean() - 1.96 * lr.std(), lr.mean() + 1.96 * lr.std()
    hr = np.log10(hi.ours / hi.fema)
    srt = lambda s: np.sort(s.to_numpy())[::-1]
    so, sf = srt(d.ours), srt(d.fema)
    rows.append({
        "category": cat, "ours_total_B": d.ours.sum() / 1e9, "fema_total_B": d.fema.sum() / 1e9,
        "total_ratio": d.ours.sum() / d.fema.sum(),
        "counties_ours_gt0": int((d.ours > 0).sum()), "counties_fema_gt0": int((d.fema > 0).sum()), "counties_both_gt0": len(both),
        "ours_only_counties": int(((d.ours > 0) & (d.fema == 0)).sum()), "ours_only_$M": d.ours[d.fema == 0].sum() / 1e6,
        "fema_only_counties": int(((d.fema > 0) & (d.ours == 0)).sum()), "fema_only_$M": d.fema[d.ours == 0].sum() / 1e6,
        "spearman": stats.spearmanr(any_.ours, any_.fema)[0], "kendall_tau": stats.kendalltau(any_.ours, any_.fema)[0],
        "pearson_log10_both": stats.pearsonr(np.log10(both.ours), np.log10(both.fema))[0],
        "lin_ccc_log10_both": lin_ccc(np.log10(both.ours.to_numpy()), np.log10(both.fema.to_numpy())),
        "median_ratio": 10 ** np.median(lr), "median_ratio_ci95": f"{10 ** np.quantile(boot, .025):.2f} to {10 ** np.quantile(boot, .975):.2f}",
        "share_ours_higher": float((lr > 0).mean()), "wilcoxon_p": w.pvalue,
        "typical_gap_x": 10 ** np.median(np.abs(lr)), "within_2x": float((np.abs(lr) <= np.log10(2)).mean()),
        "within_3x": float((np.abs(lr) <= np.log10(3)).mean()),
        "bland_altman_95_limits_x": f"{10 ** lo:.2f}x to {10 ** hi_:.1f}x",
        "high_risk_counties": len(hi), "high_risk_median_ratio": 10 ** np.median(hr), "high_risk_within_3x": float((np.abs(hr) <= np.log10(3)).mean()),
        "high_risk_spearman": stats.spearmanr(hi.ours, hi.fema)[0],
        "top10_share_ours": so[:10].sum() / so.sum(), "top10_share_fema": sf[:10].sum() / sf.sum(),
        "top50_share_ours": so[:50].sum() / so.sum(), "top50_share_fema": sf[:50].sum() / sf.sum(),
        "gini_ours": gini(d.ours.to_numpy()), "gini_fema": gini(d.fema.to_numpy()),
        "coastal_ratio": d[d.coastal == 1].ours.sum() / d[d.coastal == 1].fema.sum(),
        "inland_ratio": d[d.coastal == 0].ours.sum() / d[d.coastal == 0].fema.sum(),
        "coastal_share_ours": d[d.coastal == 1].ours.sum() / d.ours.sum(), "coastal_share_fema": d[d.coastal == 1].fema.sum() / d.fema.sum()})
    g = d.groupby("region")[["ours", "fema"]].sum()
    for r, x in g.iterrows():
        regs.append({"category": cat, "region": r, "ours_M": x.ours / 1e6, "fema_M": x.fema / 1e6, "ratio": x.ours / x.fema if x.fema else np.nan})

out = pd.DataFrame(rows).set_index("category").T
out.to_csv(HERE / "results" / "fema_stats_by_category.csv")
rg = pd.DataFrame(regs).pivot(index="region", columns="category", values="ratio")
pd.DataFrame(regs).round(3).to_csv(HERE / "results" / "fema_stats_by_region.csv", index=False)
pd.set_option("display.width", 200)
print(out.to_string()); print(rg.round(2))
