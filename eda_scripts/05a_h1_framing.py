"""Sprint 1-1 / T1 — H1 framing with NON-overlapping tenure windows.

Windows: 6-9 (in contract), 10-12 (cliff), 13-24, 25+.
Per window: n, churn rate + Wilson 95% CI, share of base, share of all churners, share of churned monthly revenue.
Slide contrast 10-12 vs 6-9: difference in pp (bootstrap 95% CI, 2,000 resamples), Cohen's h, and a logistic OR
for the 10-12 flag fitted on months 6-12 only, controlling for log usage and log revenue.

Output: eda_outputs/tables/05a_h1_framing.csv
"""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from common import SEED, cohen_h, load_merged, save_table, wilson_ci

df = load_merged()
y = df.churn
rng = np.random.default_rng(SEED)

windows = {"6-9": (6, 9), "10-12": (10, 12), "13-24": (13, 24), "25+": (25, 10_000)}
df["window"] = None
for name, (lo, hi) in windows.items():
    df.loc[df.months.between(lo, hi), "window"] = name
assert df.window.notna().all(), "every customer must fall in exactly one window"

churned_rev_total = df.loc[y == 1, "rev_Mean"].sum()  # NaN rev_Mean (357 rows) are skipped by sum()
rows = []
for name in windows:
    g = df[df.window == name]
    k, n = int(g.churn.sum()), len(g)
    lo, hi = wilson_ci(k, n)
    rows.append({
        "row_type": "window", "window": name, "n": n, "churn_rate": k / n, "wilson_lo": lo, "wilson_hi": hi,
        "share_of_base": n / len(df), "share_of_churners": k / int(y.sum()),
        "share_of_churned_rev": g.loc[g.churn == 1, "rev_Mean"].sum() / churned_rev_total,
    })
W = pd.DataFrame(rows)
print("=" * 70, "\nT1. NON-OVERLAPPING TENURE WINDOWS")
print(W.round(4).to_string(index=False))
print("Check: shares sum to", W.share_of_base.sum().round(6), "/", W.share_of_churners.sum().round(6),
      "/", W.share_of_churned_rev.sum().round(6))

# ---- slide contrast: 10-12 vs 6-9
a = df.loc[df.window == "10-12", "churn"].values
b = df.loc[df.window == "6-9", "churn"].values
diff = a.mean() - b.mean()
boots = np.array([rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(2000)])
d_lo, d_hi = np.percentile(boots, [2.5, 97.5])
h = cohen_h(a.mean(), b.mean())

sub = df[df.months.between(6, 12)].copy()
sub["cliff"] = sub.months.between(10, 12).astype(int)
sub["log_mou"] = np.log1p(sub.mou_Mean.clip(lower=0))
sub["log_rev"] = np.log1p(sub.rev_Mean.clip(lower=0))
n_before = len(sub)
sub = sub.dropna(subset=["log_mou", "log_rev"])
m = smf.logit("churn ~ cliff + log_mou + log_rev", data=sub).fit(disp=0)
OR, (or_lo, or_hi), p = np.exp(m.params["cliff"]), np.exp(m.conf_int().loc["cliff"]).values, m.pvalues["cliff"]
m0 = smf.logit("churn ~ cliff", data=sub).fit(disp=0)
OR_raw = np.exp(m0.params["cliff"])

print("\n" + "=" * 70, "\nSLIDE CONTRAST: 10-12 vs 6-9")
print(f"churn 10-12 = {a.mean():.4f} (n={len(a)})   churn 6-9 = {b.mean():.4f} (n={len(b)})")
print(f"difference = {diff*100:+.2f} pp   bootstrap 95% CI [{d_lo*100:.2f}, {d_hi*100:.2f}] (2,000 resamples)")
print(f"ratio of churn rates = {a.mean()/b.mean():.3f}x   Cohen's h = {h:.3f}")
print(f"Logit on months 6-12 (n={len(sub)}, dropped {n_before-len(sub)} rows with missing usage/revenue):")
print(f"   unadjusted OR = {OR_raw:.3f}   adjusted OR (log usage, log revenue) = {OR:.3f}  95% CI [{or_lo:.3f}, {or_hi:.3f}]  p = {p:.2e}")

C = pd.DataFrame([{
    "row_type": "contrast", "window": "10-12 vs 6-9", "n": len(a) + len(b),
    "churn_rate": np.nan, "diff_pp": diff * 100, "diff_ci_lo_pp": d_lo * 100, "diff_ci_hi_pp": d_hi * 100,
    "rate_ratio": a.mean() / b.mean(), "cohen_h": h, "or_unadjusted": OR_raw, "or_adjusted": OR,
    "or_ci_lo": or_lo, "or_ci_hi": or_hi, "or_p": p, "logit_n": len(sub),
    "logit_controls": "log1p(mou_Mean), log1p(rev_Mean); months 6-12 only",
}])
out = pd.concat([W, C], ignore_index=True)
p_ = save_table(out.round(6), "05a_h1_framing", index=False)
print("\nSaved", p_)
