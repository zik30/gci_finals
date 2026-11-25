"""Phase 3h — Robustness of headline effects: adjusted odds ratios (logit with controls), bootstrap CIs,
fine-grained handset-age step, and a revenue-weighted view of each risk flag."""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from common import C_CHURN, C_STAY, INK2, cohen_h, load_merged, save_table, savefig, setup_plot

df = load_merged()
plt = setup_plot()
rng = np.random.default_rng(42)

att = df.attempt_Mean.where(df.attempt_Mean > 0)
d = pd.DataFrame({
    "churn": df.churn,
    "cliff": df.months.between(10, 12).astype(int),
    "log_months": np.log(df.months),
    "decline25": (df.change_mou < -0.25 * (df.avg3mou + 10)).astype(int),
    "collapse_3vL": ((df.avg3mou + 1) / (df.avgmou + 1) <= 0.5).astype(int),
    "silent_now": (df.mou_Mean.fillna(0) == 0).astype(int),
    "miss_change": df.change_mou.isna().astype(int),
    "inactive_line": ((df.uniqsubs - df.actvsubs) > 0).astype(int),
    "dbr_top20": (df.drop_blk_Mean / att > (df.drop_blk_Mean / att).quantile(0.8)).astype(int),
    "care_any": (df.custcare_Mean > 0).astype(int),
    "overage_payer": (df.ovrrev_Mean > 0).astype(int),
    "old_handset_365": (df.eqpdays > 365).astype(int),
    "cheap_handset": (df.hnd_price <= 30).astype(int),
    "refurb": (df.refurb_new == "R").astype(int),
    "webcap_missing": df.hnd_webcap.isna().astype(int),
    "asl": (df.asl_flag == "Y").astype(int),
    "log_mou": np.log1p(df.mou_Mean.fillna(0).clip(lower=0)),
    "log_rev": np.log1p(df.rev_Mean.fillna(0).clip(lower=0)),
    "rev": df.rev_Mean,
})
flags = ["cliff", "decline25", "collapse_3vL", "silent_now", "miss_change", "inactive_line", "dbr_top20",
         "care_any", "overage_payer", "old_handset_365", "cheap_handset", "refurb", "webcap_missing", "asl"]

print("=" * 70, "\n1. MULTIVARIABLE LOGIT: adjusted odds ratios (controls: log tenure, log usage, log revenue)")
formula = "churn ~ " + " + ".join(flags) + " + log_months + log_mou + log_rev"
m = smf.logit(formula, data=d).fit(disp=0)
OR = pd.DataFrame({"OR": np.exp(m.params), "ci_lo": np.exp(m.conf_int()[0]), "ci_hi": np.exp(m.conf_int()[1]), "p": m.pvalues})
save_table(OR.round(5), "02h_adjusted_odds_ratios")
print(OR.round(4).to_string())
print("pseudo-R2 (McFadden):", round(m.prsquared, 4), " n=", int(m.nobs))

print("\n2. Interaction checks (logit)")
for f in ["cliff * old_handset_365", "care_any * log_months", "overage_payer * log_mou", "dbr_top20 * log_mou"]:
    mm = smf.logit(f"churn ~ {f}", data=d).fit(disp=0)
    term = [t for t in mm.params.index if ":" in t][0]
    print(f"{f:28s}  interaction coef={mm.params[term]:+.4f}  p={mm.pvalues[term]:.2e}")

print("\n3. BOOTSTRAP 95% CI of raw churn-rate differences (1000 resamples)")
def boot_diff(mask, B=1000):
    a, b = d.churn[mask].values, d.churn[~mask].values
    diffs = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(B)]
    return a.mean() - b.mean(), np.percentile(diffs, 2.5), np.percentile(diffs, 97.5), len(a)
rows = []
for f in flags:
    diff, lo, hi, n = boot_diff(d[f] == 1)
    revshare = d.rev[d[f] == 1].sum() / d.rev.sum()
    churned_rev = d.rev[(d[f] == 1) & (d.churn == 1)].sum()
    rows.append({"flag": f, "n_flagged": n, "share": n / len(d), "churn_flagged": d.churn[d[f] == 1].mean(),
                 "churn_rest": d.churn[d[f] == 0].mean(), "diff_pp": diff * 100, "ci_lo_pp": lo * 100,
                 "ci_hi_pp": hi * 100, "cohen_h": cohen_h(d.churn[d[f] == 1].mean(), d.churn[d[f] == 0].mean()),
                 "share_of_total_rev": revshare, "churned_rev_month": churned_rev})
B = pd.DataFrame(rows).sort_values("diff_pp", ascending=False)
save_table(B.round(4), "02h_bootstrap_flag_effects", index=False)
print(B.round(4).to_string(index=False))

print("\n4. FINE-GRAINED HANDSET AGE (30-day bins) for tenure >= 18 months (outside contract cliff)")
s = df[df.months >= 18]
bins = np.arange(0, 1110, 30)
t = s.groupby(pd.cut(s.eqpdays, bins), observed=True)["churn"].agg(["size", "mean"])
t = t[t["size"] >= 150]
save_table(t.round(4), "02h_eqpdays_30d_bins_tenure18plus")
print(t.round(3).to_string())

fig, ax = plt.subplots(figsize=(9, 3.6))
mids = [iv.mid for iv in t.index]
ax.plot(mids, t["mean"], color=C_STAY, marker="o", ms=3)
ax.axvline(365, color=C_CHURN, lw=0.8, ls=":")
ax.text(370, t["mean"].max(), " 1 year", color=INK2, va="top")
ax.axhline(df.churn.mean(), color=INK2, lw=0.8, ls="--")
ax.set_xlabel("Handset age (days, 30-day bins)"); ax.set_ylabel("Churn rate")
ax.set_title("Long-tenure customers (18+ months): churn steps up as handsets pass ~1 year")
savefig(fig, "02h_eqpdays_fine_tenure18plus")

# Figure: adjusted OR forest
o = OR.loc[flags].sort_values("OR")
fig, ax = plt.subplots(figsize=(7, 4.8))
ax.hlines(range(len(o)), o.ci_lo, o.ci_hi, color="#c3c2b7", lw=2)
ax.scatter(o.OR, range(len(o)), color=[C_CHURN if v > 1 else C_STAY for v in o.OR], s=30, zorder=3)
ax.axvline(1, color=INK2, lw=0.8)
ax.set_xscale("log")
from matplotlib.ticker import FixedLocator, FormatStrFormatter, NullFormatter
ax.xaxis.set_major_locator(FixedLocator([0.7, 1, 1.5, 2, 3])); ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f")); ax.xaxis.set_minor_formatter(NullFormatter())
ax.set_yticks(range(len(o))); ax.set_yticklabels(o.index)
ax.set_xlabel("Adjusted odds ratio of churn (log scale, 95% CI)")
ax.set_title("Risk flags after controlling for tenure, usage and revenue")
savefig(fig, "02h_adjusted_odds_ratios")
