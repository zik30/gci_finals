"""Phase 3c — Behavioural velocity: change_mou/change_rev, 3m vs 6m vs lifetime windows, silent customers.

The data has no event log; 'dynamics' are reconstructed from the nested windows each row carries:
  lifetime (avgmou/avgrev/avgqty), 6-month (avg6*), 3-month (avg3*), current snapshot (*_Mean), change_* (% vs 3m).
"""
import numpy as np
import pandas as pd

from common import (C_3, C_CHURN, C_STAY, INK2, auc_1d, load_merged, rate_table, save_table, savefig,
                    setup_plot)

df = load_merged()
y = df.churn
plt = setup_plot()

print("=" * 70, "\n1. What exactly is change_mou? (verify definition)")
# Overview says: % change in monthly MOU vs previous 3-month average. Test: is it absolute or %?
cand = {
    "mou_Mean - avg3mou": df.mou_Mean - df.avg3mou,
    "(mou_Mean-avg3mou)/avg3mou*100": (df.mou_Mean - df.avg3mou) / df.avg3mou.replace(0, np.nan) * 100,
}
for k, v in cand.items():
    m = v.notna() & df.change_mou.notna()
    print(f"corr(change_mou, {k}) = {np.corrcoef(df.change_mou[m], v[m])[0,1]:.4f}")
print("change_mou quantiles:", df.change_mou.quantile([.01, .05, .25, .5, .75, .95, .99]).round(2).to_dict())
print("change_rev quantiles:", df.change_rev.quantile([.01, .05, .25, .5, .75, .95, .99]).round(2).to_dict())
print("=> change_mou behaves like an ABSOLUTE minute delta (units = minutes), not a percentage, if the 1st corr is higher.")

print("=" * 70, "\n2. CHURN BY change_mou / change_rev DECILES")
for c in ["change_mou", "change_rev"]:
    df[c + "_dec"] = pd.qcut(df[c], 10, duplicates="drop")
    r = rate_table(df, c + "_dec")
    save_table(r.round(4), f"02c_churn_by_{c}_decile")
    print(f"\n{c}:\n{r.round(4).to_string()}")

# relative change, normalised by baseline (scale-free velocity)
df["mou_rel_chg"] = df.change_mou / (df.avg3mou + 10)
df["mou_rel_chg_bin"] = pd.cut(df.mou_rel_chg, [-np.inf, -0.75, -0.5, -0.25, -0.1, 0.1, 0.25, 0.5, np.inf])
r = rate_table(df, "mou_rel_chg_bin")
save_table(r.round(4), "02c_churn_by_relative_mou_change")
print("\nRelative MOU change (change_mou / (avg3mou+10)):\n", r.round(4).to_string())
print("AUC(mou_rel_chg) =", round(auc_1d(df.mou_rel_chg, y), 4), " AUC(change_mou) =", round(auc_1d(df.change_mou, y), 4))

print("=" * 70, "\n3. NESTED WINDOW RATIOS (3m vs 6m vs lifetime)")
eps = 1
feats = {
    "r_mou_3v6": (df.avg3mou + eps) / (df.avg6mou + eps),
    "r_mou_3vL": (df.avg3mou + eps) / (df.avgmou + eps),
    "r_mou_curv3": (df.mou_Mean + eps) / (df.avg3mou + eps),
    "r_rev_3v6": (df.avg3rev + eps) / (df.avg6rev + eps),
    "r_rev_3vL": (df.avg3rev + eps) / (df.avgrev + eps),
    "r_qty_3vL": (df.avg3qty + eps) / (df.avgqty + eps),
    "r_qty_3v6": (df.avg3qty + eps) / (df.avg6qty + eps),
}
rows = []
for k, v in feats.items():
    df[k] = v
    rows.append({"feature": k, "auc": auc_1d(v, y), "median_stay": v[y == 0].median(), "median_churn": v[y == 1].median()})
R = pd.DataFrame(rows)
save_table(R.round(4), "02c_window_ratio_aucs", index=False)
print(R.round(4).to_string(index=False))
for k in ["r_mou_3vL", "r_mou_curv3"]:
    df[k + "_bin"] = pd.cut(df[k], [0, 0.25, 0.5, 0.75, 0.9, 1.1, 1.3, 2, np.inf])
    r = rate_table(df, k + "_bin")
    save_table(r.round(4), f"02c_churn_by_{k}")
    print(f"\n{k}:\n{r.round(4).to_string()}")

print("=" * 70, "\n4. USAGE LEVEL vs CHURN (is low usage itself risky?)")
df["mou_dec"] = pd.qcut(df.mou_Mean, 10, duplicates="drop")
r = rate_table(df, "mou_dec")
save_table(r.round(4), "02c_churn_by_mou_decile")
print(r.round(4).to_string())

print("\nSIMPSON CHECK: does decline matter within usage-level strata?")
df["mou_q"] = pd.qcut(df.avg3mou, 5, duplicates="drop")
df["decline"] = df.change_mou < -0.25 * (df.avg3mou + 10)
s = df.groupby(["mou_q", "decline"], observed=True)["churn"].agg(["size", "mean"]).unstack()
print(s.round(4).to_string())
save_table(s.round(4), "02c_decline_within_usage_quintile")

print("\nSIMPSON CHECK: decline effect within tenure windows")
df["ten_band"] = pd.cut(df.months, [5, 10, 12, 24, 61])
s2 = df.groupby(["ten_band", "decline"], observed=True)["churn"].agg(["size", "mean"]).unstack()
print(s2.round(4).to_string())
save_table(s2.round(4), "02c_decline_within_tenure")

print("=" * 70, "\n5. SILENT / DORMANT CUSTOMERS")
df["silent_now"] = df.mou_Mean.fillna(0) == 0
df["near_silent"] = df.mou_Mean.fillna(0) < 10
for c in ["silent_now", "near_silent"]:
    print(c, rate_table(df, c).round(4).to_dict())
# Revenue still billed while silent (paying but not using -> about to cancel?)
sil = df[df.silent_now]
print("Silent customers: n=%d churn=%.4f median rev_Mean=%.2f median totmrc=%.2f median months=%.0f"
      % (len(sil), sil.churn.mean(), sil.rev_Mean.median(), sil.totmrc_Mean.median(), sil.months.median()))

print("=" * 70, "\n6. DIRECTION CONSISTENCY: mou & rev both falling")
df["both_fall"] = (df.change_mou < 0) & (df.change_rev < 0)
df["mou_fall_rev_up"] = (df.change_mou < 0) & (df.change_rev > 0)
for c in ["both_fall", "mou_fall_rev_up"]:
    print(c, rate_table(df, c).round(4).to_dict())

# Figure: churn vs relative MOU change
r = rate_table(df, "mou_rel_chg_bin")
fig, ax = plt.subplots(figsize=(8, 3.8))
labels = ["<-75%", "-75..-50%", "-50..-25%", "-25..-10%", "±10%", "+10..25%", "+25..50%", ">+50%", "change\nmissing"]
ax.bar(range(len(r)), r.churn_rate, color=C_STAY, width=0.65)
for i, (cr, n) in enumerate(zip(r.churn_rate, r.n)):
    ax.text(i, cr + 0.01, f"{cr:.0%}\nn={n:,}", ha="center", fontsize=7.5, color=INK2)
ax.axhline(y.mean(), color=INK2, lw=0.8, ls="--")
ax.set_xticks(range(len(r))); ax.set_xticklabels(labels[:len(r)], fontsize=8)
ax.set_ylim(0, 0.8)
ax.set_xlabel("Current-month minutes vs prior 3-month average (relative change)")
ax.set_ylabel("Churn rate")
ax.set_title("Usage collapse precedes churn; usage growth does not protect")
savefig(fig, "02c_churn_by_relative_mou_change")

# Figure: decline effect by usage quintile
fig, ax = plt.subplots(figsize=(7.5, 3.8))
xs = np.arange(len(s))
ax.bar(xs - 0.17, s[("mean", False)], width=0.32, color=C_STAY, label="stable/growing")
ax.bar(xs + 0.17, s[("mean", True)], width=0.32, color=C_CHURN, label="declined >25%")
ax.set_xticks(xs); ax.set_xticklabels([f"Q{i+1}" for i in xs])
ax.set_xlabel("Baseline usage quintile (avg3mou, Q1=lowest)")
ax.set_ylabel("Churn rate"); ax.legend()
ax.set_title("Usage decline raises churn in every usage tier")
savefig(fig, "02c_decline_by_usage_quintile")
