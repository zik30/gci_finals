"""Phase 3d — Billing, plan fit (overage vs. under-utilisation), credit class, revenue at risk."""
import numpy as np
import pandas as pd

from common import C_CHURN, C_STAY, INK2, auc_1d, load_merged, rate_table, save_table, savefig, setup_plot

df = load_merged()
y = df.churn
plt = setup_plot()

print("=" * 70, "\n1. REVENUE COMPOSITION")
print("rev_Mean quantiles:", df.rev_Mean.quantile([.05, .25, .5, .75, .95]).round(2).to_dict())
print("totmrc_Mean quantiles:", df.totmrc_Mean.quantile([.05, .25, .5, .75, .95]).round(2).to_dict())
print("Share of customers with any overage revenue:", round((df.ovrrev_Mean > 0).mean(), 4))
df["ovr_share"] = (df.ovrrev_Mean / df.rev_Mean.where(df.rev_Mean > 0)).clip(0, 1)
df["ovr_share_bin"] = pd.cut(df.ovr_share, [-0.001, 0, 0.1, 0.25, 0.5, 1.0])
r = rate_table(df, "ovr_share_bin")
save_table(r.round(4), "02d_churn_by_overage_share")
print("\nOverage share of bill:\n", r.round(4).to_string())
print("Total overage revenue (sum ovrrev_Mean, $/month):", round(df.ovrrev_Mean.sum(), 0),
      " = %.2f%% of total rev_Mean" % (100 * df.ovrrev_Mean.sum() / df.rev_Mean.sum()))
print("Overage revenue from customers who churn: %.2f%%" % (100 * df.loc[y == 1, "ovrrev_Mean"].sum() / df.ovrrev_Mean.sum()))

print("\n2. PLAN FIT — price per minute & under-utilisation")
df["mrc_per_min"] = df.totmrc_Mean / (df.mou_Mean + 1)
df["rev_per_min"] = df.rev_Mean / (df.mou_Mean + 1)
for c in ["mrc_per_min", "rev_per_min"]:
    print(f"AUC({c}) = {auc_1d(df[c], y):.4f}")
df["rpm_dec"] = pd.qcut(df.rev_per_min, 10, duplicates="drop")
r = rate_table(df, "rpm_dec")
save_table(r.round(4), "02d_churn_by_rev_per_min_decile")
print("Churn by revenue-per-minute decile:\n", r.round(4).to_string())

# Plan-fit 2x2: overage payers vs under-users
df["overage_payer"] = df.ovrrev_Mean > 0
df["under_user"] = df.mrc_per_min > df.mrc_per_min.quantile(0.75)
t = df.groupby(["overage_payer", "under_user"])["churn"].agg(["size", "mean"])
print("\nPlan-fit quadrant:\n", t.round(4).to_string())

# Overage intensity within usage strata (Simpson guard)
df["mou_q"] = pd.qcut(df.mou_Mean, 5, duplicates="drop")
s = df.groupby(["mou_q", "overage_payer"], observed=True)["churn"].agg(["size", "mean"]).unstack()
print("\nOverage payer vs not, within usage quintile:\n", s.round(4).to_string())
save_table(s.round(4), "02d_overage_within_usage")
df["ovrmou_bin"] = pd.cut(df.ovrmou_Mean, [-1, 0, 25, 100, 250, 1e6])
print("\nOverage minutes:\n", rate_table(df, "ovrmou_bin").round(4).to_string())

print("\n3. CREDIT CLASS & SPENDING LIMIT")
df["cr_letter"] = df.crclscod.str[0]
r = rate_table(df, "cr_letter")
save_table(r.round(4), "02d_churn_by_credit_letter")
print(r.round(4).to_string())
print("\ncrclscod (n>=500):\n", rate_table(df, "crclscod", min_n=500).sort_values("churn_rate").round(4).to_string())
print("\nasl_flag:\n", rate_table(df, "asl_flag").round(4).to_string())
x = df.pivot_table(index="cr_letter", columns="asl_flag", values="churn", aggfunc=["mean", "size"])
print(x.round(3).to_string())

print("\n4. VALUE TIERS & REVENUE AT RISK")
df["rev_tier"] = pd.qcut(df.rev_Mean, 5, labels=["Q1 low", "Q2", "Q3", "Q4", "Q5 high"])
g = df.groupby("rev_tier", observed=True).agg(n=("churn", "size"), churn=("churn", "mean"),
                                              rev_mean=("rev_Mean", "mean"), rev_sum=("rev_Mean", "sum"))
g["churned_rev_month"] = df[y == 1].groupby("rev_tier", observed=True).rev_Mean.sum()
g["share_of_lost_rev"] = g.churned_rev_month / g.churned_rev_month.sum()
save_table(g.round(4), "02d_revenue_at_risk_by_tier")
print(g.round(3).to_string())
print("Total monthly revenue (sum rev_Mean): %.0f; churners' monthly revenue: %.0f (%.2f%%)"
      % (df.rev_Mean.sum(), df.loc[y == 1, "rev_Mean"].sum(), 100 * df.loc[y == 1, "rev_Mean"].sum() / df.rev_Mean.sum()))
print("Mean rev_Mean churn vs stay:", df.groupby("churn").rev_Mean.mean().round(2).to_dict(),
      " median:", df.groupby("churn").rev_Mean.median().round(2).to_dict())
print("Mean lifetime adjrev churn vs stay:", df.groupby("churn").adjrev.mean().round(1).to_dict())

print("\n5. MRC (plan price) bands")
df["mrc_band"] = pd.cut(df.totmrc_Mean, [-100, 20, 30, 40, 50, 60, 75, 100, 1000])
r = rate_table(df, "mrc_band")
save_table(r.round(4), "02d_churn_by_mrc_band")
print(r.round(4).to_string())
print("Most common totmrc values:", df.totmrc_Mean.round(2).value_counts().head(10).to_dict())

print("\n6. REVENUE TREND x VALUE: high-value customers in decline")
df["rev_drop"] = df.change_rev < -0.2 * df.avg3rev
t = df.groupby(["rev_tier", "rev_drop"], observed=True)["churn"].agg(["size", "mean"]).unstack()
print(t.round(4).to_string())

print("\n7. ROAMING / DIRECTORY ASSIST / DATA")
for c in ["roam_Mean", "da_Mean", "datovr_Mean", "plcd_dat_Mean"]:
    df[c + "_any"] = df[c] > 0
    print(c, "any>0:", rate_table(df, c + "_any").round(4)[["n", "churn_rate"]].to_dict())

# Figure: churn by rev per min decile
r = rate_table(df, "rpm_dec")
fig, ax = plt.subplots(figsize=(8, 3.6))
ax.bar(range(len(r)), r.churn_rate, color=C_STAY, width=0.65)
ax.axhline(y.mean(), color=INK2, lw=0.8, ls="--")
ax.set_xticks(range(len(r))); ax.set_xticklabels([f"D{i+1}" for i in range(len(r))])
for i, v in enumerate(r.churn_rate):
    ax.text(i, v + 0.008, f"{v:.0%}", ha="center", fontsize=8, color=INK2)
ax.set_ylim(0, 0.75)
ax.set_xlabel("Effective price per minute decile (D1 = cheapest per minute, D10 = pays most per minute used)")
ax.set_ylabel("Churn rate")
ax.set_title("Customers paying for minutes they don't use churn most")
savefig(fig, "02d_churn_by_rev_per_min")
