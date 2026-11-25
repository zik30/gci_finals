"""Phase 3b — Tenure (contract-cycle) and handset/equipment lifecycle, incl. Simpson's checks."""
import numpy as np
import pandas as pd
from scipy import stats

from common import (C_3, C_CHURN, C_STAY, INK2, cohen_h, load_merged, rate_table, save_table, savefig,
                    setup_plot, wilson_ci)

df = load_merged()
y = df.churn
plt = setup_plot()

print("=" * 70, "\n1. CHURN BY EXACT TENURE MONTH")
t = df.groupby("months")["churn"].agg(n="size", churn="mean")
lo, hi = wilson_ci(t.churn * t.n, t.n)
t["ci_lo"], t["ci_hi"] = lo, hi
t["rev_mean"] = df.groupby("months").rev_Mean.mean()
save_table(t.round(4), "02b_churn_by_month_of_tenure")
print(t[t.n >= 200].round(3).to_string())

# contract-cycle phase: month mod 12
df["cyc"] = df.months % 12
cy = df[df.months >= 13].groupby("cyc")["churn"].agg(["size", "mean"])
print("\nChurn by months mod 12 (tenure >= 13 only):")
print(cy.round(4).to_string())
save_table(cy.round(4), "02b_churn_by_tenure_mod12")

# Key windows
def win(mask, name):
    k, n = y[mask].sum(), mask.sum()
    return {"window": name, "n": int(n), "churn": k / n, "share": n / len(df), "rev_mean": df.loc[mask, "rev_Mean"].mean()}
W = pd.DataFrame([
    win(df.months.between(6, 10), "6-10 (in contract)"),
    win(df.months.between(11, 12), "11-12 (1st expiry)"),
    win(df.months.between(13, 22), "13-22"),
    win(df.months.between(23, 25), "23-25 (2nd expiry)"),
    win(df.months.between(26, 34), "26-34"),
    win(df.months.between(35, 37), "35-37 (3rd expiry)"),
    win(df.months >= 38, "38+"),
])
save_table(W.round(4), "02b_contract_windows", index=False)
print("\nContract windows:")
print(W.round(4).to_string(index=False))
a = df.months.between(11, 12); b = df.months.between(6, 10)
print(f"Cohen h (11-12 vs 6-10): {cohen_h(y[a].mean(), y[b].mean()):.3f}")
print(f"Month 10 -> 11 jump: {t.loc[10,'churn']:.4f} -> {t.loc[11,'churn']:.4f}")

fig, ax = plt.subplots(figsize=(9, 3.8))
tt = t[t.n >= 150]
ax.fill_between(tt.index, tt.ci_lo, tt.ci_hi, color=C_STAY, alpha=0.18, lw=0)
ax.plot(tt.index, tt.churn, color=C_STAY, marker="o", ms=3)
ax.axhline(y.mean(), color=INK2, lw=0.8, ls="--")
for m_ in [12, 24, 36]:
    ax.axvline(m_ + 0.5, color=C_CHURN, lw=0.8, ls=":")
ax.text(12.6, tt.churn.max(), "12/24/36-mo contract ends", color=INK2, va="top", fontsize=8)
ax.set_xlabel("Tenure (months in service)")
ax.set_ylabel("Churn rate (31-60 days later)")
ax.set_title("Churn nearly doubles the month the first 1-year contract expires")
savefig(fig, "02b_churn_by_tenure_month")

print("=" * 70, "\n2. EQUIPMENT AGE")
df["eqp_band"] = pd.cut(df.eqpdays, [-10, 90, 180, 270, 365, 450, 540, 730, 1095, 2000])
e = rate_table(df, "eqp_band")
save_table(e.round(4), "02b_churn_by_eqpdays_band")
print(e.round(4).to_string())

# Handset age relative to tenure
df["eqp_months"] = df.eqpdays / 30.4
df["eqp_frac_tenure"] = df.eqp_months / df.months
df["never_upgraded"] = df.eqp_frac_tenure >= 0.9
print("\nnever_upgraded (handset age >= 90% of tenure):", df.never_upgraded.mean().round(4),
      rate_table(df, "never_upgraded").round(4).to_dict())
df["frac_band"] = pd.cut(df.eqp_frac_tenure, [-1, 0.25, 0.5, 0.75, 0.9, 1.1])
print(rate_table(df, "frac_band").round(4).to_string())

print("\nSIMPSON CHECK: eqpdays effect within tenure strata")
df["ten_band"] = pd.cut(df.months, [5, 10, 12, 15, 24, 36, 61])
df["eqp_old"] = df.eqpdays > 365
st = df.groupby(["ten_band", "eqp_old"], observed=True)["churn"].agg(["size", "mean"]).unstack()
st["diff_pp"] = (st[("mean", True)] - st[("mean", False)]) * 100
print(st.round(4).to_string())
save_table(st.round(4), "02b_eqp_old_by_tenure_band")
from sklearn.metrics import roc_auc_score
for b_, g in df.groupby("ten_band", observed=True):
    gg = g.dropna(subset=["eqpdays"])
    print(f"  AUC(eqpdays) within tenure {b_}: {roc_auc_score(gg.churn, gg.eqpdays):.4f}  n={len(gg)}")

# 2D heatmap tenure x eqp_band
hm = df.pivot_table(index=pd.cut(df.months, [5, 8, 10, 11, 12, 13, 15, 18, 24, 30, 36, 61]),
                    columns=pd.cut(df.eqpdays, [-10, 180, 365, 545, 730, 2000]), values="churn",
                    aggfunc="mean", observed=True)
hn = df.pivot_table(index=pd.cut(df.months, [5, 8, 10, 11, 12, 13, 15, 18, 24, 30, 36, 61]),
                    columns=pd.cut(df.eqpdays, [-10, 180, 365, 545, 730, 2000]), values="churn",
                    aggfunc="size", observed=True)
save_table(hm.round(4), "02b_heatmap_tenure_x_eqp_churn"); save_table(hn, "02b_heatmap_tenure_x_eqp_n")
print("\nChurn heatmap tenure x eqpdays:")
print(hm.round(3).to_string())
print(hn.to_string())

import matplotlib.colors as mcolors
cmap = mcolors.LinearSegmentedColormap.from_list("seq", ["#eef4fc", "#2a78d6", "#0d3a73"])
fig, ax = plt.subplots(figsize=(7, 5))
hm_m = hm.where(hn >= 100)
im = ax.imshow(hm_m.values, cmap=cmap, aspect="auto", vmin=0.25, vmax=0.75)
ax.set_xticks(range(hm.shape[1])); ax.set_xticklabels([str(c) for c in hm.columns], rotation=20)
ax.set_yticks(range(hm.shape[0])); ax.set_yticklabels([str(c) for c in hm.index])
for i in range(hm.shape[0]):
    for j in range(hm.shape[1]):
        v = hm_m.values[i, j]
        if not np.isnan(v):
            ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=7.5, color="white" if v > 0.55 else "#0b0b0b")
ax.grid(False)
ax.set_xlabel("Handset age (days)"); ax.set_ylabel("Tenure (months)")
ax.set_title("Churn rate by tenure x handset age (cells n<100 hidden)")
fig.colorbar(im, ax=ax, label="Churn rate")
savefig(fig, "02b_heatmap_tenure_x_eqp")

print("=" * 70, "\n3. HANDSET ATTRIBUTES")
for c in ["refurb_new", "hnd_webcap", "dualband", "new_cell", "phones", "models"]:
    r = rate_table(df, c, min_n=200)
    print(f"\n{c}:\n{r.round(4).to_string()}")
df["price_band"] = pd.cut(df.hnd_price, [0, 30, 60, 80, 100, 130, 160, 200, 500])
p = rate_table(df, "price_band")
print("\nhnd_price bands:\n", p.round(4).to_string())
save_table(p.round(4), "02b_churn_by_hnd_price")
print("hnd_price value counts top 12:", df.hnd_price.round(2).value_counts().head(12).to_dict())

# hnd_price within eqp age (does a cheap/old phone matter?)
x = df.pivot_table(index="eqp_band", columns=pd.cut(df.hnd_price, [0, 60, 130, 500]), values="churn", aggfunc="mean", observed=True)
print("\nchurn: eqp_band x hnd_price band:\n", x.round(3).to_string())

# phones issued per year of tenure (handset churn velocity)
df["phones_per_yr"] = df.phones / (df.months / 12)
df["ppy_band"] = pd.qcut(df.phones_per_yr, 5, duplicates="drop")
print("\nphones per year of tenure quintile:\n", rate_table(df, "ppy_band").round(4).to_string())

print("=" * 70, "\n4. HANDSET UPGRADE PROXIMITY AT CONTRACT EXPIRY (interaction)")
sub = df[df.months.between(11, 13)]
r = sub.groupby(pd.cut(sub.eqpdays, [-10, 60, 180, 300, 2000]), observed=True)["churn"].agg(["size", "mean"])
print("Tenure 11-13 customers by handset age:\n", r.round(4).to_string())
save_table(r.round(4), "02b_expiry_window_by_eqp")
sub2 = df[df.months.between(6, 10)]
print("Tenure 6-10 by handset age:\n", sub2.groupby(pd.cut(sub2.eqpdays, [-10, 60, 180, 300, 2000]), observed=True)["churn"].agg(["size", "mean"]).round(4).to_string())
