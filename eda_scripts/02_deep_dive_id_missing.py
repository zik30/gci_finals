"""Phase 3a — Customer_ID ordering artifact, Missing-Not-At-Random patterns, Record duplicates."""
import numpy as np
import pandas as pd
from scipy import stats

from common import (C_CHURN, C_STAY, INK2, auc_1d, cohen_h, load_merged, load_raw, rate_table,
                    save_table, savefig, setup_plot, wilson_ci)

df = load_merged()
y = df.churn
plt = setup_plot()

print("=" * 70, "\n1. CUSTOMER_ID ORDER vs CHURN — fine-grained")
df["id_pct"] = pd.qcut(df.Customer_ID, 50, labels=False)
t = df.groupby("id_pct").agg(n=("churn", "size"), churn=("churn", "mean"), months=("months", "mean"),
                             eqpdays=("eqpdays", "mean"), rev=("rev_Mean", "mean"), mou=("mou_Mean", "mean"))
save_table(t.round(4), "02a_churn_by_id_2pct_bins")
print(t.round(3).to_string())

# Find the breakpoint: rolling churn in 1000-row windows
roll = y.rolling(2000, center=True).mean()
print("\nRolling-2000 churn at ID positions:", {i: round(roll.iloc[i], 3) for i in range(5000, 100000, 5000)})

# Changepoint search: single split maximizing chi2
best = None
cs = y.cumsum().values
n = len(y)
for k in range(5000, 99000, 250):
    p1 = cs[k - 1] / k
    p2 = (cs[-1] - cs[k - 1]) / (n - k)
    z = abs(p1 - p2) / np.sqrt(y.mean() * (1 - y.mean()) * (1 / k + 1 / (n - k)))
    if best is None or z > best[1]:
        best = (k, z, p1, p2)
print(f"Best single changepoint at row {best[0]} (ID {df.Customer_ID.iloc[best[0]]}): z={best[1]:.1f} before={best[2]:.4f} after={best[3]:.4f}")

# Is the last 10% different in covariates? standardized mean differences
tail = df.Customer_ID >= df.Customer_ID.quantile(0.9)
num = df.select_dtypes("number").drop(columns=["Customer_ID", "churn", "id_pct"])
smd = ((num[tail].mean() - num[~tail].mean()) / num.std()).sort_values(key=abs, ascending=False)
save_table(smd.round(4).to_frame("smd_last10pct_vs_rest"), "02a_id_tail_smd")
print("\nTop standardized mean differences, last-10% IDs vs rest:")
print(smd.head(15).round(3).to_string())
cat_shift = {}
for c in ["area", "crclscod", "new_cell", "asl_flag", "hnd_webcap", "refurb_new", "dualband", "prizm_social_one"]:
    a = df.loc[tail, c].fillna("NA").value_counts(normalize=True)
    b = df.loc[~tail, c].fillna("NA").value_counts(normalize=True)
    tv = 0.5 * (a.reindex(a.index.union(b.index), fill_value=0) - b.reindex(a.index.union(b.index), fill_value=0)).abs().sum()
    cat_shift[c] = round(tv, 4)
print("Total-variation distance of categorical mix, last-10% vs rest:", cat_shift)

# Does the ID effect survive inside tenure strata? (is it just a tenure/cohort proxy?)
df["ten_band"] = pd.cut(df.months, [5, 10, 12, 15, 24, 36, 61])
strat = df.groupby(["ten_band", tail.rename("last10pct")], observed=True)["churn"].agg(["size", "mean"]).unstack()
print("\nChurn by tenure band x (last-10% ID):")
print(strat.round(4).to_string())
save_table(strat.round(4), "02a_id_tail_by_tenure")

fig, ax = plt.subplots(figsize=(8, 3.6))
ax.plot(np.arange(n), roll, color=C_STAY, lw=1.6)
ax.axhline(y.mean(), color=INK2, lw=0.8, ls="--")
ax.axvline(best[0], color=C_CHURN, lw=1, ls=":")
ax.text(best[0], roll.max(), f" changepoint row {best[0]:,}", color=INK2, va="top")
ax.set_xlabel("Row position (= Customer_ID order)")
ax.set_ylabel("Churn rate (rolling 2,000 rows)")
ax.set_title("Churn rate drifts with Customer_ID order — ID is not exchangeable")
savefig(fig, "02a_churn_vs_id_order")

print("=" * 70, "\n2. MISSINGNESS INDICATORS vs CHURN (MNAR test)")
miss_cols = df.columns[df.isna().any()].tolist()
rows = []
for c in miss_cols:
    m = df[c].isna()
    k1, n1 = y[m].sum(), m.sum()
    k0, n0 = y[~m].sum(), (~m).sum()
    tab = np.array([[k1, n1 - k1], [k0, n0 - k0]])
    chi2, p, _, _ = stats.chi2_contingency(tab)
    lo, hi = wilson_ci(k1, n1)
    rows.append({"col": c, "n_missing": n1, "churn_missing": k1 / n1, "ci_lo": lo, "ci_hi": hi,
                 "churn_present": k0 / n0, "diff_pp": (k1 / n1 - k0 / n0) * 100,
                 "cohen_h": cohen_h(k1 / n1, k0 / n0), "chi2_p": p})
mn = pd.DataFrame(rows).sort_values("chi2_p")
save_table(mn.round(6), "02a_missingness_vs_churn", index=False)
print(mn.round(4).to_string(index=False))

print("\nNumber of missing demographic fields per customer vs churn:")
demo = ["numbcars", "dwllsize", "HHstatin", "ownrent", "dwlltype", "lor", "income", "adults", "infobase"]
df["n_demo_missing"] = df[demo].isna().sum(axis=1)
print(rate_table(df, "n_demo_missing").round(4).to_string())
save_table(rate_table(df, "n_demo_missing").round(4), "02a_churn_by_n_demo_missing")

print("\nWho are the change_mou-missing customers? (profile vs rest)")
m = df.change_mou.isna()
prof = pd.DataFrame({
    "missing_change_mou": df[m][["months", "eqpdays", "mou_Mean", "rev_Mean", "avg3mou", "avgmou", "totmrc_Mean"]].median(),
    "rest": df[~m][["months", "eqpdays", "mou_Mean", "rev_Mean", "avg3mou", "avgmou", "totmrc_Mean"]].median()})
print(prof.round(2).to_string())
print("mou_Mean==0 share | change_mou missing:", round((df.loc[m, "mou_Mean"] == 0).mean(), 4),
      " | present:", round((df.loc[~m, "mou_Mean"] == 0).mean(), 4))
print("rev block missing ⊂ change_mou missing?", (df.rev_Mean.isna() & ~m).sum() == 0,
      " overlap:", (df.rev_Mean.isna() & m).sum())
print("avg6 missing: months distribution:", df.loc[df.avg6mou.isna(), "months"].value_counts().head(8).to_dict())
print("avg6 missing — min/max months:", df.loc[df.avg6mou.isna(), "months"].agg(["min", "max"]).to_dict(),
      "  months==6 count overall:", (df.months == 6).sum(), " months<=7 count:", (df.months <= 7).sum())
print("avg6 missing churn by months (<=7):")
print(df[df.months <= 7].groupby([df.months, df.avg6mou.isna()])["churn"].agg(["size", "mean"]).round(4).to_string())

# missing rev block -> what else?
rb = df.rev_Mean.isna()
print("\nRev-block-missing customers (n=%d): churn=%.4f, median months=%.1f, median eqpdays=%.1f, avg3mou median=%.1f, totmou median=%.1f"
      % (rb.sum(), y[rb].mean(), df.loc[rb, "months"].median(), df.loc[rb, "eqpdays"].median(),
         df.loc[rb, "avg3mou"].median(), df.loc[rb, "totmou"].median()))

print("=" * 70, "\n3. RECORD DUPLICATES (excl ID)")
client, record = load_raw()
rd = record.drop(columns="Customer_ID")
dmask = rd.drop(columns="churn").duplicated(keep=False)
print("Record rows identical on all usage cols (excl ID & churn), keep=False:", dmask.sum())
sub = record[dmask]
usage_cols = rd.columns.drop("churn")
print("Of those, all usage == 0 or NaN:", ((sub[usage_cols].fillna(0) == 0).all(axis=1)).sum())
print("Share NaN in rev_Mean among dup rows:", sub.rev_Mean.isna().mean().round(4))
print("Churn among Record-duplicate rows:", sub.churn.mean().round(4), " n=", len(sub))
nz = sub[usage_cols].fillna(0).ne(0).sum()
print("Non-zero columns inside duplicate block (count of rows non-zero):", nz[nz > 0].to_dict())
dfd = df[dmask.values]
print("Duplicate-block months median:", dfd.months.median(), " eqpdays median:", dfd.eqpdays.median(),
      " totmou median:", dfd.totmou.median(), " avg3mou median:", dfd.avg3mou.median())
df["zero_usage_snapshot"] = (df[["mou_Mean", "attempt_Mean", "complete_Mean", "recv_vce_Mean"]].fillna(0) == 0).all(axis=1)
print("\nZero-activity snapshot (mou,attempt,complete,recv all 0/NaN):", df.zero_usage_snapshot.sum(),
      " churn:", round(y[df.zero_usage_snapshot].mean(), 4), " vs rest:", round(y[~df.zero_usage_snapshot].mean(), 4))
print(" of which with lifetime totmou>0 (went silent):", (df.zero_usage_snapshot & (df.totmou > 0)).sum(),
      " churn:", round(y[df.zero_usage_snapshot & (df.totmou > 0)].mean(), 4))

# figure: missingness churn lift
top = mn[mn.n_missing >= 300].copy()
top = top.drop_duplicates(subset=["n_missing", "churn_missing"]).head(12).sort_values("diff_pp")
fig, ax = plt.subplots(figsize=(7.5, 4.6))
cols = [C_CHURN if v > 0 else C_STAY for v in top.diff_pp]
ax.barh(top.col + "  (n=" + top.n_missing.astype(str) + ")", top.diff_pp, color=cols, height=0.6)
ax.axvline(0, color=INK2, lw=0.8)
ax.set_xlabel("Churn rate when field is missing minus when present (percentage points)")
ax.set_title("Missingness is informative: blank usage fields mark imminent churners")
savefig(fig, "02a_missingness_churn_lift")
print("\nSaved figures + tables.")
