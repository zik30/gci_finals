"""Phase 3e — Network quality (drops/blocks/unanswered as RATES) and customer-care contact, with Simpson guards."""
import numpy as np
import pandas as pd

from common import C_CHURN, C_STAY, INK2, auc_1d, load_merged, rate_table, save_table, savefig, setup_plot

df = load_merged()
y = df.churn
plt = setup_plot()

att = df.attempt_Mean.where(df.attempt_Mean > 0)
df["drop_rate"] = df.drop_vce_Mean / df.plcd_vce_Mean.where(df.plcd_vce_Mean > 0)
df["block_rate"] = df.blck_vce_Mean / df.plcd_vce_Mean.where(df.plcd_vce_Mean > 0)
df["dropblk_rate"] = df.drop_blk_Mean / att
df["unan_rate"] = df.unan_vce_Mean / df.plcd_vce_Mean.where(df.plcd_vce_Mean > 0)
df["complete_rate"] = df.complete_Mean / att
df["care_per_100calls"] = 100 * df.custcare_Mean / att

print("=" * 70, "\n1. RAW COUNTS vs RATES — AUC")
rows = []
for c in ["drop_vce_Mean", "blck_vce_Mean", "drop_blk_Mean", "unan_vce_Mean", "custcare_Mean", "cc_mou_Mean",
          "drop_rate", "block_rate", "dropblk_rate", "unan_rate", "complete_rate", "care_per_100calls"]:
    rows.append({"feature": c, "auc": auc_1d(df[c], y), "median_stay": df.loc[y == 0, c].median(),
                 "median_churn": df.loc[y == 1, c].median(), "pct_missing": df[c].isna().mean() * 100})
A = pd.DataFrame(rows)
save_table(A.round(4), "02e_quality_feature_aucs", index=False)
print(A.round(4).to_string(index=False))
print("=> raw counts scale with usage (heavy users drop more calls but churn less); rates isolate quality.")

print("\n2. DROP/BLOCK RATE deciles")
df["dbr_dec"] = pd.qcut(df.dropblk_rate, 10, duplicates="drop")
r = rate_table(df, "dbr_dec")
save_table(r.round(4), "02e_churn_by_dropblk_rate_decile")
print(r.round(4).to_string())

print("\nSIMPSON: raw drop_blk count vs churn — overall and within usage quintile")
df["dbc_q"] = pd.qcut(df.drop_blk_Mean, 5, duplicates="drop")
print("overall:", rate_table(df, "dbc_q").churn_rate.round(4).to_dict())
df["use_q"] = pd.qcut(df.attempt_Mean, 5, duplicates="drop")
s = df.pivot_table(index="use_q", columns="dbc_q", values="churn", aggfunc="mean", observed=True)
print(s.round(3).to_string())
df["dbr_hi"] = df.dropblk_rate > df.dropblk_rate.quantile(0.8)
s2 = df.groupby(["use_q", "dbr_hi"], observed=True)["churn"].agg(["size", "mean"]).unstack()
print("\nHigh drop/block RATE (top 20%) within call-volume quintile:\n", s2.round(4).to_string())
save_table(s2.round(4), "02e_high_dropblk_rate_within_usage")

print("\n3. CUSTOMER CARE")
df["care_bin"] = pd.cut(df.custcare_Mean, [-1, 0, 1, 3, 6, 12, 1e6])
r = rate_table(df, "care_bin")
save_table(r.round(4), "02e_churn_by_custcare")
print(r.round(4).to_string())
s3 = df.groupby(["use_q", df.custcare_Mean > 0], observed=True)["churn"].agg(["size", "mean"]).unstack()
print("\nAny care call within call-volume quintile:\n", s3.round(4).to_string())
save_table(s3.round(4), "02e_care_within_usage")
df["care_rate_bin"] = pd.cut(df.care_per_100calls, [-1, 0, 0.5, 1, 2, 5, 1e6])
print("\nCare calls per 100 attempted calls:\n", rate_table(df, "care_rate_bin").round(4).to_string())

print("\n4. CARE x QUALITY interaction (complaint after bad service?)")
df["care_any"] = df.custcare_Mean > 0
t = df.groupby(["dbr_hi", "care_any"])["churn"].agg(["size", "mean"])
print(t.round(4).to_string())

print("\n5. CARE CONTACT x TENURE WINDOW (does contact at contract expiry 'save' or 'signal'?)")
df["ten_band"] = pd.cut(df.months, [5, 10, 12, 24, 61])
t = df.groupby(["ten_band", "care_any"], observed=True)["churn"].agg(["size", "mean"]).unstack()
print(t.round(4).to_string())
save_table(t.round(4), "02e_care_by_tenure")

print("\n6. OTHER BEHAVIOURAL: three-way, call-wait, forwarding, inbound <1min, received share")
df["recv_share"] = df.recv_vce_Mean / (df.recv_vce_Mean + df.plcd_vce_Mean).where(lambda s: s > 0)
df["short_inbound_share"] = df.inonemin_Mean / df.recv_vce_Mean.where(df.recv_vce_Mean > 0)
df["peak_share"] = df.mou_peav_Mean / (df.mou_peav_Mean + df.mou_opkv_Mean).where(lambda s: s > 0)
df["w2w_share"] = df.mouowylisv_Mean / df.mou_cvce_Mean.where(df.mou_cvce_Mean > 0)
for c in ["threeway_Mean", "callwait_Mean", "callfwdv_Mean", "recv_share", "short_inbound_share", "peak_share",
          "w2w_share", "iwylis_vce_Mean", "recv_sms_Mean"]:
    print(f"AUC({c}) = {auc_1d(df[c], y):.4f}")

# figure: raw vs rate
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
ov = rate_table(df, "dbc_q")
axes[0].bar(range(len(ov)), ov.churn_rate, color=C_STAY, width=0.6)
axes[0].set_xticks(range(len(ov))); axes[0].set_xticklabels([f"Q{i+1}" for i in range(len(ov))])
axes[0].set_title("Raw dropped+blocked calls (count)")
axes[0].set_xlabel("Quintile of monthly dropped/blocked calls"); axes[0].set_ylabel("Churn rate")
rr = rate_table(df, "dbr_dec").dropna()
rr = rr[rr.index.notna()]
axes[1].bar(range(len(rr)), rr.churn_rate, color=C_CHURN, width=0.6)
axes[1].set_xticks(range(len(rr))); axes[1].set_xticklabels([f"D{i+1}" for i in range(len(rr))])
axes[1].set_title("Dropped+blocked as % of attempts (rate)")
axes[1].set_xlabel("Decile of drop/block rate")
for ax in axes:
    ax.axhline(y.mean(), color=INK2, lw=0.8, ls="--"); ax.set_ylim(0.3, 0.65)
fig.suptitle("Raw failure counts hide the quality signal; normalising by call volume reveals it", y=1.02)
savefig(fig, "02e_dropblk_raw_vs_rate")
