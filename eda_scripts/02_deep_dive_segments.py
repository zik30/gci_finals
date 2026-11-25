"""Phase 3f — Segment behaviour: geography, lifestyle, household, credit; heterogeneity of the contract-expiry cliff."""
import numpy as np
import pandas as pd
from scipy import stats

from common import C_CHURN, C_STAY, INK2, load_merged, rate_table, save_table, savefig, setup_plot

df = load_merged()
y = df.churn
plt = setup_plot()
df["cliff"] = df.months.between(10, 12)
df["early"] = df.months.between(6, 9)
df["cr_letter"] = df.crclscod.str[0]

print("=" * 70, "\n1. SEGMENT CHURN RATES (chi2 test of independence)")
seg_cols = ["area", "prizm_social_one", "marital", "ethnic", "ownrent", "dwlltype", "HHstatin", "dwllsize",
            "infobase", "creditcd", "new_cell", "asl_flag", "refurb_new", "hnd_webcap", "dualband",
            "kid0_2", "kid16_17", "income", "adults", "numbcars", "lor", "forgntvl", "truck", "rv", "uniqsubs", "actvsubs"]
rows = []
for c in seg_cols:
    x = df[c].fillna(-999 if df[c].dtype != object else "NA")
    tab = pd.crosstab(x, y)
    chi2, p, dof, _ = stats.chi2_contingency(tab)
    v = np.sqrt(chi2 / (tab.values.sum() * (min(tab.shape) - 1)))
    rr = tab[1] / tab.sum(axis=1)
    rr = rr[tab.sum(axis=1) >= 300]
    rows.append({"col": c, "levels": tab.shape[0], "cramers_v": v, "p": p,
                 "min_rate_level(n>=300)": f"{rr.idxmin()}={rr.min():.3f}", "max_rate_level(n>=300)": f"{rr.idxmax()}={rr.max():.3f}"})
S = pd.DataFrame(rows).sort_values("cramers_v", ascending=False)
save_table(S.round(5), "02f_segment_association", index=False)
print(S.round(4).to_string(index=False))

print("\n2. AREA detail")
a = rate_table(df, "area").sort_values("churn_rate")
a["rev_mean"] = df.groupby("area").rev_Mean.mean()
a["months_mean"] = df.groupby("area").months.mean()
save_table(a.round(4), "02f_churn_by_area")
print(a.round(4).to_string())

print("\n3. HOUSEHOLD: subscribers")
for c in ["uniqsubs", "actvsubs"]:
    print(rate_table(df, df[c].clip(upper=5).rename(c)).round(4).to_string())
df["inactive_lines"] = (df.uniqsubs - df.actvsubs).clip(lower=0)
print(rate_table(df, df.inactive_lines.clip(upper=3).rename("inactive_lines")).round(4).to_string())

print("\n4. HETEROGENEITY OF THE CONTRACT-EXPIRY CLIFF (churn at 10-12m minus 6-9m, by segment)")
rows = []
for c in ["area", "cr_letter", "asl_flag", "prizm_social_one", "hnd_webcap", "refurb_new", "new_cell", "dualband", "creditcd"]:
    for lvl, g in df.groupby(df[c].fillna("NA")):
        e, cl = g[g.early], g[g.cliff]
        if len(e) >= 200 and len(cl) >= 200:
            rows.append({"segment": c, "level": lvl, "n_early": len(e), "churn_6_9": e.churn.mean(),
                         "n_cliff": len(cl), "churn_10_12": cl.churn.mean(), "cliff_pp": (cl.churn.mean() - e.churn.mean()) * 100})
H = pd.DataFrame(rows).sort_values("cliff_pp", ascending=False)
save_table(H.round(4), "02f_cliff_heterogeneity", index=False)
print(H.round(3).to_string(index=False))

print("\n5. CLIFF x price paid for handset (subsidy proxy) & plan price")
df["price_band"] = pd.cut(df.hnd_price, [0, 30, 80, 130, 500])
t = df[df.months <= 12].groupby(["price_band", "cliff"], observed=True)["churn"].agg(["size", "mean"]).unstack()
print(t.round(4).to_string())
save_table(t.round(4), "02f_cliff_by_hnd_price")
df["mrc_band"] = pd.cut(df.totmrc_Mean, [-100, 30, 45, 60, 1000])
t = df[df.months <= 12].groupby(["mrc_band", "cliff"], observed=True)["churn"].agg(["size", "mean"]).unstack()
print(t.round(4).to_string())

print("\n6. CLIFF customers: who stays? (within 10-12m, behavioural contrast stay vs churn)")
cl = df[df.cliff]
cols = ["rev_Mean", "mou_Mean", "change_mou", "eqpdays", "hnd_price", "custcare_Mean", "ovrrev_Mean", "totmrc_Mean", "drop_blk_Mean", "months"]
cmp = cl.groupby("churn")[cols].median().T
cmp["smd"] = (cl[cl.churn == 1][cols].mean() - cl[cl.churn == 0][cols].mean()) / cl[cols].std()
print(cmp.round(3).to_string())
save_table(cmp.round(4), "02f_cliff_stay_vs_churn")
print("eqpdays<120 (recent upgrade) inside cliff:", rate_table(cl, cl.eqpdays < 120).round(4).to_dict())

# Figure: cliff heterogeneity by credit letter + asl
sel = H[H.segment.isin(["cr_letter", "asl_flag", "refurb_new", "hnd_webcap"])].sort_values("cliff_pp")
fig, ax = plt.subplots(figsize=(7.5, 4.6))
lab = sel.segment + "=" + sel.level.astype(str)
ax.hlines(range(len(sel)), sel.churn_6_9, sel.churn_10_12, color="#c3c2b7", lw=2)
ax.scatter(sel.churn_6_9, range(len(sel)), color=C_STAY, s=36, zorder=3, label="tenure 6-9 m")
ax.scatter(sel.churn_10_12, range(len(sel)), color=C_CHURN, s=36, zorder=3, label="tenure 10-12 m")
ax.set_yticks(range(len(sel))); ax.set_yticklabels(lab)
ax.set_xlabel("Churn rate"); ax.legend(loc="lower right")
ax.set_title("Contract-expiry jump appears in every segment")
savefig(fig, "02f_cliff_heterogeneity")
