"""Phase 3g — LIGHT diagnostic (not model development): reproduce the tutorial baseline and measure
how much each hypothesis' engineered features add, on ONE fixed split. Used only to rank hypotheses.

Also: (a) leakage check of Customer_ID, (b) pseudo-temporal (ID-ordered) split shift, (c) AUC by tenure band.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

from common import SEED, load_merged, save_table

df = load_merged()
y = df.churn.values


def tutorial_encode(d):
    d = d.copy()
    for c in d.select_dtypes(exclude="number").columns:
        d[c] = LabelEncoder().fit_transform(d[c].astype(str))
    return d


def lift_at(y_true, p, k=0.1):
    idx = np.argsort(-p)[: int(len(p) * k)]
    return y_true[idx].mean() / y_true.mean()


def fit_eval(X, name, tr, te, n_est=300):
    m = XGBClassifier(n_estimators=n_est, learning_rate=0.05, max_depth=6, eval_metric="logloss",
                      random_state=SEED, n_jobs=-1, tree_method="hist")
    m.fit(X.iloc[tr], y[tr])
    p = m.predict_proba(X.iloc[te])[:, 1]
    pr, rc, f1, _ = precision_recall_fscore_support(y[te], p > 0.5, average="binary")
    r = {"model": name, "n_features": X.shape[1], "accuracy": accuracy_score(y[te], p > 0.5),
         "auc": roc_auc_score(y[te], p), "precision": pr, "recall": rc, "f1": f1,
         "lift@10%": lift_at(y[te], p, 0.1), "lift@20%": lift_at(y[te], p, 0.2)}
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    return r, m, p


idx = np.arange(len(df))
tr, te = train_test_split(idx, test_size=0.3, random_state=SEED, stratify=y)

# ---------- engineered features, grouped by hypothesis
F = pd.DataFrame(index=df.index)
# H-contract
F["contract_cliff_10_12"] = df.months.between(10, 12).astype(int)
F["months_mod12"] = df.months % 12
F["months_to_12"] = (12 - df.months).clip(lower=-1)
# H-MNAR / silent
F["miss_change"] = df.change_mou.isna().astype(int)
F["miss_rev_block"] = df.rev_Mean.isna().astype(int)
F["miss_webcap"] = df.hnd_webcap.isna().astype(int)
F["silent_now"] = (df.mou_Mean.fillna(0) == 0).astype(int)
F["n_demo_missing"] = df[["numbcars", "dwllsize", "HHstatin", "ownrent", "dwlltype", "lor", "income", "adults", "infobase"]].isna().sum(axis=1)
# H-velocity
F["mou_rel_chg"] = df.change_mou / (df.avg3mou + 10)
F["r_mou_3vL"] = (df.avg3mou + 1) / (df.avgmou + 1)
F["r_mou_3v6"] = (df.avg3mou + 1) / (df.avg6mou + 1)
F["r_qty_3vL"] = (df.avg3qty + 1) / (df.avgqty + 1)
F["r_rev_3vL"] = (df.avg3rev + 1) / (df.avgrev + 1)
# H-quality rates
att = df.attempt_Mean.where(df.attempt_Mean > 0)
F["dropblk_rate"] = df.drop_blk_Mean / att
F["drop_rate"] = df.drop_vce_Mean / df.plcd_vce_Mean.where(df.plcd_vce_Mean > 0)
F["care_per_call"] = df.custcare_Mean / att
# H-plan fit
F["rev_per_min"] = df.rev_Mean / (df.mou_Mean + 1)
F["ovr_share"] = df.ovrrev_Mean / df.rev_Mean.where(df.rev_Mean > 0)
# H-equipment
F["eqp_frac_tenure"] = (df.eqpdays / 30.4) / df.months
F["eqp_x_long_tenure"] = df.eqpdays * (df.months >= 24)
# H-household
F["inactive_lines"] = (df.uniqsubs - df.actvsubs).clip(lower=0)
groups = {
    "contract": ["contract_cliff_10_12", "months_mod12", "months_to_12"],
    "mnar_silent": ["miss_change", "miss_rev_block", "miss_webcap", "silent_now", "n_demo_missing"],
    "velocity": ["mou_rel_chg", "r_mou_3vL", "r_mou_3v6", "r_qty_3vL", "r_rev_3vL"],
    "quality_rates": ["dropblk_rate", "drop_rate", "care_per_call"],
    "plan_fit": ["rev_per_min", "ovr_share"],
    "equipment": ["eqp_frac_tenure", "eqp_x_long_tenure"],
    "household": ["inactive_lines"],
}

base = tutorial_encode(df.drop(columns=["Customer_ID", "churn"]))
results = []
print("=" * 70, "\n1. TUTORIAL BASELINE (exact settings)")
r, m0, p0 = fit_eval(base, "tutorial_baseline", tr, te); results.append(r)
imp = pd.Series(m0.get_booster().get_score(importance_type="gain")).sort_values(ascending=False)
save_table(imp.round(3).to_frame("gain"), "02g_baseline_gain_importance")
print("Top-15 gain importance:\n", imp.head(15).round(2).to_string())

print("\n2. LEAKAGE: + Customer_ID")
r, _, _ = fit_eval(pd.concat([base, df[["Customer_ID"]]], axis=1), "baseline+Customer_ID", tr, te); results.append(r)

print("\n3. TENURE-ONLY & small models")
r, _, _ = fit_eval(df[["months"]], "months_only", tr, te); results.append(r)
r, _, _ = fit_eval(df[["months", "eqpdays"]], "months+eqpdays", tr, te); results.append(r)

print("\n4. ADD EACH HYPOTHESIS FEATURE GROUP to baseline")
for g, cols in groups.items():
    r, _, _ = fit_eval(pd.concat([base, F[cols]], axis=1), f"baseline+{g}", tr, te); results.append(r)
r, mall, pall = fit_eval(pd.concat([base, F], axis=1), "baseline+ALL_engineered", tr, te); results.append(r)
imp2 = pd.Series(mall.get_booster().get_score(importance_type="gain")).sort_values(ascending=False)
save_table(imp2.round(3).to_frame("gain"), "02g_all_features_gain_importance")
print("Top-20 gain importance with engineered features:\n", imp2.head(20).round(2).to_string())

print("\n5. DROP-GROUP ABLATION from full model")
full = pd.concat([base, F], axis=1)
for g, cols in [("drop_months+contract", ["months"] + groups["contract"]),
                ("drop_eqpdays+equipment", ["eqpdays"] + groups["equipment"]),
                ("drop_velocity(change_*,avg*)", ["change_mou", "change_rev", "avg3mou", "avg6mou", "avgmou"] + groups["velocity"])]:
    r, _, _ = fit_eval(full.drop(columns=cols), f"full-{g}", tr, te); results.append(r)

R = pd.DataFrame(results)
save_table(R.round(4), "02g_signal_check_results", index=False)

print("\n6. AUC BY TENURE BAND (full model, test set)")
te_df = df.iloc[te].assign(p=pall)
rows = []
for b, g in te_df.groupby(pd.cut(te_df.months, [5, 10, 12, 24, 61]), observed=True):
    rows.append({"tenure": str(b), "n": len(g), "churn": g.churn.mean(), "auc": roc_auc_score(g.churn, g.p)})
T = pd.DataFrame(rows); print(T.round(4).to_string(index=False))
save_table(T.round(4), "02g_auc_by_tenure_band", index=False)

print("\n7. PSEUDO-TEMPORAL SPLIT (train on lowest 70% Customer_ID, test on top 30%) vs random")
order = np.argsort(df.Customer_ID.values)
cut = int(0.7 * len(df))
tr2, te2 = order[:cut], order[cut:]
print("train churn %.4f  test churn %.4f" % (y[tr2].mean(), y[te2].mean()))
r, _, _ = fit_eval(full, "full_ID_ordered_split", tr2, te2); results.append(r)
R = pd.DataFrame(results)
save_table(R.round(4), "02g_signal_check_results", index=False)
