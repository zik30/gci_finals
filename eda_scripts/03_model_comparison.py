"""Block 3 — Final model comparison (Sprint 1-2, Part B). random_state=42 everywhere; no tuning sweeps.

Models
  1. xgboost_tutorial : tutorial preprocessing (LabelEncoder on astype(str)) + exact tutorial params. Baseline.
  2. lightgbm         : baseline + engineered features (features.py); Customer_ID dropped, near-duplicates pruned,
                        missing-indicator flags; categoricals as native LightGBM categories.
  3. logreg           : same features as LightGBM; winsorised (p1/p99, fitted per fold) + signed log1p numerics,
                        median-imputed with indicators, standardised; one-hot categoricals with a NaN level;
                        crclscod reduced to its letter. H1–H4 flags pass through as raw 0/1.
Validation
  - Repeated stratified 5-fold CV x 3 repeats (15 folds): mean ± SD.
  - ID-ordered split: train on lowest 70% Customer_ID, test on top 30%.
  - Out-of-fold scores (CV repeat 1) for every customer and model -> 03_oof_scores.parquet.
Outputs: see eda_outputs/tables/03_* and eda_outputs/figures/03_*.
"""
import time
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from common import C_3, C_CHURN, C_STAY, INK2, OUT, SEED, load_merged, save_table, savefig, setup_plot
from features import H_FLAGS, engineer, feature_group

warnings.filterwarnings("ignore", category=UserWarning)
T0 = time.perf_counter()
BANDS = ["6-9", "10-12", "13-24", "25+"]
MODELS = ["xgboost_tutorial", "lightgbm", "logreg"]


# ----------------------------------------------------------------------------- data
df = load_merged()
E = engineer(df)
y = E.churn.to_numpy()
ids = E.Customer_ID.to_numpy()
band = pd.cut(E.months, [5, 9, 12, 24, 10_000], labels=BANDS).astype(str).to_numpy()
months_arr = E.months.to_numpy()
# Exact-month windows: the 10-12 band mixes month 10 (40% churn) with the cliff months 11-12 (62-65%), so
# within-band AUC there partly reflects tenure itself. These windows isolate the cliff months.
MONTH_WINDOWS = {"month 10": (10, 10), "month 11": (11, 11), "month 12": (12, 12), "months 11-12": (11, 12)}

# 1) tutorial matrix
Xb = df.drop(columns=["Customer_ID", "churn"]).copy()
for c in Xb.select_dtypes(exclude="number").columns:
    Xb[c] = LabelEncoder().fit_transform(Xb[c].astype(str))

# 2) LightGBM matrix
XL = E.drop(columns=["Customer_ID", "churn"]).copy()
CAT_L = XL.select_dtypes(exclude="number").columns.tolist()
for c in CAT_L:
    XL[c] = XL[c].astype("category")

# 3) Logistic-regression matrix (same features, crclscod -> letter only)
XR = E.drop(columns=["Customer_ID", "churn", "crclscod"]).copy()
CAT_R = XR.select_dtypes(exclude="number").columns.tolist()
for c in CAT_R:
    XR[c] = XR[c].astype(object).where(XR[c].notna(), "NA").astype(str)
NUM_R = [c for c in XR.columns if c not in CAT_R and c not in H_FLAGS]
print(f"features: tutorial {Xb.shape[1]} | lightgbm {XL.shape[1]} ({len(CAT_L)} categorical) | "
      f"logreg {XR.shape[1]} ({len(NUM_R)} numeric, {len(CAT_R)} categorical, {len(H_FLAGS)} raw flags)")


class WinsorSignedLog(BaseEstimator, TransformerMixin):
    """Clip each column to its fitted [p1, p99], then signed log1p. NaN passes through."""

    def __init__(self, q=0.01):
        self.q = q

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lo_ = np.nanquantile(X, self.q, axis=0)
        self.hi_ = np.nanquantile(X, 1 - self.q, axis=0)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        X = np.clip(np.asarray(X, dtype=float), self.lo_, self.hi_)
        return np.sign(X) * np.log1p(np.abs(X))

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


def lr_preprocessor(drop_first=False):
    ohe = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=30, sparse_output=False,
                        drop="first" if drop_first else None)
    return ColumnTransformer([
        ("flag", "passthrough", H_FLAGS),  # first, so de-duplication keeps the named flags
        ("num", Pipeline([("w", WinsorSignedLog()), ("imp", SimpleImputer(strategy="median", add_indicator=True)),
                          ("sc", StandardScaler())]), NUM_R),
        ("cat", ohe, CAT_R),
    ], verbose_feature_names_out=False)


def make(name):
    if name == "xgboost_tutorial":
        return XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=6, eval_metric="logloss",
                             random_state=SEED)
    if name == "lightgbm":
        return LGBMClassifier(n_estimators=300, learning_rate=0.05, random_state=SEED, verbose=-1)
    return Pipeline([("pre", lr_preprocessor()), ("clf", LogisticRegression(max_iter=3000, random_state=SEED))])


MATRIX = {"xgboost_tutorial": Xb, "lightgbm": XL, "logreg": XR}


def metrics(yt, p):
    base = yt.mean()
    order = np.argsort(-p, kind="stable")
    yhat = (p >= 0.5).astype(int)
    m = {"auc": roc_auc_score(yt, p), "accuracy": accuracy_score(yt, yhat),
         "precision": precision_score(yt, yhat), "recall": recall_score(yt, yhat), "f1": f1_score(yt, yhat)}
    for k in (0.10, 0.20):
        top = order[: int(round(len(p) * k))]
        m[f"precision@{int(k*100)}%"] = yt[top].mean()
        m[f"lift@{int(k*100)}%"] = yt[top].mean() / base
    return m


def band_aucs(yt, p, bt):
    return {b: (roc_auc_score(yt[bt == b], p[bt == b]), int((bt == b).sum())) for b in BANDS}


def month_aucs(yt, p, mt):
    out = {}
    for w, (a, b) in MONTH_WINDOWS.items():
        m = (mt >= a) & (mt <= b)
        out[w] = (roc_auc_score(yt[m], p[m]), int(m.sum()))
    return out


def fit_predict(name, tr, te):
    X = MATRIX[name]
    mdl = make(name)
    mdl.fit(X.iloc[tr], y[tr])
    return mdl, mdl.predict_proba(X.iloc[te])[:, 1]


# ----------------------------------------------------------------------------- repeated CV
rows, brows, mrows, oof = [], [], [], []
fit_secs = {m: [] for m in MODELS}
rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
for i, (tr, te) in enumerate(rskf.split(XL, y)):
    rep, fold = i // 5, i % 5
    for name in MODELS:
        t = time.perf_counter()
        _, p = fit_predict(name, tr, te)
        fit_secs[name].append(time.perf_counter() - t)
        rows.append({"model": name, "scheme": "cv_5x3", "repeat": rep, "fold": fold, **metrics(y[te], p)})
        for b, (a, n) in band_aucs(y[te], p, band[te]).items():
            brows.append({"model": name, "scheme": "cv_5x3", "repeat": rep, "fold": fold, "band": b, "auc": a, "n": n})
        for w, (a, n) in month_aucs(y[te], p, months_arr[te]).items():
            mrows.append({"model": name, "scheme": "cv_5x3", "window": w, "auc": a, "n": n})
        if rep == 0:
            oof.append(pd.DataFrame({"Customer_ID": ids[te], "model": name, "score": p, "fold": fold}))
    print(f"CV fold {i+1:2d}/15 done  ({time.perf_counter()-T0:.0f}s elapsed)")

# ----------------------------------------------------------------------------- ID-ordered split
order = np.argsort(ids)
cut = int(0.7 * len(ids))
tr_id, te_id = order[:cut], order[cut:]
print(f"ID split: train churn {y[tr_id].mean():.4f} (n={len(tr_id)}), test churn {y[te_id].mean():.4f} (n={len(te_id)})")
id_models, id_scores = {}, {}
for name in MODELS:
    mdl, p = fit_predict(name, tr_id, te_id)
    id_models[name], id_scores[name] = mdl, p
    rows.append({"model": name, "scheme": "id_ordered", "repeat": np.nan, "fold": np.nan, **metrics(y[te_id], p)})
    for b, (a, n) in band_aucs(y[te_id], p, band[te_id]).items():
        brows.append({"model": name, "scheme": "id_ordered", "repeat": np.nan, "fold": np.nan, "band": b, "auc": a, "n": n})
    for w, (a, n) in month_aucs(y[te_id], p, months_arr[te_id]).items():
        mrows.append({"model": name, "scheme": "id_ordered", "window": w, "auc": a, "n": n})

# ----------------------------------------------------------------------------- tables
R = pd.DataFrame(rows)
save_table(R.round(5), "03_model_comparison_folds", index=False)
mcols = ["auc", "accuracy", "precision", "recall", "f1", "lift@10%", "lift@20%", "precision@10%", "precision@20%"]
agg = R.groupby(["model", "scheme"], sort=False)[mcols].agg(["mean", "std"])
agg.columns = [f"{a}_{b}" for a, b in agg.columns]
agg = agg.reset_index()
save_table(agg.round(4), "03_model_comparison", index=False)

B = pd.DataFrame(brows)
bt = B.groupby(["model", "scheme", "band"], sort=False).agg(auc_mean=("auc", "mean"), auc_std=("auc", "std"),
                                                           n_per_fold=("n", "mean")).reset_index()
save_table(bt.round(4), "03_auc_by_tenure", index=False)
MW = pd.DataFrame(mrows).groupby(["model", "scheme", "window"], sort=False).agg(
    auc_mean=("auc", "mean"), auc_std=("auc", "std"), n_per_fold=("n", "mean")).reset_index()
save_table(MW.round(4), "03_auc_by_month", index=False)

O = pd.concat(oof, ignore_index=True)
O.to_parquet(OUT / "tables" / "03_oof_scores.parquet", index=False)
assert O.groupby("model").Customer_ID.nunique().eq(len(ids)).all(), "OOF must cover every customer once per model"

print("\n" + "=" * 70, "\nMODEL COMPARISON (CV = mean ± SD over 15 folds; ID split = single test set)")
show = agg[["model", "scheme"]].copy()
for c in ["auc", "accuracy", "f1", "lift@10%", "lift@20%", "precision@10%", "precision@20%"]:
    show[c] = [f"{m:.4f}" + (f" ± {s:.4f}" if pd.notna(s) else "") for m, s in zip(agg[c + "_mean"], agg[c + "_std"])]
print(show.to_string(index=False))
print("\nprecision / recall (threshold 0.5):")
print(agg[["model", "scheme", "precision_mean", "recall_mean"]].round(4).to_string(index=False))
print("\nAUC BY TENURE BAND:")
print(bt.pivot_table(index=["scheme", "model"], columns="band", values="auc_mean", sort=False)[BANDS].round(4).to_string())
print("CV SD of band AUC:")
print(bt[bt.scheme == "cv_5x3"].pivot_table(index="model", columns="band", values="auc_std", sort=False)[BANDS].round(4).to_string())
print("\nAUC WITHIN EXACT CLIFF MONTHS (isolates the cliff from month 10):")
print(MW.pivot_table(index=["scheme", "model"], columns="window", values="auc_mean", sort=False)[list(MONTH_WINDOWS)].round(4).to_string())
print("mean fit seconds per CV fold:", {k: round(np.mean(v), 2) for k, v in fit_secs.items()})

# ----------------------------------------------------------------------------- permutation importance (best ranker)
idr = agg[agg.scheme == "id_ordered"].set_index("model")
best = idr["lift@10%_mean"].idxmax()
print(f"\nBest ranking model on ID split by lift@10%: {best} "
      f"({', '.join(f'{m}={v:.4f}' for m, v in idr['lift@10%_mean'].items())})")
Xte = MATRIX[best].iloc[te_id]
yte = y[te_id]
mdl = id_models[best]
pi = permutation_importance(mdl, Xte, yte, scoring="roc_auc", n_repeats=5, random_state=SEED, n_jobs=1)
PF = pd.DataFrame({"level": "feature", "name": Xte.columns, "group": [feature_group(c) for c in Xte.columns],
                   "auc_drop_mean": pi.importances_mean, "auc_drop_std": pi.importances_std})
PF = PF.sort_values("auc_drop_mean", ascending=False)

rng = np.random.default_rng(SEED)
base_auc = roc_auc_score(yte, mdl.predict_proba(Xte)[:, 1])
groups = {}
for c in Xte.columns:
    groups.setdefault(feature_group(c), []).append(c)
grows = []
for gname, cols in groups.items():
    drops = []
    for _ in range(5):
        perm = rng.permutation(len(Xte))
        Xp = Xte.copy()
        for c in cols:  # permute the whole group with one shared row permutation
            Xp[c] = pd.Series(Xte[c].iloc[perm].values, index=Xp.index)
        drops.append(base_auc - roc_auc_score(yte, mdl.predict_proba(Xp)[:, 1]))
    grows.append({"level": "group", "name": gname, "group": gname, "n_features": len(cols),
                  "auc_drop_mean": np.mean(drops), "auc_drop_std": np.std(drops)})
PG = pd.DataFrame(grows).sort_values("auc_drop_mean", ascending=False)
PI = pd.concat([PG, PF.head(15)], ignore_index=True).assign(model=best, base_auc=base_auc)
save_table(PI.round(5), "03_permutation_importance", index=False)
print(f"\nGROUPED PERMUTATION IMPORTANCE ({best}, ID test set, base AUC {base_auc:.4f}; joint permutation, 5 repeats):")
print(PG.round(4).to_string(index=False))
print("\nTOP-15 FEATURES:")
print(PF.head(15).round(4).to_string(index=False))

# ----------------------------------------------------------------------------- logistic odds ratios (statsmodels, full data)
pre = lr_preprocessor(drop_first=True)
Z = pre.fit_transform(XR, y)
names = pre.get_feature_names_out()
Zdf = pd.DataFrame(Z, columns=names)
Zdf = Zdf.loc[:, ~Zdf.T.duplicated()]                       # identical columns (e.g. NaN indicator == miss_change)
Zdf = Zdf.loc[:, Zdf.std() > 0]


def greedy_independent(M, tol=1e-8):
    """Keep columns in the given order if each adds rank (residual variance on the kept set > tol).
    Order = intercept, H flags, then the rest, so redundancy is always resolved by dropping a later column."""
    G = M.T @ M
    keep = []
    for j in range(M.shape[1]):
        if not keep:
            keep.append(j)
            continue
        g = G[keep, j]
        resid = G[j, j] - g @ np.linalg.solve(G[np.ix_(keep, keep)], g)
        if resid > tol * G[j, j]:
            keep.append(j)
    return keep


Zc = sm.add_constant(Zdf, has_constant="add")
kept = greedy_independent(Zc.to_numpy())
dropped_rank = [c for j, c in enumerate(Zc.columns) if j not in set(kept)]
Zdf = Zc.iloc[:, kept].drop(columns="const")
assert all(f in Zdf.columns for f in H_FLAGS), f"an H flag was collinear: {set(H_FLAGS) - set(Zdf.columns)}"
print(f"\nLogit design: {Zdf.shape[1]} columns after removing duplicates/constant and {len(dropped_rank)} "
      f"rank-deficient columns {dropped_rank[:8]}")


def flag_or_table(res, spec, adjusted_for):
    ci = res.conf_int()
    out = []
    for f in H_FLAGS:
        out.append({"spec": spec, "term": f, "OR": np.exp(res.params[f]), "ci_lo": np.exp(ci.loc[f, 0]),
                    "ci_hi": np.exp(ci.loc[f, 1]), "p": res.pvalues[f], "n_flagged": int(E[f].sum())})
    c = np.zeros(len(res.params))
    idx = list(res.params.index)
    c[idx.index("old_handset_365")] = 1
    c[idx.index("old_x_long")] = 1  # old handset within tenure >= 24 = main effect + interaction
    tt = res.t_test(c)
    lo, hi = np.exp(tt.conf_int()[0])
    out.append({"spec": spec, "term": "old_handset_365 within tenure>=24 (main + interaction)",
                "OR": float(np.exp(tt.effect[0])), "ci_lo": lo, "ci_hi": hi, "p": float(tt.pvalue),
                "n_flagged": int(E.old_x_long.sum())})
    T = pd.DataFrame(out)
    T["converged"] = bool(res.mle_retvals.get("converged"))
    T["pseudo_r2"] = res.prsquared
    T["adjusted_for"] = adjusted_for
    return T


# (a) EXECUTIVE spec: the H1-H4 flags + log usage + log revenue. Each OR = effect of the flag itself.
D = pd.DataFrame({f: E[f] for f in H_FLAGS})
D["log_mou"] = np.log1p(E.mou_Mean.fillna(0).clip(lower=0))
D["log_rev"] = np.log1p(E.rev_Mean.fillna(0).clip(lower=0))
res_exec = sm.Logit(y, sm.add_constant(D)).fit(method="newton", maxiter=100, disp=0)
# (b) FULL-FEATURES spec: every logistic-regression feature, incl. each flag's continuous source variables
#     (eqpdays, r_mou_3vL, mou_Mean, ...). A flag's OR here = the extra jump at its threshold beyond the smooth
#     trend of its source variables. Diagnostic only; NOT for executive slides. BFGS: Newton stalls on a flat
#     direction among rare one-hot columns (same optimum, checked 2026-11-25).
res_full = sm.Logit(y, sm.add_constant(Zdf)).fit(method="bfgs", maxiter=5000, disp=0)
LO = pd.concat([
    flag_or_table(res_exec, "executive", f"other H flags + log1p(mou_Mean) + log1p(rev_Mean); full data n={len(y)}"),
    flag_or_table(res_full, "full_features_diagnostic",
                  f"all other logistic-regression features ({Zdf.shape[1]} design columns), full data n={len(y)}"),
], ignore_index=True)
save_table(LO.round(5), "03_logit_odds_ratios", index=False)
for spec in ["executive", "full_features_diagnostic"]:
    T = LO[LO.spec == spec]
    print(f"\nH1–H4 FLAG ODDS RATIOS — spec={spec} (converged={T.converged.iloc[0]}, pseudo-R2={T.pseudo_r2.iloc[0]:.4f}):")
    print(T[["term", "OR", "ci_lo", "ci_hi", "p", "n_flagged"]].round(4).to_string(index=False))

# ----------------------------------------------------------------------------- figures
plt = setup_plot()
COL = {"xgboost_tutorial": C_STAY, "lightgbm": C_CHURN, "logreg": C_3}
LAB = {"xgboost_tutorial": "XGBoost (tutorial baseline)", "lightgbm": "LightGBM (+ engineered features)",
       "logreg": "Logistic regression (explainable)"}

fig, ax = plt.subplots(figsize=(9, 5))
ks = np.arange(1, 101)
base = yte.mean()
for name in MODELS:
    o = np.argsort(-id_scores[name], kind="stable")
    lifts = [yte[o[: int(round(len(o) * k / 100))]].mean() / base for k in ks]
    ax.plot(ks, lifts, color=COL[name], lw=2, label=LAB[name])
    l10 = lifts[9]
    ax.scatter([10], [l10], color=COL[name], s=40, zorder=3, edgecolor="white", linewidth=1.5)
ax.axhline(1, color=INK2, lw=1, ls="--", label="Random targeting (lift = 1)")
ax.axvline(10, color="#c3c2b7", lw=1, ls=":")
ax.text(10.8, ax.get_ylim()[1] * 0.98, "top 10%", color=INK2, va="top", fontsize=10)
ax.set_xlabel("Share of customers targeted, ranked by model score (%)", fontsize=12)
ax.set_ylabel("Lift (churn rate in targeted group ÷ average)", fontsize=12)
ax.set_title("The two tree models rank customers alike; logistic regression trails\n(lift by share targeted, ID-ordered test set, n = 30,000)", fontsize=13)
ax.tick_params(labelsize=11)
ax.legend(fontsize=10.5, loc="upper right")
ax.set_xlim(0, 100)
savefig(fig, "03_lift_curves")

cvb = bt[bt.scheme == "cv_5x3"].set_index(["model", "band"])
fig, ax = plt.subplots(figsize=(9, 5))
x = np.arange(len(BANDS))
w = 0.26
ax.axvspan(1 - 0.45, 1 + 0.45, color="#fdf0e9", zorder=0)
for j, name in enumerate(MODELS):
    m_ = [cvb.loc[(name, b), "auc_mean"] for b in BANDS]
    s_ = [cvb.loc[(name, b), "auc_std"] for b in BANDS]
    ax.bar(x + (j - 1) * w, m_, width=w - 0.02, color=COL[name], label=LAB[name], yerr=s_,
           error_kw={"ecolor": INK2, "elinewidth": 1, "capsize": 2}, zorder=2)
ax.text(1, 0.79, "contract-expiry\nwindow", ha="center", va="top", color=INK2, fontsize=10)
ax.set_xticks(x)
ax.set_xticklabels([f"months {b}" for b in BANDS], fontsize=11)
ax.set_ylim(0.5, 0.80)
ax.set_ylabel("AUC (0.5 = coin flip)", fontsize=12)
ax.set_xlabel("Tenure band", fontsize=12)
mw = MW[MW.scheme == "cv_5x3"].set_index(["model", "window"])
note = "Within months 11–12 only:\n" + "\n".join(
    f"{LAB[n].split(' (')[0]}: {mw.loc[(n, 'months 11-12'), 'auc_mean']:.3f}" for n in MODELS)
ax.text(0.015, 0.97, note, transform=ax.transAxes, va="top", ha="left", fontsize=10, color=INK2,
        bbox={"boxstyle": "round,pad=0.4", "fc": "white", "ec": "#c3c2b7"})
ax.set_title("AUC by tenure band (5×3 CV, mean ± SD). The 10–12 band mixes month 10 with\nthe cliff months 11–12; within months 11–12 alone, every model scores lower", fontsize=12.5)
ax.tick_params(labelsize=11)
ax.legend(fontsize=10.5, loc="upper right")
savefig(fig, "03_auc_by_tenure")

print(f"\nTOTAL RUNTIME: {time.perf_counter() - T0:.0f} s")
