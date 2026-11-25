"""Sprint 1-1 / T5 — Time Block 3 fits on this machine to decide laptop vs uni machine.

Times (median of 3 repeats) on the tutorial 70/30 stratified split, tutorial preprocessing:
  - tutorial XGBoost (n_estimators=300, lr=0.05, max_depth=6)   <- the fit the sprint asks for
  - LightGBM (n_estimators=300, lr=0.05)                        <- Block 3 alternative
  - LogisticRegression (median-impute + scale, max_iter=1000)   <- Block 3 alternative
  - one XGBoost predict_proba on the 30% test set               <- unit cost of permutation importance
Estimate: 15 CV fits x 3 models + 1 ID-ordered fit per model, plus permutation importance (5 repeats x n_features).
"""
import os
import time

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBClassifier

from common import SEED, load_merged

df = load_merged().drop(columns=["Customer_ID"])
for c in df.select_dtypes(exclude="number").columns:
    df[c] = LabelEncoder().fit_transform(df[c].astype(str))
X, y = df.drop(columns="churn"), df.churn
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=SEED, stratify=y)
print(f"cores visible: {os.cpu_count()} | X_train {X_tr.shape} | X_test {X_te.shape}")

models = {
    "xgboost_tutorial": lambda: XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=6,
                                              eval_metric="logloss", random_state=SEED),
    "lightgbm": lambda: LGBMClassifier(n_estimators=300, learning_rate=0.05, random_state=SEED, verbose=-1),
    "logreg": lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                    LogisticRegression(max_iter=1000)),
}
fit_s = {}
for name, make in models.items():
    ts = []
    for _ in range(3):
        m = make()
        t0 = time.perf_counter(); m.fit(X_tr, y_tr); ts.append(time.perf_counter() - t0)
    fit_s[name] = float(np.median(ts))
    print(f"{name:18s} fit seconds (3 runs): {', '.join(f'{t:.2f}' for t in ts)}  -> median {fit_s[name]:.2f}")
    if name == "xgboost_tutorial":
        xgb = m

ps = []
for _ in range(3):
    t0 = time.perf_counter(); xgb.predict_proba(X_te); ps.append(time.perf_counter() - t0)
pred_s = float(np.median(ps))
print(f"xgboost predict_proba on test set: median {pred_s:.3f} s")

n_cv = 15
fits_total = sum(fit_s.values()) * (n_cv + 1)          # 15 CV fits + 1 ID-ordered fit, per model
n_feat_block3 = X.shape[1] + 23                         # 98 baseline + 23 engineered features (findings §3.8)
perm = pred_s * 5 * n_feat_block3 * len(models)         # 5 repeats x features x 3 models (upper-ish bound)
print("\nESTIMATE FOR BLOCK 3")
print(f"  fits: (sum of medians {sum(fit_s.values()):.2f} s) x {n_cv + 1} = {fits_total:.0f} s = {fits_total/60:.1f} min")
print(f"  permutation importance: {pred_s:.3f} s x 5 repeats x {n_feat_block3} features x {len(models)} models "
      f"= {perm:.0f} s = {perm/60:.1f} min (XGBoost predict time used as proxy for all 3 models)")
total_min = (fits_total + perm) / 60
print(f"  TOTAL ≈ {total_min:.1f} min  -> recommendation: {'LAPTOP (<15 min)' if total_min < 15 else 'UNI MACHINE (>15 min)'}")
