"""Phase 1 — Exhaustive data-engineering audit.

Outputs (eda_outputs/tables/):
  01_schema_client.csv, 01_schema_record.csv     dtype / missing / unique / memory per column
  01_numeric_profile.csv                         quantiles, skew, zero-share, negative-share, IQR outliers
  01_categorical_profile.csv                     cardinality, top levels, churn rate per level
  01_missing_blocks.csv                          columns that go missing together (identical NaN masks)
  01_consistency_checks.csv                      cross-column arithmetic identities
  01_leakage_screen.csv                          univariate AUC of every feature vs churn
  01_tutorial_baseline.json                      framing extracted from tutorial.ipynb
"""
import json
import re

import nbformat
import numpy as np
import pandas as pd
from scipy import stats

from common import ROOT, OUT, auc_1d, load_raw, save_table

client, record = load_raw()
print("=" * 70, "\nA. SHAPES / MEMORY")
for name, d in [("Client", client), ("Record", record)]:
    mem = d.memory_usage(deep=True).sum() / 1e6
    print(f"{name}: shape={d.shape}  deep memory={mem:.1f} MB  dtypes={d.dtypes.astype(str).value_counts().to_dict()}")

common_cols = set(client.columns) & set(record.columns)
print("Columns shared by both files:", sorted(common_cols))

# --- schema tables
for name, d in [("client", client), ("record", record)]:
    sch = pd.DataFrame({
        "dtype": d.dtypes.astype(str),
        "n_missing": d.isna().sum(),
        "pct_missing": (d.isna().mean() * 100).round(3),
        "n_unique": d.nunique(dropna=True),
        "mem_MB": (d.memory_usage(deep=True, index=False) / 1e6).round(3),
    })
    save_table(sch, f"01_schema_{name}")

print("=" * 70, "\nB. KEYS & JOIN")
for name, d in [("Client", client), ("Record", record)]:
    k = d["Customer_ID"]
    print(f"{name}: Customer_ID dtype={k.dtype} unique={k.is_unique} n_null={k.isna().sum()} "
          f"min={k.min()} max={k.max()} span={k.max()-k.min()+1} contiguous={k.max()-k.min()+1==len(k)} "
          f"monotonic_inc={k.is_monotonic_increasing}")
ck, rk = set(client.Customer_ID), set(record.Customer_ID)
print(f"IDs in Client not in Record: {len(ck - rk)};  in Record not in Client: {len(rk - ck)};  intersection: {len(ck & rk)}")
print("Row-order identical between files:", (client.Customer_ID.values == record.Customer_ID.values).all())
df = record.merge(client, on="Customer_ID", how="inner", validate="one_to_one")
print("Merged shape (validate=1:1 passed):", df.shape)

# ID ordering vs churn (leakage through file order / ID)
y = df["churn"]
print(f"AUC(Customer_ID -> churn) = {auc_1d(df.Customer_ID, y):.4f}")
dec = pd.qcut(df.Customer_ID, 10, labels=False)
print("Churn rate by Customer_ID decile:", df.groupby(dec)["churn"].mean().round(4).tolist())

print("=" * 70, "\nC. MISSINGNESS")
miss = df.isna().mean().sort_values(ascending=False)
miss = miss[miss > 0]
print(f"Columns with any missing: {len(miss)} / {df.shape[1]}")
print((miss * 100).round(3).to_string())
print(f"Rows with >=1 missing: {df.isna().any(axis=1).mean()*100:.2f}%   complete rows: {(~df.isna().any(axis=1)).sum()}")

# Missing blocks: columns sharing an identical NaN mask
masks = {}
for c in miss.index:
    key = hash(df[c].isna().values.tobytes())
    masks.setdefault(key, []).append(c)
blocks = [(len(v), df[v[0]].isna().sum(), v) for v in masks.values() if len(v) > 1]
blocks.sort(key=lambda t: -t[1])
rows = []
for n, nmiss, cols in blocks:
    sub = df[cols[0]].isna()
    rows.append({"n_cols": n, "n_rows_missing": nmiss, "churn_if_missing": y[sub].mean(),
                 "churn_if_present": y[~sub].mean(), "cols": ";".join(cols)})
mb = pd.DataFrame(rows)
save_table(mb, "01_missing_blocks", index=False)
print("\nIdentical-NaN-mask blocks:")
print(mb.to_string(index=False, max_colwidth=120))

print("=" * 70, "\nD. DUPLICATES")
print("Exact duplicate rows in Client (excl ID):", client.drop(columns="Customer_ID").duplicated().sum())
print("Exact duplicate rows in Record (excl ID):", record.drop(columns="Customer_ID").duplicated().sum())
print("Exact duplicate rows in merged (excl ID):", df.drop(columns="Customer_ID").duplicated().sum())
print("Duplicate rows in merged excl ID & churn:", df.drop(columns=["Customer_ID", "churn"]).duplicated().sum())
dd = df.drop(columns=["Customer_ID", "churn"]).duplicated(keep=False)
if dd.sum():
    grp = df[dd].groupby(list(df.columns.drop(["Customer_ID", "churn"])), dropna=False)["churn"].agg(["size", "nunique"])
    print(f"  duplicate groups: {len(grp)}  groups with conflicting churn labels: {(grp['nunique']>1).sum()}")

# Near-duplicate columns (|spearman|>=0.97)
num = df.select_dtypes("number").drop(columns=["Customer_ID", "churn"])
corr = num.sample(30000, random_state=42).corr(method="spearman")
pairs = []
cols = corr.columns
for i in range(len(cols)):
    for j in range(i + 1, len(cols)):
        v = corr.iat[i, j]
        if abs(v) >= 0.95:
            pairs.append((cols[i], cols[j], round(v, 4)))
pairs.sort(key=lambda t: -abs(t[2]))
nd = pd.DataFrame(pairs, columns=["a", "b", "spearman"])
save_table(nd, "01_near_duplicate_pairs", index=False)
print(f"\nNear-duplicate numeric pairs |spearman|>=0.95 (30k sample): {len(nd)}")
print(nd.head(40).to_string(index=False))

print("=" * 70, "\nE. NUMERIC PROFILE")
rows = []
for c in num.columns:
    s = df[c].dropna()
    q = s.quantile([0, .01, .05, .25, .5, .75, .95, .99, 1]).values
    iqr = q[5] - q[3]
    rows.append({
        "col": c, "n": len(s), "mean": s.mean(), "std": s.std(), "min": q[0], "p01": q[1], "p05": q[2],
        "p25": q[3], "median": q[4], "p75": q[5], "p95": q[6], "p99": q[7], "max": q[8],
        "skew": stats.skew(s), "pct_zero": (s == 0).mean() * 100, "pct_negative": (s < 0).mean() * 100,
        "pct_iqr_outlier": ((s < q[3] - 3 * iqr) | (s > q[5] + 3 * iqr)).mean() * 100,
        "max_over_p99": q[8] / q[7] if q[7] else np.nan, "is_integer_valued": bool((s % 1 == 0).all()),
    })
npf = pd.DataFrame(rows).set_index("col")
save_table(npf.round(4), "01_numeric_profile")
print("Most zero-inflated (pct_zero):")
print(npf["pct_zero"].sort_values(ascending=False).head(20).round(2).to_string())
print("\nColumns with negative values (pct):")
print(npf.loc[npf.pct_negative > 0, ["pct_negative", "min"]].sort_values("pct_negative", ascending=False).round(3).to_string())
print("\nMost skewed:")
print(npf["skew"].sort_values(ascending=False).head(15).round(1).to_string())
print("\nExtreme tails (max / p99 > 5):")
print(npf.loc[npf.max_over_p99 > 5, ["p99", "max", "max_over_p99"]].round(2).sort_values("max_over_p99", ascending=False).to_string())
print("\nNumeric columns that are integer-valued (likely counts/codes):", npf.index[npf.is_integer_valued].tolist())

print("=" * 70, "\nF. CATEGORICAL PROFILE")
cat_cols = df.select_dtypes(exclude="number").columns.tolist()
print("Non-numeric columns:", cat_cols)
rows = []
for c in cat_cols:
    vc = df[c].value_counts(dropna=False)
    cr = df.groupby(df[c].fillna("<NA>"))["churn"].agg(["size", "mean"]).sort_values("size", ascending=False)
    for lvl, r in cr.iterrows():
        rows.append({"col": c, "level": lvl, "n": int(r["size"]), "share": r["size"] / len(df), "churn_rate": r["mean"]})
    print(f"{c}: nunique={df[c].nunique()} NA={df[c].isna().sum()}  top: "
          + ", ".join(f"{k}={v}" for k, v in vc.head(6).items()))
cpf = pd.DataFrame(rows)
save_table(cpf.round(5), "01_categorical_profile", index=False)

print("=" * 70, "\nG. CONSISTENCY CHECKS (arithmetic identities)")
def chk(name, a, b, tol=0.02):
    m = a.notna() & b.notna()
    rel = (a[m] - b[m]).abs() / b[m].abs().clip(lower=1)
    return {"check": name, "n": int(m.sum()), "pct_match_2pct": (rel <= tol).mean() * 100,
            "median_abs_diff": (a[m] - b[m]).abs().median(), "corr": np.corrcoef(a[m], b[m])[0, 1]}
checks = [
    chk("drop_blk == drop_vce+drop_dat+blck_vce+blck_dat", df.drop_blk_Mean, df.drop_vce_Mean + df.drop_dat_Mean + df.blck_vce_Mean + df.blck_dat_Mean),
    chk("attempt == plcd_vce+plcd_dat", df.attempt_Mean, df.plcd_vce_Mean + df.plcd_dat_Mean),
    chk("complete == comp_vce+comp_dat", df.complete_Mean, df.comp_vce_Mean + df.comp_dat_Mean),
    chk("ovrrev == vceovr+datovr", df.ovrrev_Mean, df.vceovr_Mean + df.datovr_Mean),
    chk("totrev ≈ avgrev*months", df.totrev, df.avgrev * df.months),
    chk("totmou ≈ avgmou*months", df.totmou, df.avgmou * df.months),
    chk("adjrev ≈ totrev", df.adjrev, df.totrev),
    chk("adjmou ≈ totmou", df.adjmou, df.totmou),
    chk("adjqty ≈ totcalls", df.adjqty, df.totcalls),
    chk("avgrev ≈ adjrev/months", df.avgrev, df.adjrev / df.months),
    chk("avgmou ≈ adjmou/months", df.avgmou, df.adjmou / df.months),
    chk("avg3mou ≈ mou_Mean", df.avg3mou, df.mou_Mean),
    chk("avg3rev ≈ rev_Mean", df.avg3rev, df.rev_Mean),
    chk("ccrndmou ≈ cc_mou", df.ccrndmou_Mean, df.cc_mou_Mean),
    chk("peak_vce+opk_vce ≈ attempt", df.peak_vce_Mean + df.opk_vce_Mean, df.attempt_Mean),
    chk("mou_peav+mou_opkv ≈ mou_Mean", df.mou_peav_Mean + df.mou_opkv_Mean, df.mou_Mean),
    chk("rev ≈ totmrc+ovrrev+(roam?)", df.rev_Mean, df.totmrc_Mean + df.ovrrev_Mean),
]
cc = pd.DataFrame(checks)
save_table(cc.round(4), "01_consistency_checks", index=False)
print(cc.round(3).to_string(index=False))

print("\nLogical-range anomalies:")
anoms = {
    "eqpdays < 0": (df.eqpdays < 0).sum(),
    "eqpdays NA": df.eqpdays.isna().sum(),
    "eqpdays/30.4 > months+1 (handset older than account)": (df.eqpdays / 30.4 > df.months + 1).sum(),
    "actvsubs > uniqsubs": (df.actvsubs > df.uniqsubs).sum(),
    "actvsubs == 0": (df.actvsubs == 0).sum(),
    "rev_Mean < 0": (df.rev_Mean < 0).sum(),
    "rev_Mean == 0": (df.rev_Mean == 0).sum(),
    "totmrc_Mean < 0": (df.totmrc_Mean < 0).sum(),
    "mou_Mean == 0": (df.mou_Mean == 0).sum(),
    "hnd_price == 0": (df.hnd_price == 0).sum() if "hnd_price" in df else None,
    "models > phones": (df.models > df.phones).sum(),
    "months < 6 (avg6 windows not fully observed)": (df.months < 6).sum(),
    "change_mou NA": df.change_mou.isna().sum(),
    "avg6mou NA": df.avg6mou.isna().sum(),
    "adults NA": df.adults.isna().sum(),
}
for k, v in anoms.items():
    print(f"  {k}: {v}")

print("=" * 70, "\nH. 'TEMPORAL' STRUCTURE (no calendar date in data)")
date_like = [c for c in df.columns if re.search(r"date|time|dt|day|month|year", c, re.I)]
print("Columns whose name suggests time:", date_like)
print("months:", df.months.describe().round(2).to_dict())
print("eqpdays:", df.eqpdays.describe().round(2).to_dict())
print("Top-10 most common tenure values (months):", df.months.value_counts().head(10).to_dict())

print("=" * 70, "\nI. LEAKAGE SCREEN (univariate AUC, 5-fold OOF target encoding for categoricals)")
from sklearn.model_selection import StratifiedKFold
rows = []
for c in num.columns:
    a = auc_1d(df[c], y)
    rows.append({"col": c, "type": "num", "auc": a, "auc_sym": max(a, 1 - a) if pd.notna(a) else np.nan,
                 "pct_missing": df[c].isna().mean() * 100})
skf = StratifiedKFold(5, shuffle=True, random_state=42)
for c in cat_cols:
    x = df[c].fillna("<NA>").astype(str)
    oof = np.zeros(len(df))
    for tr, te in skf.split(df, y):
        m = y.iloc[tr].groupby(x.iloc[tr]).mean()
        oof[te] = x.iloc[te].map(m).fillna(y.iloc[tr].mean()).values
    a = auc_1d(pd.Series(oof), y)
    rows.append({"col": c, "type": "cat", "auc": a, "auc_sym": max(a, 1 - a), "pct_missing": df[c].isna().mean() * 100})
lk = pd.DataFrame(rows).sort_values("auc_sym", ascending=False)
save_table(lk.round(4), "01_leakage_screen", index=False)
print(lk.head(25).round(4).to_string(index=False))
print("Any feature with symmetric AUC > 0.70 (suspicious):", lk.loc[lk.auc_sym > 0.70, "col"].tolist())

print("=" * 70, "\nJ. TUTORIAL BASELINE EXTRACTION")
nb = nbformat.read(ROOT / "tutorial.ipynb", as_version=4)
code = "\n".join(c.source for c in nb.cells if c.cell_type == "code")
outs = []
for c in nb.cells:
    if c.cell_type == "code":
        for o in c.get("outputs", []):
            if o.output_type == "stream":
                outs.append(o.text)
outtxt = "\n".join(outs)
baseline = {
    "n_cells": len(nb.cells),
    "target": "churn (left 31-60 days after observation date)",
    "join": re.search(r"record\.merge\([^)]*\)", code).group(0),
    "drop_cols": re.findall(r"drop\(columns=\[([^\]]*)\]", code),
    "encoding": "LabelEncoder on astype(str) for object columns (NaN -> 'nan' category)",
    "split": re.search(r"train_test_split\([\s\S]*?\)", code).group(0).replace("\n", " "),
    "model": re.search(r"XGBClassifier\([\s\S]*?\)", code).group(0).replace("\n", " "),
    "metrics_imported": re.search(r"from sklearn\.metrics import ([^\n]*)", code).group(1),
    "reported_accuracy": re.search(r"Accuracy: ([0-9.]+)", outtxt).group(1),
    "reported_class_balance": re.findall(r"churn\n0\s+(\d+)\n1\s+(\d+)", outtxt),
    "reported_eqpdays_means": re.findall(r"Mean equipment age \((\w+)\):\s+([0-9.]+)", outtxt),
    "importance": "plot_importance(importance_type='gain', top 15)",
}
(OUT / "tables" / "01_tutorial_baseline.json").write_text(json.dumps(baseline, indent=2))
print(json.dumps(baseline, indent=2))
# reproduce tutorial numbers from raw data
print("Reproduced class balance:", y.value_counts().to_dict(), " churn rate:", round(y.mean(), 5))
print("Reproduced eqpdays means stayed/churned:", df.groupby("churn").eqpdays.mean().round(1).to_dict())
