"""Independent check of headline claims from the overnight EDA report."""
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

d = sys.argv[1]
client = pd.read_csv(f"{d}/Client.csv")
record = pd.read_csv(f"{d}/Record.csv")
print("client", client.shape, "record", record.shape)
print("dup IDs client/record:", client.Customer_ID.duplicated().sum(), record.Customer_ID.duplicated().sum())
print("ID overlap:", len(set(client.Customer_ID) & set(record.Customer_ID)))
df = record.merge(client, on="Customer_ID", how="inner")
print("merged", df.shape, "churn rate", round(df.churn.mean(), 4))
print("churn column in:", "client" if "churn" in client else "", "record" if "churn" in record else "")
date_like = [c for c in df.columns if any(k in c.lower() for k in ("date", "time", "yr", "year"))]
print("date-like columns:", date_like)

# Claim: best single feature AUC 0.574 = eqpdays
num = df.select_dtypes("number").drop(columns=["churn", "Customer_ID"])
aucs = {}
for c in num:
    m = num[c].notna()
    if m.sum() > 1000 and num[c][m].nunique() > 1:
        a = roc_auc_score(df.churn[m], num[c][m])
        aucs[c] = max(a, 1 - a)
top = pd.Series(aucs).sort_values(ascending=False).head(5)
print("\nTop single-feature AUC (direction-free):\n", top.round(4).to_string())

# Claim: churn 33.8% at months 6-10 vs 63.7% at 11-12 (n=14,062)
b = pd.cut(df.months, [0, 5, 10, 12, 18, 23, 25, 35, 37, 1000],
           labels=["<=5", "6-10", "11-12", "13-18", "19-23", "24-25", "26-35", "36-37", "38+"])
t = df.groupby(b, observed=True).churn.agg(["mean", "size"])
print("\nChurn by tenure band:\n", t.round(4).to_string())
print("\nChurn by month 8-14:\n", df[df.months.between(8, 14)].groupby("months").churn.agg(["mean", "size"]).round(4).to_string())

# Claim: OR 2.22 for months 11-12 controlling usage & revenue
sub = df[df.months.between(6, 12)].dropna(subset=["mou_Mean", "rev_Mean", "eqpdays"]).copy()
sub["cliff"] = sub.months.between(11, 12).astype(int)
X = pd.DataFrame({"cliff": sub.cliff,
                  "log_mou": np.log1p(sub.mou_Mean.clip(lower=0)),
                  "log_rev": np.log1p(sub.rev_Mean.clip(lower=0))})
Xs = X.copy(); Xs[["log_mou", "log_rev"]] = StandardScaler().fit_transform(X[["log_mou", "log_rev"]])
lr = LogisticRegression(C=1e6, max_iter=1000).fit(Xs, sub.churn)
print("\nOR cliff (months 11-12 vs 6-10 | log mou, log rev):", round(np.exp(lr.coef_[0][0]), 3), "n=", len(sub))

# Claim: avg3mou <= 25% of avgmou -> churn 70.5%
r = df.avg3mou / df.avgmou.replace(0, np.nan)
rb = pd.cut(r, [-0.01, 0.25, 0.5, 0.75, 1.0, 1.25, np.inf])
print("\nChurn by avg3mou/avgmou:\n", df.groupby(rb, observed=True).churn.agg(["mean", "size"]).round(4).to_string())

# Claim: change_mou is minutes not percent
print("\nchange_mou describe:\n", df.change_mou.describe().round(2).to_string())
est = df.mou_Mean - df.avg3mou
m = df.change_mou.notna() & est.notna()
print("corr(change_mou, mou_Mean - avg3mou):", round(np.corrcoef(df.change_mou[m], est[m])[0, 1], 4))

# Claim: eqpdays effect absent in first year, +17-19pp at 24m+
df["eq_old"] = df.eqpdays > df.eqpdays.median()
tb = pd.cut(df.months, [0, 12, 23, 1000], labels=["<=12", "13-23", "24+"])
print("\neqpdays median:", df.eqpdays.median())
print(df.pivot_table(index=tb, columns="eq_old", values="churn", aggfunc="mean", observed=True).round(4).to_string())

# Claim: tenure falls across Customer_ID range 48 -> 8
q = pd.qcut(df.Customer_ID, 10, labels=False)
print("\nMean tenure & churn by Customer_ID decile:\n",
      df.groupby(q).agg(months=("months", "mean"), churn=("churn", "mean")).round(2).to_string())

# Claim: 52% of overage revenue from churners
o = df.ovrrev_Mean.fillna(0)
print("\nShare of ovrrev_Mean from churners:", round(o[df.churn == 1].sum() / o.sum(), 4))
import sys, numpy as np, pandas as pd
d=sys.argv[1]
df=pd.read_csv(f"{d}/Record.csv").merge(pd.read_csv(f"{d}/Client.csv"),on="Customer_ID")
y1=df[df.months.between(6,12)].copy()
y1["handset_vs_tenure"]=pd.cut(y1.eqpdays/(y1.months*30.4),[-np.inf,0.8,1.05,np.inf],labels=["newer than account","~same as account","older than account"])
print("Year-1 churn by month x handset-vs-tenure:")
print(y1.pivot_table(index="months",columns="handset_vs_tenure",values="churn",aggfunc=["mean","size"],observed=True).round(3).to_string())
y1["eq_old"]=y1.eqpdays>342
print("\nYear-1 churn by month x eqpdays>342:")
print(y1.pivot_table(index="months",columns="eq_old",values="churn",aggfunc=["mean","size"],observed=True).round(3).to_string())
q=pd.qcut(df.Customer_ID,20,labels=False)
print("\nBy Customer_ID 20-tile:")
print(df.groupby(q).agg(id_min=("Customer_ID","min"),months=("months","mean"),churn=("churn","mean"),n=("churn","size")).round(2).tail(5).to_string())