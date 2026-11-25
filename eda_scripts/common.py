"""Shared helpers for the EDA scripts: loading, merging, plot style, small stats utils.

All scripts are run from the project root:  .venv/bin/python eda_scripts/<script>.py
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "telecom"
OUT = ROOT / "eda_outputs"
OUT.mkdir(exist_ok=True)
(OUT / "tables").mkdir(exist_ok=True)
(OUT / "figures").mkdir(exist_ok=True)

SEED = 42
pd.set_option("display.max_columns", 120)
pd.set_option("display.width", 200)

# Palette (dataviz skill reference palette, light mode)
C_STAY = "#2a78d6"   # slot 1 blue
C_CHURN = "#eb6834"  # slot 2 orange
C_3 = "#1baf7a"      # slot 3 aqua
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e4e3df"
SURFACE = "#fcfcfb"


def load_raw():
    client = pd.read_csv(DATA / "Client.csv")
    record = pd.read_csv(DATA / "Record.csv")
    return client, record


def load_merged() -> pd.DataFrame:
    client, record = load_raw()
    return record.merge(client, on="Customer_ID", how="inner")


def save_table(df: pd.DataFrame, name: str, index=True):
    p = OUT / "tables" / f"{name}.csv"
    df.to_csv(p, index=index)
    return p


def setup_plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.titlecolor": INK,
        "axes.titlesize": 12, "axes.labelsize": 10, "xtick.color": INK2, "ytick.color": INK2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "font.size": 9, "lines.linewidth": 2,
        "savefig.dpi": 130, "savefig.bbox": "tight",
    })
    return plt


def savefig(fig, name):
    p = OUT / "figures" / f"{name}.png"
    fig.savefig(p)
    import matplotlib.pyplot as plt
    plt.close(fig)
    return p


def auc_1d(x: pd.Series, y: pd.Series) -> float:
    """Univariate ROC-AUC of a raw feature (NaN rows dropped). Symmetric version reported separately."""
    from sklearn.metrics import roc_auc_score
    m = x.notna() & np.isfinite(x.astype(float))
    if m.sum() < 100 or x[m].nunique() < 2:
        return np.nan
    return roc_auc_score(y[m], x[m])


def rate_table(df, by, target="churn", min_n=0):
    g = df.groupby(by, observed=True, dropna=False)[target].agg(n="size", churn_rate="mean")
    g["share"] = g["n"] / g["n"].sum()
    return g[g["n"] >= min_n]


def wilson_ci(k, n, z=1.96):
    p = k / n
    d = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / d
    return c - h, c + h


def cohen_h(p1, p2):
    return 2 * np.arcsin(np.sqrt(p1)) - 2 * np.arcsin(np.sqrt(p2))
