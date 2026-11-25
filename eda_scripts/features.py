"""Shared feature engineering for Block 3+ (cross-cutting list in docs/hypotheses.md).

All transformations here are row-wise or unsupervised over the whole table (no use of `churn`), so they are
safe to compute before the CV split. Anything that learns from the label (target encoding, winsorisation
quantiles, scaling, imputation) lives inside the model pipelines and is fitted per fold.
"""
import numpy as np
import pandas as pd

NEAR_DUP_DROP = ["adjqty", "adjmou", "plcd_vce_Mean", "ccrndmou_Mean"]  # keep totcalls, totmou, attempt, cc_mou
USELESS_DROP = ["recv_sms_Mean"]  # 99.1% zeros, AUC 0.4995 (findings §3.6)
DEMO_COLS = ["numbcars", "dwllsize", "HHstatin", "ownrent", "dwlltype", "lor", "income", "adults", "infobase"]

# The H1–H4 flags reported as odds ratios. They pass through the logistic model as raw 0/1.
H_FLAGS = ["cliff_10_12", "collapse_3vL", "old_handset_365", "long_tenure_24", "old_x_long", "silent_now", "miss_change"]


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Return the engineered frame (Customer_ID and churn kept for bookkeeping; drop before modelling)."""
    d = df.copy()
    f = {}
    # --- Contract
    f["months_to_12"] = (12 - d.months).clip(lower=-1)
    f["early_6_9"] = d.months.between(6, 9).astype(int)
    f["cliff_10_12"] = d.months.between(10, 12).astype(int)
    f["post_cliff_13_15"] = d.months.between(13, 15).astype(int)
    f["long_tenure_24"] = (d.months >= 24).astype(int)
    # --- Velocity (4-point window ladder: lifetime -> 6m -> 3m -> current)
    f["mou_rel_chg"] = d.change_mou / (d.avg3mou + 10)
    f["r_mou_3vL"] = (d.avg3mou + 1) / (d.avgmou + 1)
    f["r_mou_3v6"] = (d.avg3mou + 1) / (d.avg6mou + 1)
    f["r_mou_curv3"] = (d.mou_Mean + 1) / (d.avg3mou + 1)
    f["r_qty_3vL"] = (d.avg3qty + 1) / (d.avgqty + 1)
    f["r_rev_3vL"] = (d.avg3rev.clip(lower=0) + 1) / (d.avgrev.clip(lower=0) + 1)
    lad = np.log1p(np.column_stack([d.avgmou, d.avg6mou, d.avg3mou, d.mou_Mean]).clip(min=0))
    x = np.array([0.0, 1.0, 2.0, 3.0]) - 1.5
    f["ladder_slope"] = (lad * x).sum(axis=1) / (x ** 2).sum()  # NaN if any rung missing
    f["ladder_curv"] = lad[:, 3] - 2 * lad[:, 2] + lad[:, 1]
    f["collapse_3vL"] = (f["r_mou_3vL"] <= 0.5).astype(int)
    # --- MNAR / silent
    f["miss_change"] = d.change_mou.isna().astype(int)
    f["miss_rev_block"] = d.rev_Mean.isna().astype(int)
    f["miss_webcap"] = d.hnd_webcap.isna().astype(int)
    f["miss_avg6"] = d.avg6mou.isna().astype(int)
    f["miss_demo11"] = d.marital.isna().astype(int)  # identical NaN mask for 11 demographic flags (findings §1.3)
    f["n_demo_missing"] = d[DEMO_COLS].isna().sum(axis=1)
    f["silent_now"] = (d.mou_Mean.fillna(0) == 0).astype(int)
    f["near_silent"] = (d.mou_Mean.fillna(0) < 10).astype(int)
    rec_cols = [c for c in RECORD_FEATURES if c in d.columns]
    f["zero_usage_dup"] = d[rec_cols].duplicated(keep=False).astype(int)
    # --- Equipment
    f["eqp_frac_tenure"] = (d.eqpdays / 30.4) / d.months
    f["phones_per_year"] = d.phones / (d.months / 12)
    f["days_to_365"] = 365 - d.eqpdays
    f["old_handset_365"] = (d.eqpdays > 365).astype(int)
    f["old_x_long"] = f["old_handset_365"] * f["long_tenure_24"]
    f["eqp_x_long_tenure"] = d.eqpdays * f["long_tenure_24"]
    # --- Plan fit
    f["ovr_share"] = (d.ovrrev_Mean / d.rev_Mean.where(d.rev_Mean > 0)).clip(0, 1)
    f["rev_per_min"] = d.rev_Mean / (d.mou_Mean.clip(lower=0) + 1)
    f["mrc_per_min"] = d.totmrc_Mean / (d.mou_Mean.clip(lower=0) + 1)
    f["under_user"] = (f["mrc_per_min"] > f["mrc_per_min"].quantile(0.75)).astype(int)  # unsupervised cut
    # --- Quality
    att = d.attempt_Mean.where(d.attempt_Mean > 0)
    plc = d.plcd_vce_Mean.where(d.plcd_vce_Mean > 0)
    f["drop_rate"] = d.drop_vce_Mean / plc
    f["block_rate"] = d.blck_vce_Mean / plc
    f["dropblk_rate"] = d.drop_blk_Mean / att
    f["unan_rate"] = d.unan_vce_Mean / plc
    f["complete_rate"] = d.complete_Mean / att
    f["care_per_call"] = d.custcare_Mean / att
    g = pd.Series(f["dropblk_rate"]).groupby(d.area.fillna("NA"))
    s, n = g.transform("sum"), g.transform("count")
    own = pd.Series(f["dropblk_rate"]).fillna(0)
    f["area_loo_dropblk"] = (s - own) / (n - pd.Series(f["dropblk_rate"]).notna().astype(int))
    # --- Household
    f["inactive_lines"] = (d.uniqsubs - d.actvsubs).clip(lower=0)
    f["inactive_share"] = f["inactive_lines"] / d.uniqsubs.where(d.uniqsubs > 0)
    # --- Acquisition
    f["cr_letter"] = d.crclscod.str[0]
    f["hnd_price_tier"] = pd.cut(d.hnd_price, [0, 30, 80, 130, 10_000], labels=False)
    f["cheap_handset"] = (d.hnd_price <= 30).astype(int)

    F = pd.DataFrame(f, index=d.index).replace([np.inf, -np.inf], np.nan)
    out = pd.concat([d.drop(columns=NEAR_DUP_DROP + USELESS_DROP), F], axis=1)
    return out


# Record.csv feature columns (used only for the zero-usage duplicate flag); excludes Customer_ID and churn.
RECORD_FEATURES = [
    "rev_Mean", "mou_Mean", "totmrc_Mean", "da_Mean", "ovrmou_Mean", "ovrrev_Mean", "vceovr_Mean", "datovr_Mean",
    "roam_Mean", "change_mou", "change_rev", "drop_vce_Mean", "drop_dat_Mean", "blck_vce_Mean", "blck_dat_Mean",
    "unan_vce_Mean", "unan_dat_Mean", "plcd_vce_Mean", "plcd_dat_Mean", "recv_vce_Mean", "recv_sms_Mean",
    "comp_vce_Mean", "comp_dat_Mean", "custcare_Mean", "ccrndmou_Mean", "cc_mou_Mean", "inonemin_Mean",
    "threeway_Mean", "mou_cvce_Mean", "mou_cdat_Mean", "mou_rvce_Mean", "owylis_vce_Mean", "mouowylisv_Mean",
    "iwylis_vce_Mean", "mouiwylisv_Mean", "peak_vce_Mean", "peak_dat_Mean", "mou_peav_Mean", "mou_pead_Mean",
    "opk_vce_Mean", "opk_dat_Mean", "mou_opkv_Mean", "mou_opkd_Mean", "drop_blk_Mean", "attempt_Mean",
    "complete_Mean", "callfwdv_Mean", "callwait_Mean", "months",
]


def feature_group(col: str) -> str:
    """Map every model input column to one of the feature groups used for grouped permutation importance."""
    contract = {"months", "months_to_12", "early_6_9", "cliff_10_12", "post_cliff_13_15", "long_tenure_24"}
    velocity = {"change_mou", "change_rev", "avg3mou", "avg3qty", "avg3rev", "avg6mou", "avg6qty", "avg6rev",
                "avgmou", "avgqty", "avgrev", "mou_rel_chg", "r_mou_3vL", "r_mou_3v6", "r_mou_curv3", "r_qty_3vL",
                "r_rev_3vL", "ladder_slope", "ladder_curv", "collapse_3vL"}
    mnar = {"miss_change", "miss_rev_block", "miss_webcap", "miss_avg6", "miss_demo11", "n_demo_missing",
            "silent_now", "near_silent", "zero_usage_dup"}
    equipment = {"eqpdays", "phones", "models", "hnd_webcap", "dualband", "eqp_frac_tenure", "phones_per_year",
                 "days_to_365", "old_handset_365", "old_x_long", "eqp_x_long_tenure"}
    plan = {"rev_Mean", "totmrc_Mean", "ovrmou_Mean", "ovrrev_Mean", "vceovr_Mean", "datovr_Mean", "roam_Mean",
            "da_Mean", "totrev", "adjrev", "ovr_share", "rev_per_min", "mrc_per_min", "under_user"}
    quality = {"drop_vce_Mean", "drop_dat_Mean", "blck_vce_Mean", "blck_dat_Mean", "unan_vce_Mean", "unan_dat_Mean",
               "drop_blk_Mean", "custcare_Mean", "cc_mou_Mean", "ccrndmou_Mean", "drop_rate", "block_rate",
               "dropblk_rate", "unan_rate", "complete_rate", "care_per_call", "area_loo_dropblk"}
    household = {"uniqsubs", "actvsubs", "inactive_lines", "inactive_share"}
    acquisition = {"hnd_price", "refurb_new", "asl_flag", "crclscod", "cr_letter", "new_cell", "hnd_price_tier",
                   "cheap_handset"}
    usage = {"mou_Mean", "attempt_Mean", "complete_Mean", "plcd_vce_Mean", "plcd_dat_Mean", "recv_vce_Mean",
             "comp_vce_Mean", "comp_dat_Mean", "mou_cvce_Mean", "mou_cdat_Mean", "mou_rvce_Mean", "owylis_vce_Mean",
             "mouowylisv_Mean", "iwylis_vce_Mean", "mouiwylisv_Mean", "peak_vce_Mean", "peak_dat_Mean",
             "mou_peav_Mean", "mou_pead_Mean", "opk_vce_Mean", "opk_dat_Mean", "mou_opkv_Mean", "mou_opkd_Mean",
             "threeway_Mean", "callwait_Mean", "callfwdv_Mean", "inonemin_Mean", "totcalls", "totmou", "adjqty",
             "adjmou", "recv_sms_Mean"}
    for name, members in [("Contract", contract), ("Velocity", velocity), ("MNAR/silent", mnar),
                          ("Equipment", equipment), ("Plan fit", plan), ("Quality", quality),
                          ("Household", household), ("Acquisition", acquisition), ("Usage level", usage)]:
        if col in members:
            return name
    return "Demographics & area"
