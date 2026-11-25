"""Block 4 (Sprint 1-3): targeting-policy comparison at fixed retention capacity.

No model training. Reuses the LightGBM out-of-fold scores from Block 3 (03_oof_scores.parquet, first CV repeat:
every customer scored exactly once by a model that never saw them).

Approaches, each filling capacity k (5% / 10% / 20% of the base):
  A. Window only       tenure 10-12, random order (seed 42), capped at window size
  B. Model only        top k by LightGBM score
  C. Triggers + model  H4 -> H1 -> H2 -> H3 -> rest, each tier ranked by score, each customer counted once
  D. Window + model    top k by score within tenure 10-12, capped at window size

Prior shift: the sample is balanced (49.56% churn). Precision and churners reached are re-based to a real monthly
churn rate pi by reweighting churners by pi/0.4956 and stayers by (1-pi)/0.5044 (the odds rescaling in
docs/hypotheses.md applied to a fixed selection). Shares of churners / churned revenue are reported unadjusted:
they are ratios within the churner class and do not depend on pi.

pi comes from docs/sources.md S1 (Verizon 0.94%, AT&T 0.92% postpaid phone churn, 3Q 2026).
"""
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from common import C_3, C_CHURN, C_STAY, GRID, INK, INK2, OUT, SEED, load_merged, save_table, savefig, setup_plot

T0 = time.perf_counter()

# ---- prior-shift constants (docs/sources.md S1) -------------------------------------------------------------
PI = {"S1": 0.0093, "S1_low": 0.0092, "S1_high": 0.0094}
N_BOOT = 1000
K_SHARES = [0.05, 0.10, 0.20]
APPROACHES = {"A": "A. Window only", "B": "B. Model only", "C": "C. Triggers + model", "D": "D. Window + model"}

# ---- data ---------------------------------------------------------------------------------------------------
df = load_merged()[["Customer_ID", "churn", "months", "eqpdays", "mou_Mean", "change_mou", "avg3mou", "avgmou",
                    "rev_Mean"]]
oof = pd.read_parquet(OUT / "tables" / "03_oof_scores.parquet")
oof = oof[oof.model == "lightgbm"][["Customer_ID", "score"]]
assert oof.Customer_ID.is_unique and len(oof) == len(df), "expected one LightGBM OOF score per customer"
df = df.merge(oof, on="Customer_ID", how="inner", validate="1:1")
N = len(df)
y = df.churn.to_numpy().astype(int)
score = df.score.to_numpy()
rev = df.rev_Mean.fillna(0).to_numpy()   # NaN rev_Mean (the MNAR billing block) counts as 0 revenue
P_SAMPLE = y.mean()
print(f"n = {N:,}; sample churn = {P_SAMPLE:.4f}; rev_Mean NaN = {df.rev_Mean.isna().sum():,}")

# ---- triggers (exact sprint definitions; match the odds-ratio flags) ----------------------------------------
TRIG = {
    "H4 dormancy": ((df.mou_Mean.fillna(0) == 0) | df.change_mou.isna()).to_numpy(),
    "H1 contract window": df.months.between(10, 12).to_numpy(),
    "H2 usage collapse": (((df.avg3mou + 1) / (df.avgmou + 1)) <= 0.5).to_numpy(),
    "H3 old handset, long tenure": ((df.months >= 24) & (df.eqpdays >= 365)).to_numpy(),
}
H3_SENS = ((df.months >= 18) & (df.eqpdays >= 300)).to_numpy()
window = TRIG["H1 contract window"]

# ---- one fixed ordering per approach (eligible customers first, ineligible never picked) --------------------
rng = np.random.default_rng(SEED)
rand_key = rng.permutation(N)


def ordering(approach):
    """Return (order, eligible) where order lists eligible customers in pick order."""
    if approach == "A":
        idx = np.flatnonzero(window)
        return idx[np.argsort(rand_key[idx], kind="stable")]
    if approach == "B":
        return np.argsort(-score, kind="stable")
    if approach == "C":
        tier = np.full(N, 5)
        for t, name in reversed(list(enumerate(TRIG, start=1))):  # earlier tiers overwrite later -> counted once
            tier[TRIG[name]] = t
        return np.lexsort((-score, tier))
    if approach == "D":
        idx = np.flatnonzero(window)
        return idx[np.argsort(-score[idx], kind="stable")]


ORD = {a: ordering(a) for a in APPROACHES}


def rebase_weights(pi):
    w1, w0 = pi / P_SAMPLE, (1 - pi) / (1 - P_SAMPLE)
    return np.where(y == 1, w1, w0)


def take_capacity(order, w, k, val=None):
    """Walk `order`, each customer carrying weight w (a multiplicity or a re-basing weight), until k is filled.
    Returns (customers filled, weighted churners [or weighted `val` over churners]) with a partial boundary take."""
    wo = w[order]
    cum = np.cumsum(wo)
    target = y[order] if val is None else y[order] * val[order]
    cut = np.searchsorted(cum, k)
    if cut >= len(order):  # eligible pool smaller than capacity -> take everyone eligible
        return cum[-1], (wo * target).sum()
    take = wo[: cut + 1].copy()
    take[-1] -= cum[cut] - k
    return float(k), (take * target[: cut + 1]).sum()


# ---- policy comparison ---------------------------------------------------------------------------------------
rows = []
tot_churn, tot_churn_rev = y.sum(), rev[y == 1].sum()
for ks in K_SHARES:
    k = int(round(N * ks))
    for a, label in APPROACHES.items():
        sel = ORD[a][:k]
        n_t = len(sel)
        ch = y[sel].sum()
        r = dict(k_share=ks, capacity=k, approach=label, customers_targeted=n_t,
                 churners_reached=int(ch), precision_sample=ch / n_t,
                 share_of_churners=ch / tot_churn,
                 churned_rev_reached=rev[sel][y[sel] == 1].sum(),
                 share_of_churned_rev=rev[sel][y[sel] == 1].sum() / tot_churn_rev,
                 mean_rev_targeted=rev[sel].mean())
        for tag, pi in PI.items():
            # Re-based capacity: walk the SAME ordering, but each sample customer now stands for w real customers
            # (churners ~0.019, stayers ~1.96). Stop when k real customers are filled. Rankings are invariant to
            # prior shift, so this is "the same policy applied to a population whose churn rate is pi".
            w = rebase_weights(pi)
            got_n, got_ch = take_capacity(ORD[a], w, k)
            r[f"customers_targeted_rebased_pi_{tag}"] = got_n
            r[f"precision_rebased_pi_{tag}"] = got_ch / got_n
            r[f"churners_reached_rebased_pi_{tag}"] = got_ch
            r[f"share_of_churners_rebased_pi_{tag}"] = got_ch / (w * y).sum()
        rows.append(r)
pol = pd.DataFrame(rows)
for ks in K_SHARES:
    m = pol.k_share == ks
    b = pol.loc[m & (pol.approach == APPROACHES["B"]), ["churners_reached", "churned_rev_reached"]].iloc[0]
    pol.loc[m, "churners_vs_B"] = pol.loc[m, "churners_reached"] - b.churners_reached
    pol.loc[m, "churners_vs_B_pct"] = pol.loc[m, "churners_reached"] / b.churners_reached - 1
    pol.loc[m, "churned_rev_vs_B_pct"] = pol.loc[m, "churned_rev_reached"] / b.churned_rev_reached - 1

# ---- bootstrap: resample customers, re-apply each approach at k = 10% ----------------------------------------
K10 = int(round(N * 0.10))
boot = {a: np.empty(N_BOOT) for a in APPROACHES}
boot_rev = {a: np.empty(N_BOOT) for a in APPROACHES}
brng = np.random.default_rng(SEED)
for i in range(N_BOOT):
    m = np.bincount(brng.integers(0, N, N), minlength=N).astype(float)  # multiplicity in the resample
    for a in APPROACHES:
        boot[a][i] = take_capacity(ORD[a], m, K10)[1]
        boot_rev[a][i] = take_capacity(ORD[a], m, K10, val=rev)[1]
bs_rows = []
for a in APPROACHES:
    lo, hi = np.percentile(boot[a], [2.5, 97.5])
    bs_rows.append(dict(quantity=f"churners reached, {APPROACHES[a]}", point=pol.query("k_share == 0.10 and approach == @APPROACHES[@a]").churners_reached.iloc[0],
                        boot_mean=boot[a].mean(), ci_low=lo, ci_high=hi))
for a in ["C", "D", "A"]:
    d = boot[a] - boot["B"]
    lo, hi = np.percentile(d, [2.5, 97.5])
    pt = (pol.query("k_share == 0.10 and approach == @APPROACHES[@a]").churners_reached.iloc[0]
          - pol.query("k_share == 0.10 and approach == @APPROACHES['B']").churners_reached.iloc[0])
    bs_rows.append(dict(quantity=f"{a} - B churners reached (k=10%)", point=pt, boot_mean=d.mean(), ci_low=lo,
                        ci_high=hi, share_boot_gt0=(d > 0).mean()))
for a in ["C", "D"]:
    d = boot_rev[a] - boot_rev["B"]
    lo, hi = np.percentile(d, [2.5, 97.5])
    pt = (pol.query("k_share == 0.10 and approach == @APPROACHES[@a]").churned_rev_reached.iloc[0]
          - pol.query("k_share == 0.10 and approach == @APPROACHES['B']").churned_rev_reached.iloc[0])
    bs_rows.append(dict(quantity=f"{a} - B churned monthly revenue reached, $ (k=10%)", point=pt, boot_mean=d.mean(),
                        ci_low=lo, ci_high=hi, share_boot_gt0=(d > 0).mean()))
bs = pd.DataFrame(bs_rows)

# ---- trigger segments -----------------------------------------------------------------------------------------
seg_masks = dict(TRIG)
seg_masks["H3 sensitivity (tenure>=18, eqpdays>=300)"] = H3_SENS
seg_rows = []
for name, msk in seg_masks.items():
    r = dict(trigger=name, size=int(msk.sum()), churn_sample=y[msk].mean(), share_of_base=msk.mean(),
             share_of_churners=y[msk].sum() / tot_churn,
             share_of_churned_rev=rev[msk & (y == 1)].sum() / tot_churn_rev,
             mean_score=score[msk].mean())
    for other, om in TRIG.items():
        r[f"overlap_{other.split()[0]}"] = int((msk & om).sum())
    seg_rows.append(r)
any_trig = np.column_stack(list(TRIG.values())).any(axis=1)
seg_rows.append(dict(trigger="Any of H1-H4", size=int(any_trig.sum()), churn_sample=y[any_trig].mean(),
                     share_of_base=any_trig.mean(), share_of_churners=y[any_trig].sum() / tot_churn,
                     share_of_churned_rev=rev[any_trig & (y == 1)].sum() / tot_churn_rev,
                     mean_score=score[any_trig].mean()))
seg = pd.DataFrame(seg_rows)

# C's tier composition at each k (how much of capacity each trigger tier fills)
tier_names = list(TRIG) + ["rest (score only)"]
tier = np.full(N, 4)
for t, name in reversed(list(enumerate(TRIG))):
    tier[TRIG[name]] = t
comp = pd.DataFrame([{**{"k_share": ks}, **{tier_names[t]: int((tier[ORD["C"][:int(round(N * ks))]] == t).sum())
                                             for t in range(5)}} for ks in K_SHARES])

# intersections for the UpSet-style chart
keys = list(TRIG)
M = np.column_stack([TRIG[k] for k in keys]).astype(int)
code = M @ (1 << np.arange(len(keys)))
inter = pd.Series(code[code > 0]).value_counts()
inter_rows = []
for c, n in inter.items():
    members = [keys[j] for j in range(len(keys)) if c >> j & 1]
    mm = code == c
    inter_rows.append(dict(combination=" & ".join(k.split()[0] for k in members), n=int(n),
                           churn_sample=y[mm].mean(), **{k.split()[0]: int(c >> j & 1) for j, k in enumerate(keys)}))
inter_df = pd.DataFrame(inter_rows).sort_values("n", ascending=False)

# ---- save tables ------------------------------------------------------------------------------------------------
save_table(pol, "04_policy_comparison", index=False)
save_table(seg, "04_trigger_segments", index=False)
save_table(bs, "04_policy_bootstrap", index=False)
save_table(comp, "04_triggers_tier_fill", index=False)
save_table(inter_df, "04_trigger_intersections", index=False)

pd.set_option("display.float_format", lambda v: f"{v:,.4f}")
print("\n== Policy comparison ==")
print(pol.to_string(index=False))
print("\n== Bootstrap (k = 10%, 1,000 resamples) ==")
print(bs.to_string(index=False))
print("\n== Trigger segments ==")
print(seg.to_string(index=False))
print("\n== C tier fill ==")
print(comp.to_string(index=False))
print("\n== Intersections ==")
print(inter_df.to_string(index=False))

# ---- figures ----------------------------------------------------------------------------------------------------
plt = setup_plot()
COL = {"A": "#eda100", "B": C_STAY, "C": C_CHURN, "D": C_3}
HATCH = {"A": "//", "B": "", "C": "", "D": ""}
fig, ax = plt.subplots(figsize=(10, 5.6))
x = np.arange(len(K_SHARES))
w = 0.2
ci = {a: np.percentile(boot[a], [2.5, 97.5]) for a in APPROACHES}
for j, (a, label) in enumerate(APPROACHES.items()):
    vals = [pol.query("k_share == @ks and approach == @label").churners_reached.iloc[0] for ks in K_SHARES]
    xs = x + (j - 1.5) * w
    ax.bar(xs, vals, width=w - 0.03, color=COL[a], hatch=HATCH[a], edgecolor="white", linewidth=0.8,
           label=label, zorder=2)
    v10 = vals[1]
    ax.errorbar(xs[1], v10, yerr=[[v10 - ci[a][0]], [ci[a][1] - v10]], color=INK, capsize=3, lw=1.2, zorder=3)
    for xi, v in zip(xs, vals):
        ax.text(xi, v + 150, f"{v:,}", ha="center", va="bottom", fontsize=8.5, color=INK2)
cap_txt = [f"{int(round(N*ks)):,} customers\n({int(ks*100)}% of base)" for ks in K_SHARES]
ax.set_xticks(x)
ax.set_xticklabels(cap_txt, fontsize=11)
ax.set_xlabel("Retention capacity (customers contacted)", fontsize=12)
ax.set_ylabel("Churners reached (customers, study sample)", fontsize=12)
ax.set_ylim(0, pol.churners_reached.max() * 1.15)
ax.legend(fontsize=10.5, loc="upper left", ncols=2)
ax.set_title("Model-only ranking (B) reaches the most churners at every capacity\n"
             "(LightGBM out-of-fold scores, n = 100,000; error bars = bootstrap 95% CI at 10%)", fontsize=12.5)
ax.text(0.99, -0.2, "Window-only (A) and window + model (D) are capped at the 18,375 customers in months 10–12.",
        transform=ax.transAxes, ha="right", fontsize=9, color=INK2)
ax.tick_params(labelsize=11)
savefig(fig, "04_policy_comparison")

top = inter_df.head(12).iloc[::-1]
fig, (axm, axb) = plt.subplots(1, 2, figsize=(10, 5.4), gridspec_kw={"width_ratios": [1.1, 3], "wspace": 0.04},
                               sharey=True)
yy = np.arange(len(top))
short = [k.split()[0] for k in keys]
for j, s in enumerate(short):
    on = top[s].to_numpy() == 1
    axm.scatter(np.full(on.sum(), j), yy[on], s=70, color=INK, zorder=3)
    axm.scatter(np.full((~on).sum(), j), yy[~on], s=70, color=GRID, zorder=2)
for i, (_, r) in enumerate(top.iterrows()):
    js = [j for j, s in enumerate(short) if r[s] == 1]
    if len(js) > 1:
        axm.plot([min(js), max(js)], [i, i], color=INK, lw=2, zorder=2)
axm.set_xticks(range(len(short)))
axm.set_xticklabels(["H4", "H1", "H2", "H3"], fontsize=11)
axm.set_xlim(-0.6, len(short) - 0.4)
axm.grid(False)
axm.set_yticks([])
axm.spines["left"].set_visible(False)
axb.barh(yy, top.n, color=C_STAY, height=0.65, zorder=2)
for i, (_, r) in enumerate(top.iterrows()):
    axb.text(r.n + 150, i, f"{r.n:,}  (churn {r.churn_sample:.0%})", va="center", fontsize=9.5, color=INK2)
axb.set_xlim(0, top.n.max() * 1.35)
axb.set_xlabel("Customers in exactly this combination", fontsize=11)
axb.grid(axis="y", visible=False)
single = inter_df.loc[inter_df[short].sum(axis=1) == 1, "n"].sum() / inter_df.n.sum()
fig.suptitle(f"The four triggers barely overlap: {single:.0%} of flagged customers trip exactly one\n"
             "(H4 dormant · H1 months 10–12 · H2 usage collapse · H3 old handset + tenure ≥24;\n"
             "exclusive combinations, study sample, churn = sample rate)", fontsize=12, y=1.04)
savefig(fig, "04_trigger_overlap")

print(f"\nTOTAL RUNTIME: {time.perf_counter() - T0:.0f} s")
