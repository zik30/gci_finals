"""Block 5b (Sprint 1-5): ROI under an acceptance-based offer (cheap contact for all, offer paid only on acceptance).

Replaces the Sprint 1-4 cost model (05_roi_simulation.py, kept as the naive blanket-discount baseline; findings C6).
Uses the corrected Block 4 re-basing: approach orderings filled to k REAL customers at pi.

Per 100,000 real customers, per monthly campaign, for the targeted set of N customers:
  E_churners = sum of re-based weight over targeted churners   (empirical counterpart of sum(p_real))
  E_stayers  = N - E_churners
  saves      = E_churners * s
  deadweight = E_stayers * a
  cost       = N * c_contact + (saves + deadweight) * c_offer
  value      = saves * ARPU * m * L
  net        = value - cost
ARPU = real-weighted mean rev_Mean of the approach's own targeted set (for B: B's targeted set, as specified).
c_offer is expressed as a multiple of that ARPU (1.2 = 10% off for 12 months) unless a flat credit is given.

Naming note: the prefix 05b is shared with 05b_block3_timing.py (Sprint 1-1). Output names below are unique.
"""
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from common import C_3, C_CHURN, C_STAY, GRID, INK, INK2, OUT, SEED, load_merged, save_table, savefig, setup_plot

T0 = time.perf_counter()

# ---- inputs -----------------------------------------------------------------------------------------------------------
INPUTS = {
    "pi":        dict(value=0.0093, low=0.0092, high=0.0094, source="S1 (ASSUMPTION: monthly)"),
    "pi_wide":   dict(value=0.0093, low=0.005, high=0.020, source="ASSUMPTION (Company A may differ)"),
    "s":         dict(value=0.1626, low=0.05, high=0.30, source="S2-derived (prepaid proxy) / ASSUMPTION for range"),
    "a":         dict(value=0.05, low=0.0, high=0.20, source="ASSUMPTION (share of loyal customers who claim)"),
    "c_contact": dict(value=0.50, low=0.05, high=5.0, source="ASSUMPTION ($0.05 SMS to $5 outbound call)"),
    "c_offer_x": dict(value=1.2, low=0.3, high=2.4, source="ASSUMPTION (offer per acceptor, x ARPU; 1.2 = 10% off x 12 m)"),
    "c_offer_flat": dict(value=None, low=25.0, high=100.0, source="ASSUMPTION (alternative flat credit per acceptor)"),
    "m":         dict(value=0.453, low=0.35, high=0.55, source="S9 (Verizon Consumer segment EBITDA margin 3Q26)"),
    "L":         dict(value=24, low=12, high=36, source="ASSUMPTION; upper bound anchored by S4 (36-month device term)"),
}
B_ = {k: v["value"] for k, v in INPUTS.items()}
K_SHARES = [0.05, 0.10, 0.20]
APPROACHES = {"A": "A. Window only", "B": "B. Model only", "D": "D. Window + model"}
N_MC = 10_000

# ---- data and Block 4 orderings (same definitions as 04 / 05) -------------------------------------------------------
df = load_merged()[["Customer_ID", "churn", "months", "rev_Mean"]]
oof = pd.read_parquet(OUT / "tables" / "03_oof_scores.parquet")
oof = oof[oof.model == "lightgbm"][["Customer_ID", "score"]]
df = df.merge(oof, on="Customer_ID", how="inner", validate="1:1")
N = len(df)
y = df.churn.to_numpy().astype(int)
score = df.score.to_numpy()
rev = df.rev_Mean.fillna(0).to_numpy()
P_SAMPLE = y.mean()
window = df.months.between(10, 12).to_numpy()
rand_key = np.random.default_rng(SEED).permutation(N)


def ordering(a):
    if a == "A":
        idx = np.flatnonzero(window)
        return idx[np.argsort(rand_key[idx], kind="stable")]
    if a == "B":
        return np.argsort(-score, kind="stable")
    idx = np.flatnonzero(window)
    return idx[np.argsort(-score[idx], kind="stable")]


ORD = {a: ordering(a) for a in APPROACHES}


def selection(a, k, pi):
    w = np.where(y == 1, pi / P_SAMPLE, (1 - pi) / (1 - P_SAMPLE))
    o = ORD[a]
    wo = w[o]
    cum = np.cumsum(wo)
    cut = np.searchsorted(cum, k)
    take = np.zeros(N)
    if cut >= len(o):
        take[o] = wo
    else:
        t = wo[: cut + 1].copy()
        t[-1] -= cum[cut] - k
        take[o[: cut + 1]] = t
    return take


def risk_factor(take):
    """Save-rate multiplier 1.5 (lowest-risk decile of the targeted, by score) -> 0.5 (highest); weighted mean 1."""
    idx = np.flatnonzero(take > 0)
    o = idx[np.argsort(score[idx], kind="stable")]
    tw = take[o] / take[o].sum()
    dec = np.minimum((np.cumsum(tw) - tw / 2) * 10, 9.999).astype(int)
    f = np.zeros(N)
    f[o] = 1.5 - dec / 9
    return f


def summarize(a, k, pi):
    t = selection(a, k, pi)
    n = t.sum()
    ch = (t * y).sum()
    return dict(N=n, E_churners=ch, E_stayers=n - ch, arpu=(t * rev).sum() / n,
                E_churners_riskdep=(t * y * risk_factor(t)).sum())


def econ(z, s, a, c_contact, m, L, c_offer_x=None, c_offer_flat=None, churners=None):
    ch = z["E_churners"] if churners is None else churners
    c_offer = c_offer_flat if c_offer_flat is not None else c_offer_x * z["arpu"]
    saves = ch * s
    dead = z["E_stayers"] * a
    cost = z["N"] * c_contact + (saves + dead) * c_offer
    value = saves * z["arpu"] * m * L
    return dict(saves=saves, deadweight=dead, c_offer=c_offer, cost=cost, value=value, net=value - cost,
                roi=(value - cost) / cost)


BASE_KW = dict(s=B_["s"], a=B_["a"], c_contact=B_["c_contact"], m=B_["m"], L=B_["L"], c_offer_x=B_["c_offer_x"])

# ---- 1. base-case table ------------------------------------------------------------------------------------------------
Z = {(a, ks): summarize(a, N * ks, B_["pi"]) for a in APPROACHES for ks in K_SHARES}
rows = []
for a, ks in [("B", 0.05), ("B", 0.10), ("B", 0.20), ("A", 0.10), ("D", 0.10)]:
    z = Z[(a, ks)]
    e = econ(z, **BASE_KW)
    erd = econ(z, **BASE_KW, churners=z["E_churners_riskdep"])
    rows.append(dict(approach=APPROACHES[a], k_share=ks, **z, **e, net_riskdep=erd["net"],
                     net_change_riskdep=erd["net"] - e["net"], value_riskdep=erd["value"]))
roi = pd.DataFrame(rows)
save_table(roi, "05b_roi", index=False)

# ---- 2. break-even frontier for B at k = 10% ----------------------------------------------------------------------------
zB = Z[("B", 0.10)]
eB = econ(zB, **BASE_KW)
# net = value - N c_contact - (saves + a E_st) c_off = 0  ->  c_off* = (value - N c_contact) / (saves + a E_st)
head = eB["value"] - zB["N"] * B_["c_contact"]
be_offer_at_base_a = head / (eB["saves"] + B_["a"] * zB["E_stayers"])
be_a_at_base_offer = (head / eB["c_offer"] - eB["saves"]) / zB["E_stayers"]
frontier_summary = pd.DataFrame([dict(
    base_c_offer=eB["c_offer"], base_a=B_["a"], base_net=eB["net"],
    breakeven_c_offer_at_base_a=be_offer_at_base_a, breakeven_a_at_base_c_offer=be_a_at_base_offer,
    breakeven_c_offer_at_a0=head / eB["saves"], value=eB["value"], contact_cost_total=zB["N"] * B_["c_contact"])])
save_table(frontier_summary, "05b_frontier_summary", index=False)

# ---- 4/5. Monte Carlo for B at k = 5/10/20% ------------------------------------------------------------------------------
rng = np.random.default_rng(SEED)
draw = {n: rng.uniform(INPUTS[n]["low"], INPUTS[n]["high"], N_MC) for n in ["pi", "s", "a", "c_contact", "c_offer_x",
                                                                            "m", "L"]}
pi_grid = np.linspace(INPUTS["pi"]["low"], INPUTS["pi"]["high"], 21)
mc_rows, mc_net = [], {}
for ks in K_SHARES:
    g = pd.DataFrame([summarize("B", N * ks, p) for p in pi_grid])
    z = {c: np.interp(draw["pi"], pi_grid, g[c]) for c in g.columns}
    e = econ(z, s=draw["s"], a=draw["a"], c_contact=draw["c_contact"], m=draw["m"], L=draw["L"],
             c_offer_x=draw["c_offer_x"])
    mc_net[ks] = e["net"]
    mc_rows.append(dict(approach=APPROACHES["B"], k_share=ks, median_net=np.median(e["net"]),
                        p10_net=np.percentile(e["net"], 10), p90_net=np.percentile(e["net"], 90),
                        p_net_gt0=(e["net"] > 0).mean(), mean_net=e["net"].mean(), median_roi=np.median(e["roi"])))
mc = pd.DataFrame(mc_rows)
best_k = mc.loc[mc.median_net.idxmax(), "k_share"]
mc["best_k_by_median_net"] = mc.k_share == best_k
save_table(mc, "05b_montecarlo", index=False)

# ---- 3. tornado for B at k = 10% ------------------------------------------------------------------------------------------
zpi = {p: summarize("B", N * 0.10, p) for p in [INPUTS["pi"]["low"], INPUTS["pi"]["high"],
                                                INPUTS["pi_wide"]["low"], INPUTS["pi_wide"]["high"]]}


def net_with(**over):
    kw = dict(BASE_KW)
    z = zB
    if "pi" in over:
        z = zpi[over.pop("pi")]
    kw.update(over)
    if "c_offer_flat" in kw:
        kw.pop("c_offer_x")
    return econ(z, **kw)["net"]


tor = []
for key, lab, arg in [("pi", "π, carrier range (0.92–0.94%)", "pi"), ("pi_wide", "π, Company-A range (0.5–2.0%)", "pi"),
                      ("s", "Save rate s (5–30%)", "s"), ("a", "Claim rate of loyal customers a (0–20%)", "a"),
                      ("c_contact", "Contact cost (\\$0.05–\\$5)", "c_contact"),
                      ("c_offer_x", "Offer per acceptor (0.3–2.4 × ARPU)", "c_offer_x"),
                      ("c_offer_flat", "Offer per acceptor, flat (\\$25–\\$100)", "c_offer_flat"),
                      ("m", "Margin m (35–55%)", "m"), ("L", "Months protected L (12–36)", "L")]:
    lo, hi = INPUTS[key]["low"], INPUTS[key]["high"]
    tor.append(dict(input=lab.replace("\\$", "$"), label=lab, source=INPUTS[key]["source"], low_value=lo, high_value=hi,
                    net_at_low=net_with(**{arg: lo}), net_at_high=net_with(**{arg: hi}), base_net=eB["net"]))
tor = pd.DataFrame(tor)
tor["swing"] = (tor.net_at_high - tor.net_at_low).abs()
tor = tor.sort_values("swing")
save_table(tor.drop(columns="label"), "05b_tornado", index=False)

# ---- diagnostic only (not a decision input): does net keep improving below k = 5%? ---------------------------------------
small = []
for ks in [0.005, 0.01, 0.02, 0.03, 0.05]:
    z = summarize("B", N * ks, B_["pi"])
    e = econ(z, **BASE_KW)
    small.append(dict(k_share=ks, N=z["N"], E_churners=z["E_churners"], precision_real=z["E_churners"] / z["N"],
                      arpu=z["arpu"], saves=e["saves"], deadweight=e["deadweight"], net=e["net"], roi=e["roi"]))
small = pd.DataFrame(small)
save_table(small, "05b_small_k_diagnostic", index=False)

# ---- 6. naive vs conditional, B at k = 10%--------------------------------------------------------------------------------
naive = pd.read_csv(OUT / "tables" / "05_roi.csv")
nb = naive[(naive.approach == APPROACHES["B"]) & (naive.k_share == 0.10)].iloc[0]
e12 = econ(zB, **{**BASE_KW, "L": 12})
nvc = pd.DataFrame([
    dict(design="Naive: discount (1.2 x ARPU) to everyone contacted (Sprint 1-4, 05_roi.csv)", L_months=12,
         contacted=nb.n_targeted, paid_offers=nb.n_targeted, cost=nb.cost, value=nb.value_saved, net=nb.net, roi=nb.roi),
    dict(design="Conditional: $0.50 contact + 1.2 x ARPU only to acceptors (same L = 12)", L_months=12,
         contacted=zB["N"], paid_offers=e12["saves"] + e12["deadweight"], cost=e12["cost"], value=e12["value"],
         net=e12["net"], roi=e12["roi"]),
    dict(design="Conditional: base case (L = 24)", L_months=24, contacted=zB["N"],
         paid_offers=eB["saves"] + eB["deadweight"], cost=eB["cost"], value=eB["value"], net=eB["net"], roi=eB["roi"]),
])
save_table(nvc, "05b_naive_vs_conditional", index=False)

# ---- print -----------------------------------------------------------------------------------------------------------------
pd.set_option("display.float_format", lambda v: f"{v:,.4f}")
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
print("== Base case ==")
print(roi.to_string(index=False))
print("\n== Frontier summary (B, k = 10%) ==")
print(frontier_summary.T.to_string())
print("\n== Monte Carlo (B) ==")
print(mc.to_string(index=False))
print("\n== Tornado (B, k = 10%) ==")
print(tor.drop(columns="label").to_string(index=False))
print("\n== Small-k diagnostic (base case) ==")
print(small.to_string(index=False))
print("\n== Naive vs conditional ==")
print(nvc.to_string(index=False))

# ---- figures -----------------------------------------------------------------------------------------------------------------
plt = setup_plot()
A_ = np.linspace(0, 0.20, 201)
C_ = np.linspace(0, 150, 301)
AA, CC = np.meshgrid(A_, C_)
NET = eB["value"] - zB["N"] * B_["c_contact"] - (eB["saves"] + AA * zB["E_stayers"]) * CC
fig, ax = plt.subplots(figsize=(9.5, 5.8))
ax.contourf(AA * 100, CC, NET, levels=[0, NET.max() + 1], colors=["#d6efe5"], zorder=0)
ax.contourf(AA * 100, CC, NET, levels=[NET.min() - 1, 0], colors=["#fbe3d8"], zorder=0)
be_line = head / (eB["saves"] + A_ * zB["E_stayers"])
ax.plot(A_ * 100, be_line, color=INK, lw=2, label="Break-even (net = 0)", zorder=2)
ax.scatter([B_["a"] * 100], [eB["c_offer"]], s=90, color=C_CHURN, edgecolor="white", linewidth=1.5, zorder=3,
           label=f"Base case: a = {B_['a']:.0%}, offer \\${eB['c_offer']:.0f} → net −\\${-eB['net']/1e3:,.1f}k"
           if eB["net"] < 0 else f"Base case: net \\${eB['net']/1e3:,.1f}k")
ax.axhline(eB["c_offer"], color=INK2, lw=1, ls=":")
ax.axvline(B_["a"] * 100, color=INK2, lw=1, ls=":")
ax.text(1.0, 12, "Campaign pays", fontsize=12, color="#0f6b4a", weight="bold")
ax.text(11.5, 70, "Campaign loses money", fontsize=12, color="#9c3d14", weight="bold")
ax.set_xlim(0, 20)
ax.set_ylim(0, 150)
ax.set_xlabel("Claim rate a: share of loyal (would-stay) customers who take the offer (%)", fontsize=11.5)
ax.set_ylabel("Offer cost per acceptor (\\$)", fontsize=11.5)
ax.set_title(f"The campaign pays when the offer costs under \\${be_offer_at_base_a:.0f} (at a {B_['a']:.0%} claim rate)\n"
             f"or fewer than {be_a_at_base_offer:.1%} of loyal customers claim a \\${eB['c_offer']:.0f} offer "
             f"(model-led top 10%, per 100,000 customers per month)", fontsize=12)
ax.legend(fontsize=10, loc="upper right", bbox_to_anchor=(1.0, 0.93))
ax.tick_params(labelsize=11)
ax.grid(False)
savefig(fig, "05b_breakeven_frontier")

fig, ax = plt.subplots(figsize=(10, 5.4))
yy = np.arange(len(tor))
base = eB["net"]
for i, (_, r) in enumerate(tor.iterrows()):
    lo, hi = sorted([r.net_at_low, r.net_at_high])
    ax.barh(i, (hi - base) / 1e3, left=base / 1e3, color=C_STAY, height=0.6, zorder=2)
    ax.barh(i, (lo - base) / 1e3, left=base / 1e3, color=C_CHURN, height=0.6, zorder=2)
ax.axvline(base / 1e3, color=INK, lw=1)
ax.axvline(0, color=INK2, lw=1, ls=":")
ax.set_yticks(yy)
ax.set_yticklabels(tor.label, fontsize=10.5)
ax.set_xlabel("Net value per monthly campaign (\\$ thousand); blue = better end, orange = worse end; dotted = break-even",
              fontsize=10.5)
top2 = tor.sort_values("swing", ascending=False).input.head(2).tolist()
assert top2[0].startswith("Claim rate"), "title below assumes the claim rate has the largest swing"
ax.set_title("Who claims the offer and what it costs swing net value most\n"
             f"(model-led top 10%, conditional offer, base net {'−' if base < 0 else ''}\\${abs(base)/1e3:,.1f}k "
             "per 100,000 customers per month)", fontsize=12)
savefig(fig, "05b_tornado")

print(f"\nbest k by median MC net: {best_k:.0%}")
print(f"TOTAL RUNTIME: {time.perf_counter() - T0:.1f} s")
