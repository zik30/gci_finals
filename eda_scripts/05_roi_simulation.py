"""Block 5 (Sprint 1-4): ROI, break-even and sensitivity for the targeting approaches of Block 4.

Per 100,000 real customers, per monthly campaign. Uses the Block 4 selection logic: the same orderings, filled to k
REAL customers after prior-shift re-basing (each sample churner stands for pi/0.4956 real customers, each stayer for
(1-pi)/0.5044). Expected churners in the targeted set = sum of re-based weights over targeted churners, which is the
empirical counterpart of "sum of p_real over the targeted customers" (it uses the observed labels, not the score's
calibration).

  value_saved = expected_churners * s * ARPU * m * L
  cost        = N_targeted * c
  net         = value_saved - cost;  ROI = net / cost;  break-even s = cost / (expected_churners * ARPU * m * L)

ARPU = mean rev_Mean of the targeted set, in real-population terms (re-based weights). Every input carries a
sources.md ID or ASSUMPTION.
"""
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from common import C_3, C_CHURN, C_STAY, GRID, INK, INK2, OUT, SEED, load_merged, save_table, savefig, setup_plot

T0 = time.perf_counter()

# ---- inputs: one dict, each with value / low / high / source ------------------------------------------------
S2_CONTROL, S2_TREATED = 0.578, 0.484  # Ascarza et al. 2017 JMR, Table 4, suspended at week 12 (sources.md S2)
S2_SAVE = (S2_CONTROL - S2_TREATED) / S2_CONTROL
INPUTS = {
    "pi":      dict(value=0.0093, low=0.0092, high=0.0094, source="S1 (Verizon 0.94%, AT&T 0.92%; ASSUMPTION: monthly)"),
    "pi_wide": dict(value=0.0093, low=0.005, high=0.020, source="ASSUMPTION (Company A may differ from the big carriers)"),
    "s":       dict(value=S2_SAVE, low=0.05, high=0.30, source="S2-derived (prepaid proxy) / ASSUMPTION for range"),
    "m":       dict(value=0.453, low=0.353, high=0.553, source="S9 (Verizon Consumer segment EBITDA margin 3Q26) ±10 pp"),
    "L":       dict(value=12, low=6, high=24, source="ASSUMPTION (months of revenue one save protects)"),
    "c_pct":   dict(value=0.10, low=0.05, high=0.20, source="ASSUMPTION (offer cost = share of ARPU x 12, per contact)"),
    "c_flat":  dict(value=None, low=25.0, high=100.0, source="ASSUMPTION (alternative: flat one-off $ per contact)"),
}
K_SHARES = [0.05, 0.10, 0.20]
APPROACHES = {"A": "A. Window only", "B": "B. Model only", "C": "C. Triggers + model", "D": "D. Window + model"}
N_MC = 10_000

# ---- data and the Block 4 orderings (identical definitions) ----------------------------------------------------
df = load_merged()[["Customer_ID", "churn", "months", "eqpdays", "mou_Mean", "change_mou", "avg3mou", "avgmou",
                    "rev_Mean"]]
oof = pd.read_parquet(OUT / "tables" / "03_oof_scores.parquet")
oof = oof[oof.model == "lightgbm"][["Customer_ID", "score"]]
df = df.merge(oof, on="Customer_ID", how="inner", validate="1:1")
N = len(df)
y = df.churn.to_numpy().astype(int)
score = df.score.to_numpy()
rev = df.rev_Mean.fillna(0).to_numpy()
P_SAMPLE = y.mean()
TRIG = {
    "H4": ((df.mou_Mean.fillna(0) == 0) | df.change_mou.isna()).to_numpy(),
    "H1": df.months.between(10, 12).to_numpy(),
    "H2": (((df.avg3mou + 1) / (df.avgmou + 1)) <= 0.5).to_numpy(),
    "H3": ((df.months >= 24) & (df.eqpdays >= 365)).to_numpy(),
}
window = TRIG["H1"]
rand_key = np.random.default_rng(SEED).permutation(N)


def ordering(a):
    if a == "A":
        idx = np.flatnonzero(window)
        return idx[np.argsort(rand_key[idx], kind="stable")]
    if a == "B":
        return np.argsort(-score, kind="stable")
    if a == "C":
        tier = np.full(N, 5)
        for t, name in reversed(list(enumerate(TRIG, start=1))):
            tier[TRIG[name]] = t
        return np.lexsort((-score, tier))
    idx = np.flatnonzero(window)
    return idx[np.argsort(-score[idx], kind="stable")]


ORD = {a: ordering(a) for a in APPROACHES}


def weights(pi):
    return np.where(y == 1, pi / P_SAMPLE, (1 - pi) / (1 - P_SAMPLE))


def selection(a, k, pi):
    """Real-customer weight taken from each sample customer when approach a fills k real customers."""
    o = ORD[a]
    wo = weights(pi)[o]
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
    """Ascarza scenario: save-rate multiplier 1.5 (lowest-risk decile of the targeted) -> 0.5 (highest), linear,
    deciles by score in real-customer weight, so the weighted mean multiplier over the targeted set is 1."""
    idx = np.flatnonzero(take > 0)
    o = idx[np.argsort(score[idx], kind="stable")]
    cum = np.cumsum(take[o]) / take[o].sum()
    dec = np.minimum((cum - take[o] / take[o].sum() / 2) * 10, 9.999).astype(int)  # decile at each customer's midpoint
    f = np.zeros(N)
    f[o] = 1.5 - dec / 9
    return f


def summarize(a, k, pi):
    t = selection(a, k, pi)
    n_t = t.sum()
    ch = (t * y).sum()
    arpu = (t * rev).sum() / n_t
    ch_rev = (t * y * rev).sum() / ch
    f = risk_factor(t)
    ch_eff = (t * y * f).sum()  # churners weighted by persuadability under the risk-dependent scenario
    return dict(n_targeted=n_t, exp_churners=ch, arpu_targeted=arpu, arpu_churners=ch_rev, eff_churners_riskdep=ch_eff,
                mean_factor_targeted=(t * f).sum() / n_t)


def econ(ch, n_t, arpu, s, m, L, c_pct=None, c_flat=None):
    value = ch * s * arpu * m * L
    cost = n_t * (c_flat if c_flat is not None else c_pct * arpu * 12)
    net = value - cost
    return value, cost, net


# ---- base case: all approaches x k ------------------------------------------------------------------------------
B_ = {k_: v["value"] for k_, v in INPUTS.items()}
rows = []
for ks in K_SHARES:
    k = N * ks
    for a, label in APPROACHES.items():
        z = summarize(a, k, B_["pi"])
        value, cost, net = econ(z["exp_churners"], z["n_targeted"], z["arpu_targeted"], B_["s"], B_["m"], B_["L"],
                                c_pct=B_["c_pct"])
        unit = z["exp_churners"] * z["arpu_targeted"] * B_["m"] * B_["L"]  # value per unit of save rate
        v_rd, _, net_rd = econ(z["eff_churners_riskdep"], z["n_targeted"], z["arpu_targeted"], B_["s"], B_["m"],
                               B_["L"], c_pct=B_["c_pct"])
        v_cr = z["exp_churners"] * B_["s"] * z["arpu_churners"] * B_["m"] * B_["L"]
        rows.append(dict(k_share=ks, approach=label, **z, save_rate=B_["s"], margin=B_["m"], L_months=B_["L"],
                         cost_per_contact=B_["c_pct"] * z["arpu_targeted"] * 12, value_saved=value, cost=cost, net=net,
                         roi=net / cost, breakeven_s=cost / unit,
                         breakeven_cost_per_contact=value / z["n_targeted"],
                         value_saved_riskdep=v_rd, net_riskdep=net_rd,
                         breakeven_s_riskdep=cost / (z["eff_churners_riskdep"] * z["arpu_targeted"] * B_["m"] * B_["L"]),
                         value_saved_churner_arpu=v_cr, net_churner_arpu=v_cr - cost,
                         net_flat25=econ(z["exp_churners"], z["n_targeted"], z["arpu_targeted"], B_["s"], B_["m"],
                                         B_["L"], c_flat=25.0)[2]))
roi = pd.DataFrame(rows)
save_table(roi, "05_roi", index=False)

# ---- Monte Carlo at k = 10% (pi over the carrier range only) ----------------------------------------------------
K10 = N * 0.10
rng = np.random.default_rng(SEED)
draw = {n: rng.uniform(INPUTS[n]["low"], INPUTS[n]["high"], N_MC) for n in ["pi", "s", "m", "L", "c_pct"]}
pi_grid = np.linspace(INPUTS["pi"]["low"], INPUTS["pi"]["high"], 21)
mc_rows, mc_net = [], {}
for a in ["A", "B", "C", "D"]:
    g = pd.DataFrame([summarize(a, K10, p) for p in pi_grid])
    ch = np.interp(draw["pi"], pi_grid, g.exp_churners)
    ar = np.interp(draw["pi"], pi_grid, g.arpu_targeted)
    nt = np.interp(draw["pi"], pi_grid, g.n_targeted)
    chr_ = np.interp(draw["pi"], pi_grid, g.eff_churners_riskdep)
    _, _, net = econ(ch, nt, ar, draw["s"], draw["m"], draw["L"], c_pct=draw["c_pct"])
    _, _, net_rd = econ(chr_, nt, ar, draw["s"], draw["m"], draw["L"], c_pct=draw["c_pct"])
    mc_net[a] = net
    for scen, v in [("uniform save rate", net), ("risk-dependent save rate", net_rd)]:
        mc_rows.append(dict(approach=APPROACHES[a], scenario=scen, median_net=np.median(v), p10_net=np.percentile(v, 10),
                            p90_net=np.percentile(v, 90), p_net_gt0=(v > 0).mean(), mean_net=v.mean()))
mc = pd.DataFrame(mc_rows)
pair = pd.DataFrame([dict(comparison="B - D net (paired draws)", median=np.median(mc_net["B"] - mc_net["D"]),
                          p10=np.percentile(mc_net["B"] - mc_net["D"], 10),
                          p90=np.percentile(mc_net["B"] - mc_net["D"], 90),
                          p_B_gt_D=(mc_net["B"] > mc_net["D"]).mean())])
save_table(mc, "05_montecarlo_summary", index=False)
save_table(pair, "05_montecarlo_B_vs_D", index=False)

# ---- decision rule (Sprint 1-4 Part B), applied mechanically --------------------------------------------------
u = mc[mc.scenario == "uniform save rate"].set_index("approach")
bB, bD = u.loc[APPROACHES["B"]], u.loc[APPROACHES["D"]]
winner = "B" if bB.median_net >= bD.median_net else "D"
overlap = (bB.p10_net <= bD.p90_net) and (bD.p10_net <= bB.p90_net)
rd = mc[mc.scenario == "risk-dependent save rate"].set_index("approach")
winner_rd = "B" if rd.loc[APPROACHES["B"], "median_net"] >= rd.loc[APPROACHES["D"], "median_net"] else "D"
final = "B" if overlap else winner
decision = pd.DataFrame([dict(rule1_higher_median=winner, rule2_bands_overlap=overlap, recommended=final,
                              riskdep_higher_median=winner_rd, riskdep_reverses=winner_rd != winner)])
save_table(decision, "05_decision", index=False)

# ---- tornado: winning approach, k = 10% ----------------------------------------------------------------------------
zb = {p: summarize(final, K10, p) for p in [INPUTS["pi"]["value"], INPUTS["pi"]["low"], INPUTS["pi"]["high"],
                                             INPUTS["pi_wide"]["low"], INPUTS["pi_wide"]["high"]]}


def net_at(pi=B_["pi"], s=B_["s"], m=B_["m"], L=B_["L"], c_pct=B_["c_pct"], c_flat=None):
    z = zb[pi]
    return econ(z["exp_churners"], z["n_targeted"], z["arpu_targeted"], s, m, L, c_pct=c_pct, c_flat=c_flat)[2]


base_net = net_at()
tor = []
for name, lab, kw in [("pi", "π, real monthly churn (carrier range 0.92–0.94%)", "pi"),
                      ("pi_wide", "π, Company-A range (0.5–2.0%)", "pi"),
                      ("s", "Save rate s (5–30%)", "s"), ("m", "Margin m (35.3–55.3%)", "m"),
                      ("L", "Months protected L (6–24)", "L"), ("c_pct", "Offer cost (5–20% of ARPU × 12)", "c_pct"),
                      ("c_flat", "Offer cost, flat (\\$25–\\$100 one-off)", "c_flat")]:
    lo, hi = INPUTS[name]["low"], INPUTS[name]["high"]
    tor.append(dict(input=lab, source=INPUTS[name]["source"], low_value=lo, high_value=hi,
                    net_at_low=net_at(**{kw: lo}), net_at_high=net_at(**{kw: hi}), base_net=base_net))
tor = pd.DataFrame(tor)
tor["swing"] = (tor.net_at_high - tor.net_at_low).abs()
tor = tor.sort_values("swing")
save_table(tor, "05_tornado", index=False)
save_table(pd.DataFrame([{**{"input": k_}, **v} for k_, v in INPUTS.items()]), "05_inputs", index=False)

pd.set_option("display.float_format", lambda v: f"{v:,.4f}")
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
print(f"S2-derived save rate = ({S2_CONTROL} - {S2_TREATED}) / {S2_CONTROL} = {S2_SAVE:.4f}")
print("\n== ROI base case ==")
print(roi.to_string(index=False))
print("\n== Monte Carlo (k = 10%, 10,000 draws) ==")
print(mc.to_string(index=False))
print(pair.to_string(index=False))
print("\n== Decision ==")
print(decision.to_string(index=False))
print("\n== Tornado (approach", final, ") ==")
print(tor.to_string(index=False))

# ---- figures ---------------------------------------------------------------------------------------------------------
plt = setup_plot()
COL = {"A": "#eda100", "B": C_STAY, "D": C_3}
fig, ax = plt.subplots(figsize=(9.5, 5.4))
ss = np.linspace(0, 1, 201)
r10 = roi[roi.k_share == 0.10].set_index("approach")
for a in ["A", "B", "D"]:
    r = r10.loc[APPROACHES[a]]
    net = r.exp_churners * ss * r.arpu_targeted * r.margin * r.L_months - r.cost
    ax.plot(ss * 100, net / 1e3, color=COL[a], lw=2, ls="--" if a == "A" else "-",
            label=f"{APPROACHES[a]} (break-even s = {r.breakeven_s:.0%})")
ax.axhline(0, color=INK2, lw=1)
ax.axvline(S2_SAVE * 100, color=INK2, lw=1, ls=":")
ax.text(S2_SAVE * 100 + 1, ax.get_ylim()[0] * 0.05, f"S2-derived s = {S2_SAVE:.1%}", color=INK2, fontsize=10, va="top")
ax.set_xlabel("Save rate s: share of contacted would-be churners kept (%)", fontsize=12)
ax.set_ylabel("Net value per monthly campaign (\\$ thousand)", fontsize=12)
ax.set_xlim(0, 100)
ax.legend(fontsize=10, loc="center right")
ax.set_title("At k = 10% (10,000 contacts per 100,000 customers), no approach breaks even\n"
             f"even at a 100% save rate (π = 0.93%, margin 45.3%, L = 12 months, offer = 1.2 × monthly ARPU)",
             fontsize=12)
ax.tick_params(labelsize=11)
savefig(fig, "05_breakeven")

fig, ax = plt.subplots(figsize=(10, 5.2))
yy = np.arange(len(tor))
for i, (_, r) in enumerate(tor.iterrows()):
    lo, hi = sorted([r.net_at_low, r.net_at_high])
    ax.barh(i, (hi - base_net) / 1e3, left=base_net / 1e3, color=C_STAY, height=0.6, zorder=2)
    ax.barh(i, (lo - base_net) / 1e3, left=base_net / 1e3, color=C_CHURN, height=0.6, zorder=2)
ax.axvline(base_net / 1e3, color=INK, lw=1)
ax.axvline(0, color=INK2, lw=1, ls=":")
ax.set_yticks(yy)
ax.set_yticklabels(tor.input, fontsize=10.5)
ax.set_xlabel("Net value per monthly campaign (\\$ thousand); blue = better end, orange = worse end", fontsize=11)
ax.set_title(f"Offer cost dominates net value ({APPROACHES[final]}, k = 10%, base −\\${-base_net/1e3:,.0f}k);\n"
             "dotted line = break-even, which no single-input swing reaches", fontsize=12)
savefig(fig, "05_tornado")

print(f"\nTOTAL RUNTIME: {time.perf_counter() - T0:.1f} s")
