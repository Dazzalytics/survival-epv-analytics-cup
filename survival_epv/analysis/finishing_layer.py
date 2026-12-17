"""Finishing layer: adjust SkillCorner shotQuality (shooter-blind, pre-release) for context the look misses.
logit P(make) = logit(SQ) + o_shooter + b_big_rim*[big contester, rim/paint] + b_big_jump*[big contester, jumper]
                + b_switch*[after a switch] (+ catch-and-shoot, late clock in M4)
Shooter skill is a fixed offset from the season aggregates; estimated terms have Normal(0, 0.25) priors (MAP).
Ladder M0..M4, leave-one-game-out evaluation, chance bootstrap of terms, calibration by coverage, season check,
and finish-aware chance values by coverage (cheap path: re-score the chance-ending shot only).
Outputs: outputs/finishing_layer_summary.json, outputs/finishing_layer_shots.csv; figures c_finishing_terms, c_finishing_calib.
"""
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.special import expit, logit
import config as C
from src.data import load_all_events

OUT, FIG = C.OUT_DIR, C.FIG_DIR; rng = np.random.default_rng(41); R = {}
E = load_all_events(); M = pd.read_pickle(f"{OUT}/chances.pkl")
CONST = json.load(open(f"{OUT}/constants.json")); VPUT, FT, FR = CONST["v_putback"], CONST["ft_pct"], CONST["foul_make_ratio"]
from src.roles import player_roles_map
role = player_roles_map()
PRIOR_SD = 0.25

# ---------- shots: chance-ending shot with SQ, plus shot-event fields ----------
D = M[M.sq.notna() & ~M.heave.fillna(False).astype(bool)].copy()
ev = E["shots"].sort_values("startFrame").groupby("chanceId").tail(1).set_index("chanceId")
D = D.join(ev[["closestDefId", "catchAndShoot", "shotClock", "contestLevel"]], on="cid")
D["x"] = (D.sq / 100).clip(0.01, 0.99); D["k"] = np.where(D.three.astype(bool), 3, 2); D["y"] = D.made.astype(float)
D["fouled"] = D.fouled.astype(bool); D["zone"] = D.zone.astype(int)
# shooter skill: shrunk season FG minus league FG in the zone (same beta prior as the skill layer)
from src.aliases import read_agg, canon
A = read_agg("acb_shotsaggregates_20252026.csv")
ZC = {0: "zone_restricted_area", 1: "zone_paint_non_ra", 2: "zone_mid_range", 3: "zone_corner_3", 4: "zone_above_break_3"}
A = A.groupby("player_id")[[f"{v}_{x}" for v in ZC.values() for x in ["attempts", "mades"]]].sum(); SK = {}
for z, col in ZC.items():
    n, yv = A[f"{col}_attempts"].astype(float), A[f"{col}_mades"].astype(float); p0 = yv.sum() / n.sum(); ok = n >= 20
    vb = max(float(np.var(yv[ok] / n[ok]) - np.mean(p0 * (1 - p0) / n[ok])), 1e-5); n0 = p0 * (1 - p0) / vb - 1
    SK[z] = ((yv + n0 * p0) / (n + n0) - p0).to_dict()
D["skill"] = [SK[z].get(canon(int(p)), 0.0) if not pd.isna(p) else 0.0 for p, z in zip(D.shooterId, D.zone)]
D["o_shooter"] = logit((D.x + D.skill).clip(0.01, 0.99)) - logit(D.x)
D["big"] = D.closestDefId.map(lambda p: role.get(p) == "big").astype(float)
D["rimz"] = D.zone.isin([0, 1]).astype(float)
D["big_rim"] = D.big * D.rimz; D["big_jump"] = D.big * (1 - D.rimz)
# coverage of the chance's last pick (if any)
K = E["picks"]; K = K[K.chanceId.isin(D.cid)].copy(); K["cov"] = K.bhrDefType.replace({"ice": "ice/blitz", "blitz": "ice/blitz"})
lastcov = K.sort_values("frame").groupby("chanceId").tail(1).set_index("chanceId")["cov"]
D["cov"] = D.cid.map(lastcov).fillna("no pick"); D["switch"] = (D["cov"] == "switch").astype(float)
D["cns"] = D.catchAndShoot.fillna(False).astype(float); D["late"] = (D.shotClock.fillna(24) < 4).astype(float)
FIT = D[~D.fouled].copy()
LADDER = {"M0 shot quality": ([], False), "M1 + shooter skill": ([], True), "M2 + big contesting": (["big_rim", "big_jump"], True),
          "M3 + after a switch": (["big_rim", "big_jump", "switch"], True), "M4 + catch-and-shoot, late clock": (["big_rim", "big_jump", "switch", "cns", "late"], True)}

def fit(d, terms, shooter):
    off = logit(d.x.values) + (d.o_shooter.values if shooter else 0); y = d.y.values
    if not terms: return np.zeros(0)
    X = d[terms].values
    def nlp(b):
        eta = off + X @ b; return -np.sum(y * eta - np.logaddexp(0, eta)) + np.sum(b ** 2) / (2 * PRIOR_SD ** 2)
    def grad(b):
        p = expit(off + X @ b); return -X.T @ (y - p) + b / PRIOR_SD ** 2
    return minimize(nlp, np.zeros(len(terms)), jac=grad, method="L-BFGS-B").x
def pred(d, terms, shooter, b, apply=None):
    eta = logit(d.x.values) + (d.o_shooter.values if shooter else 0)
    for t, bb in zip(terms, b):
        if apply is None or t in apply: eta = eta + d[t].values * bb
    return expit(eta)

# ---------- ladder: full-sample fit, LOGO evaluation, bootstrap ----------
lad = {}
for name, (terms, sh) in LADDER.items():
    b = fit(FIT, terms, sh); oof = np.zeros(len(FIT))
    for g in FIT.gid.unique():
        tr, te = FIT.gid != g, FIT.gid == g; oof[te.values] = pred(FIT[te], terms, sh, fit(FIT[tr], terms, sh))
    y = FIT.y.values; ll = float(-np.mean(y * np.log(oof) + (1 - y) * np.log(1 - oof))); br = float(np.mean((oof - y) ** 2))
    cids = FIT.cid.values; bs = []
    if terms:
        for _ in range(500):
            ii = rng.integers(0, len(FIT), len(FIT)); bs.append(fit(FIT.iloc[ii], terms, sh))
        bs = np.array(bs)
    p_at = lambda bb: float(expit(logit(0.42) + bb) - 0.42) * 100            # pp at a league-average look
    lad[name] = dict(logo_logloss=ll, logo_brier=br,
                     terms={t: dict(logit=float(b[i]), lo=float(np.percentile(bs[:, i], 2.5)), hi=float(np.percentile(bs[:, i], 97.5)),
                                    pp=p_at(b[i]), pp_lo=p_at(np.percentile(bs[:, i], 2.5)), pp_hi=p_at(np.percentile(bs[:, i], 97.5)),
                                    n=int(FIT[t].sum())) for i, t in enumerate(terms)})
    FIT[f"p_{name[:2]}"] = pred(FIT, terms, sh, b); D[f"p_{name[:2]}"] = pred(D, terms, sh, b)
    lad[name]["b"] = b.tolist()
R["ladder"] = lad
base = lad["M0 shot quality"]["logo_logloss"]
for k in lad: lad[k]["logloss_gain_vs_M0"] = base - lad[k]["logo_logloss"]

# ---------- calibration by coverage and zone: FG - predicted ----------
def cal(col):
    out = {}
    for c in ["over", "under", "switch", "no pick"]:
        g = FIT[FIT["cov"] == c]; r = (g.y - g[col]) * 100
        cc = pd.DataFrame(dict(cid=g.cid, r=r)).groupby("cid").r.agg(["sum", "count"]); kk = rng.integers(0, len(cc), (2000, len(cc)))
        bs = cc["sum"].values[kk].sum(1) / cc["count"].values[kk].sum(1)
        out[c] = [float(r.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), int(len(g))]
    return out
R["calibration_by_coverage"] = {m: cal(f"p_{m}") for m in ["M0", "M1", "M2", "M3"]}
R["calibration_by_zone"] = {m: {int(z): float(((g.y - g[f"p_{m}"]) * 100).mean()) for z, g in FIT.groupby("zone")} for m in ["M0", "M2"]}
# how much of the switch gap the contester term explains
sw, ov = FIT[FIT["cov"] == "switch"], FIT[FIT["cov"] == "over"]
gap = lambda col: float(((sw.y - sw[col]).mean() - (ov.y - ov[col]).mean()) * 100)
R["switch_gap"] = {m: gap(f"p_{m}") for m in ["M0", "M1", "M2"]}
R["switch_gap"]["big_share"] = dict(switch=float(sw.big.mean()), over=float(ov.big.mean()),
                                    big_rim_switch=float(sw.big_rim.mean()), big_rim_over=float(ov.big_rim.mean()))
# season check: predicted shift in FG after a switch vs over from the contester terms alone (pp), compared with -5.3 / -7.1
b2 = dict(zip(LADDER["M2 + big contesting"][0], lad["M2 + big contesting"]["b"]))
def shift(g): return (pred(g, ["big_rim", "big_jump"], True, [b2["big_rim"], b2["big_jump"]]) - pred(g, [], True, [])).mean() * 100
R["season_check"] = dict(predicted_switch_minus_over_pp=float(shift(sw) - shift(ov)), observed_season_within_handler_mix_adj=-5.3, observed_season_within_handler=-7.1)

# ---------- finish-aware shot and chance values (cheap path) ----------
# look value (current): shot_value from SQ. Finish-aware: SQ + contester terms (+ switch, M3 variant); shooter skill excluded.
def shot_value(d, xa):
    nf = ~d.fouled.values; x = d.x.values; k = d.k.values
    p_or = np.where(nf, (d.shot_value.values - x * k) / ((1 - x) * VPUT), 0).clip(0, 1)
    xf = FR * xa
    return np.where(nf, xa * k + (1 - xa) * p_or * VPUT, xf * (k + FT) + (1 - xf) * k * FT)
b3 = dict(zip(LADDER["M3 + after a switch"][0], lad["M3 + after a switch"]["b"]))
xa2 = pred(D, ["big_rim", "big_jump"], False, [b2["big_rim"], b2["big_jump"]])
xa3 = pred(D, ["big_rim", "big_jump", "switch"], False, [b3["big_rim"], b3["big_jump"], b3["switch"]])
D["v_look"] = D.v_rb; D["v_fa2"] = D.v_rb + (shot_value(D, xa2) - D.shot_value); D["v_fa3"] = D.v_rb + (shot_value(D, xa3) - D.shot_value)
D["x_adj2"], D["x_adj3"] = xa2, xa3
# chance value by coverage for all chances with a pick (non-shot chances unchanged)
Mv = M.set_index("cid")[["v_rb", "gid"]].copy(); Mv["v_fa2"] = Mv.v_rb; Mv["v_fa3"] = Mv.v_rb
Mv.loc[D.cid, "v_fa2"] = D.v_fa2.values; Mv.loc[D.cid, "v_fa3"] = D.v_fa3.values
KK = E["picks"]; KK = KK[KK.chanceId.isin(Mv.index)].copy(); KK["cov"] = KK.bhrDefType.replace({"ice": "ice/blitz", "blitz": "ice/blitz"})
KK = KK.join(Mv[["v_rb", "v_fa2", "v_fa3"]], on="chanceId"); KK["cid"] = KK.chanceId
def dboot(a, b, col, B=4000):
    x, y = a[col].values, b[col].values
    bs = x[rng.integers(0, len(x), (B, len(x)))].mean(1) - y[rng.integers(0, len(y), (B, len(y)))].mean(1)
    return [float(x.mean() - y.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
cv = {}
for c in ["over", "under", "switch"]:
    g = KK[KK["cov"] == c]; cv[c] = {v: float(g[v].mean()) for v in ["v_rb", "v_fa2", "v_fa3"]}; cv[c]["n"] = int(len(g))
R["chance_value_by_coverage"] = cv
R["switch_minus_over_value"] = {v: dboot(KK[KK["cov"] == "switch"], KK[KK["cov"] == "over"], v) for v in ["v_rb", "v_fa2", "v_fa3"]}
R["under_minus_over_value"] = {v: dboot(KK[KK["cov"] == "under"], KK[KK["cov"] == "over"], v) for v in ["v_rb", "v_fa2", "v_fa3"]}
R["n_fit"] = int(len(FIT)); R["n_all"] = int(len(D))
D[["cid", "gid", "shooterId", "zone", "cov", "fouled", "y", "x", "skill", "big", "x_adj2", "x_adj3", "v_look", "v_fa2", "v_fa3"]].to_csv(f"{OUT}/finishing_layer_shots.csv", index=False)

# ---------- figures ----------
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
show = [("M2 + big contesting", "big_rim", "Big contesting, rim/paint"), ("M2 + big contesting", "big_jump", "Big contesting, jumper"),
        ("M3 + after a switch", "switch", "After a switch (M3)"), ("M4 + catch-and-shoot, late clock", "cns", "Catch-and-shoot (M4)"),
        ("M4 + catch-and-shoot, late clock", "late", "Shot clock < 4 s (M4)")]
y = np.arange(len(show))[::-1]
for yy, (m, t, lab) in zip(y, show):
    e = lad[m]["terms"][t]; ax[0].errorbar(e["pp"], yy, xerr=[[e["pp"] - e["pp_lo"]], [e["pp_hi"] - e["pp"]]], fmt="o", c="#7c3aed", capsize=3)
    ax[0].text(e["pp_hi"] + .4, yy, f"{e['pp']:+.1f} (n={e['n']})", va="center", fontsize=8)
ax[0].set_yticks(y, [s[2] for s in show], fontsize=8); ax[0].axvline(0, c="k", lw=.6)
ax[0].set(xlabel="change in make probability at a 42% look (pp), 95% CI", title="Finishing adjustments on top of shot quality + shooter skill"); ax[0].spines[["top", "right"]].set_visible(False)
ms = list(lad); g_ = [lad[m]["logloss_gain_vs_M0"] * 1000 for m in ms]
ax[1].barh(np.arange(len(ms))[::-1], g_, color=["#9ca3af", "#2563eb", "#7c3aed", "#7c3aed", "#7c3aed"])
for i, v in zip(np.arange(len(ms))[::-1], g_): ax[1].text(v + (0.05 if v >= 0 else -0.05), i, f"{v:+.2f}", va="center", ha="left" if v >= 0 else "right", fontsize=8)
ax[1].set_yticks(np.arange(len(ms))[::-1], ms, fontsize=8); ax[1].axvline(0, c="k", lw=.6)
ax[1].set(xlabel="held-out log-loss gain vs shot quality alone (×1000)", title="Leave-one-game-out fit"); ax[1].spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig(f"{FIG}/c_finishing_terms.png", bbox_inches="tight", dpi=130); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(12, 3.6))
covs = ["over", "under", "switch", "no pick"]; colm = {"M0": "#9ca3af", "M1": "#2563eb", "M2": "#7c3aed", "M3": "#4c1d95"}
for j, m in enumerate(["M0", "M1", "M2", "M3"]):
    c_ = R["calibration_by_coverage"][m]; xs = np.arange(len(covs)) + (j - 1.5) * .18
    ax[0].errorbar(xs, [c_[c][0] for c in covs], yerr=[[c_[c][0] - c_[c][1] for c in covs], [c_[c][2] - c_[c][0] for c in covs]], fmt="o", c=colm[m], capsize=2, label=m, ms=4)
ax[0].axhline(0, c="k", lw=.6); ax[0].set_xticks(range(len(covs)), [f"{c}\n(n={R['calibration_by_coverage']['M0'][c][3]})" for c in covs])
ax[0].set(ylabel="FG% − predicted (pp)", title="Calibration by coverage of the chance's last pick"); ax[0].legend(frameon=False, fontsize=7, ncol=4); ax[0].spines[["top", "right"]].set_visible(False)
vs = [("v_rb", "look value (SQ)"), ("v_fa2", "finish-aware (+ big contesting)"), ("v_fa3", "finish-aware (+ switch term)")]
for j, (v, lab) in enumerate(vs):
    e = R["switch_minus_over_value"][v]; ax[1].errorbar(e[0], 2 - j, xerr=[[e[0] - e[1]], [e[2] - e[0]]], fmt="o", c=["#9ca3af", "#7c3aed", "#4c1d95"][j], capsize=3)
    ax[1].text(e[2] + .005, 2 - j, f"{e[0]:+.3f}", va="center", fontsize=8)
ax[1].set_yticks([2, 1, 0], [l for _, l in vs], fontsize=8); ax[1].axvline(0, c="k", lw=.6)
ax[1].set(xlabel="chance value, switch − over (points per chance)", title="Does the switch cost the offense once finishing is priced?"); ax[1].spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig(f"{FIG}/c_finishing_calib.png", bbox_inches="tight", dpi=130); plt.close()

json.dump(R, open(f"{OUT}/finishing_layer_summary.json", "w"), indent=1, default=str)
def rd(o):
    if isinstance(o, dict): return {k: rd(v) for k, v in o.items()}
    if isinstance(o, list): return [rd(v) for v in o]
    return round(o, 4) if isinstance(o, float) else o
print(json.dumps(rd({k: v for k, v in R.items()}), indent=1))
