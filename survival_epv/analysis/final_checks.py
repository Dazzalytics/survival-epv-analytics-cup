"""Final robustness checks for the coverage edition.
1. Leave-one-game-out stability of the 10-game headline results (mismatch hunting, closeout slope and break-even,
   10-game switch finishing gap).
2. Multiple-testing correction (Benjamini-Hochberg) across every claim tested in the report.
3. Team effect vs switch effect: do switching defenses hold shooters below shot quality on shots that do NOT follow a
   switch? Within-team comparison of switch vs non-switch shots.
Outputs: outputs/final_checks_summary.json; figure c_final_checks.
"""
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import norm, spearmanr
import config as C
from src.data import load_all_events

OUT, FIG = C.OUT_DIR, C.FIG_DIR; rng = np.random.default_rng(51); R = {}
E = load_all_events(); M = pd.read_pickle(f"{OUT}/chances.pkl").set_index("cid")
COV = {"ice": "ice/blitz", "blitz": "ice/blitz"}

# ---------- shared tables ----------
K = E["picks"]; K = K[K.chanceId.isin(M.index)].copy(); K["cov"] = K.bhrDefType.replace(COV); K["cid"] = K.chanceId
PI = pd.concat([E["posts"], E["isolations"]])[["chanceId", "startFrame"]]
first_pi = PI.groupby("chanceId").startFrame.apply(list).to_dict()
K["later"] = [100.0 if any(f > fr for f in first_pi.get(c, [])) else 0.0 for c, fr in zip(K.chanceId, K.frame)]
SH = E["shots"].sort_values("startFrame").groupby("chanceId").tail(1).set_index("chanceId")
D = M[M.sq.notna() & ~M.fouled.astype(bool) & ~M.heave.fillna(False).astype(bool)].copy()
D = D.join(SH[["defTeamId"]]); D["gap"] = (D.made.astype(float) - D.sq / 100) * 100
lastcov = K.sort_values("frame").groupby("chanceId").tail(1).set_index("chanceId")["cov"]
D["cov"] = D.index.map(lastcov).fillna("no pick"); D["gid"] = D.gid.astype(int)
S = pd.read_pickle(f"{OUT}/frames_eval.pkl").sort_values(["cid", "frame"])
fr = {c: g.frame.values for c, g in S.groupby("cid")}; ep = {c: g.epv.values for c, g in S.groupby("cid")}
vterm = M.v_rb.to_dict(); dec = M.dec.to_dict(); rows = []
for r in E["closeouts"][E["closeouts"].chanceId.isin(M.index) & E["closeouts"].touchDistance.notna()].itertuples():
    f = fr.get(r.chanceId)
    if f is None: continue
    i0 = np.searchsorted(f, r.touchFrame - 0.4 * C.FPS, side="right") - 1
    if i0 < 0: continue
    f1 = r.touchFrame + 2 * C.FPS; term = f1 >= dec[r.chanceId]
    e1 = vterm[r.chanceId] if term else ep[r.chanceId][min(np.searchsorted(f, f1), len(f) - 1)]
    rows.append(dict(cid=r.chanceId, gid=int(r.gid), dist=float(r.touchDistance), d=float(e1 - ep[r.chanceId][i0])))
CO = pd.DataFrame(rows); CO = CO[(CO.dist >= 6) & (CO.dist <= 18)]

def hunting(k): return k[k["cov"] == "switch"].later.mean() - k[k["cov"] == "over"].later.mean()
def rule(c):
    b = np.polyfit(c.dist, c.d, 1); return b[0] * 100, -b[1] / b[0]
def sgap(d): return d[d["cov"] == "switch"].gap.mean() - d[d["cov"] == "over"].gap.mean()

# ---------- 1. leave one game out ----------
full = dict(hunting=hunting(K), slope=rule(CO)[0], break_even=rule(CO)[1], switch_gap=sgap(D))
lo = []
for g in sorted(K.gid.unique()):
    s, be = rule(CO[CO.gid != g])
    lo.append(dict(game=int(g), hunting=hunting(K[K.gid != g]), slope=s, break_even=be, switch_gap=sgap(D[D.gid != g]),
                   n_switch_picks=int(((K.gid == g) & (K["cov"] == "switch")).sum())))
LO = pd.DataFrame(lo)
R["leave_one_game_out"] = dict(full=full, rows=LO.round(3).to_dict(orient="records"),
                               range={k: [float(LO[k].min()), float(LO[k].max())] for k in ["hunting", "slope", "break_even", "switch_gap"]})

# ---------- 2. Benjamini-Hochberg across all claims ----------
def p_ci(est, lo_, hi_):                    # two-sided p from a 95% interval (normal approximation)
    se = (hi_ - lo_) / 3.92; return float(2 * (1 - norm.cdf(abs(est) / se))) if se > 0 else 0.0
X = json.load(open(f"{OUT}/coverage_extensions_summary.json")); RB = json.load(open(f"{OUT}/coverage_robust_summary.json"))
F = json.load(open(f"{OUT}/finishing_layer_summary.json")); MC = json.load(open(f"{OUT}/coverage_mechanism_summary.json"))
sw = RB["season"]["within"]["switch_minus_over"]; un = RB["season"]["within"]["under_minus_over"]
claims = [  # (section, claim, estimate, lo, hi, p-override)
    ("1.1", "Under − over: rim share of outcome mix", -3.6, -4.4, -2.8, None),
    ("1.1", "Under − over: three-point share of outcome mix", 5.0, 3.9, 6.2, None),
    ("1.1", "Switch − over: rim share of outcome mix", -2.1, -3.5, -0.3, None),
    ("1.1", "Season, same handler: under − over handler points per pick", 0.074, 0.032, 0.112, None),
    ("1.1", "Season, same handler: switch − over points incl. assists", -0.100, -0.166, -0.033, None),
    ("1.2", "10 games: switch − over shot quality allowed", *X["A_shotmaking_by_coverage"]["switch_minus_over"]["sq100"], None),
    ("1.2", "10 games: switch − over FG − shot quality", *RB["ipw"]["raw"]["gap"][:3], RB["permutation"]["gap"]["p"]),
    ("1.3", "Closeout: distance per SD", *X["B_closeout_speed"]["dEPV_joint"]["per_sd_distance"], None),
    ("1.3", "Closeout: approach speed per SD", *X["B_closeout_speed"]["dEPV_joint"]["per_sd_speed"], None),
    ("1.3", "Closeout rule: value per foot", *[v * 100 for v in MC["closeout_rule"]["per_ft"]], None),
    ("1.5", "Switch − over: closest defender is a big", *MC["switch_mechanism"]["switch_minus_over"]["def_big"], None),
    ("1.5", "Switch − over: heavy contest", *MC["switch_mechanism"]["switch_minus_over"]["heavy"], None),
    ("1.6", "Switch − over: post-up or isolation follows", *RB["ipw"]["raw"]["later"][:3], RB["permutation"]["later"]["p"]),
    ("1.6", "Switch − over: chance value", *MC["after_pick"]["switch_minus_over"]["v"], None),
    ("1.7", "Season, same handler: switch − over FG%", sw["fg"]["est"] * 100, sw["fg"]["lo"] * 100, sw["fg"]["hi"] * 100, None),
    ("1.7", "Season, same handler: switch − over FG% at own mix", sw["fg_minus_mix"]["est"] * 100, sw["fg_minus_mix"]["lo"] * 100, sw["fg_minus_mix"]["hi"] * 100, None),
    ("1.7", "Season, same handler: switch − over 2-pt FG%", sw["fg2"]["est"] * 100, sw["fg2"]["lo"] * 100, sw["fg2"]["hi"] * 100, None),
    ("1.7", "Season, same handler: under − over FG% at own mix", un["fg_minus_mix"]["est"] * 100, un["fg_minus_mix"]["lo"] * 100, un["fg_minus_mix"]["hi"] * 100, None),
    ("1.7", "Hunting, weighted for team, spot, clock, roles", *RB["ipw"]["later"], None),
    ("1.8", "Attack within 3 s − hunt: chance value", *RB["attack_minus_hunt"]["v"][:3], None),
    ("1.9", "Finishing: big contesting a jumper", *[F["ladder"]["M2 + big contesting"]["terms"]["big_jump"][k] for k in ["pp", "pp_lo", "pp_hi"]], None),
    ("1.9", "Finishing: switch term", *[F["ladder"]["M3 + after a switch"]["terms"]["switch"][k] for k in ["pp", "pp_lo", "pp_hi"]], None),
    ("1.9", "Finish-aware value: switch − over", *F["switch_minus_over_value"]["v_fa3"], None),
]
T = pd.DataFrame([dict(section=s, claim=c, est=e, lo=l, hi=h, p=(po if po is not None else p_ci(e, l, h))) for s, c, e, l, h, po in claims])
T = T.sort_values("p").reset_index(drop=True); m = len(T); q = np.minimum.accumulate((T.p * m / (np.arange(m) + 1))[::-1])[::-1]
T["q"] = np.minimum(q, 1); T["survives"] = T.q < 0.05
R["bh"] = dict(n_tests=m, n_survive=int(T.survives.sum()), table=T.round(4).to_dict(orient="records"))

# ---------- 3. team effect vs switch effect ----------
sr = K.groupby(["gid", "defTeamId"])["cov"].apply(lambda c: (c == "switch").mean()).rename("switch_rate")
npick = K.groupby(["gid", "defTeamId"]).size().rename("picks")
TG = []
for (g, t), d in D.groupby(["gid", "defTeamId"]):
    ns = d[d["cov"] != "switch"]; s_ = d[d["cov"] == "switch"]
    TG.append(dict(gid=g, team=t, switch_rate=float(sr.get((g, t), np.nan)), picks=int(npick.get((g, t), 0)),
                   gap_nonswitch=float(ns.gap.mean()), n_nonswitch=int(len(ns)), gap_switch=float(s_.gap.mean()) if len(s_) else np.nan, n_switch=int(len(s_))))
TG = pd.DataFrame(TG).dropna(subset=["switch_rate"])
rho, p = spearmanr(TG.switch_rate, TG.gap_nonswitch)
bs = []
for _ in range(2000):
    k = rng.integers(0, len(TG), len(TG)); bs.append(spearmanr(TG.switch_rate.values[k], TG.gap_nonswitch.values[k])[0])
# within-team: switch shots vs the same defense's non-switch shots (and vs its over shots)
W = TG[TG.n_switch >= 3].copy(); W["diff"] = W.gap_switch - W.gap_nonswitch; w = W.n_switch.values
est = float(np.average(W["diff"], weights=w)); bsw = []
for _ in range(2000):
    k = rng.integers(0, len(W), len(W)); bsw.append(np.average(W["diff"].values[k], weights=w[k]))
# shot-level: switch indicator with defense-team-game fixed effects (demeaned)
Dd = D.copy(); Dd["key"] = Dd.gid.astype(str) + "_" + Dd.defTeamId.astype(str); Dd["sw"] = (Dd["cov"] == "switch").astype(float)
Dd = Dd[Dd["cov"].isin(["over", "switch", "under", "no pick", "ice/blitz"])]
dm = lambda c: Dd[c] - Dd.groupby("key")[c].transform("mean")
xs, ys = dm("sw").values, dm("gap").values; beta = float((xs * ys).sum() / (xs ** 2).sum())
cids = Dd.index.values; u = np.unique(cids); bfe = []
for _ in range(1000):
    ii = rng.integers(0, len(Dd), len(Dd)); bfe.append((xs[ii] * ys[ii]).sum() / (xs[ii] ** 2).sum())
R["team_effect"] = dict(team_games=int(len(TG)), corr_switch_rate_vs_nonswitch_gap=[float(rho), float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5)), float(p)],
                        within_team_switch_minus_nonswitch=[est, float(np.percentile(bsw, 2.5)), float(np.percentile(bsw, 97.5)), int(len(W))],
                        fixed_effects_switch_gap=[beta, float(np.percentile(bfe, 2.5)), float(np.percentile(bfe, 97.5))],
                        raw_switch_minus_nonswitch=float(D[D["cov"] == "switch"].gap.mean() - D[D["cov"] != "switch"].gap.mean()),
                        table=TG.round(3).to_dict(orient="records"))

# ---------- figure ----------
fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
x_ = np.arange(len(LO))
ax[0].plot(x_, LO.hunting, "o-", c="#7c3aed", label="hunting gap, switch − over (pts)"); ax[0].axhline(full["hunting"], c="#7c3aed", ls=":", lw=1)
ax[0].plot(x_, LO.switch_gap, "s-", c="#9ca3af", label="10-game FG − SQ gap, switch − over (pts)"); ax[0].axhline(full["switch_gap"], c="#9ca3af", ls=":", lw=1)
ax[0].axhline(0, c="k", lw=.6); ax[0].set_xticks(x_, [str(g) for g in LO.game], rotation=45, fontsize=7); ax[0].set(xlabel="game left out", title="Leave one game out: switch results")
ax[0].legend(frameon=False, fontsize=7); ax[0].spines[["top", "right"]].set_visible(False)
ax[1].plot(x_, LO.break_even, "o-", c="#c23b33"); ax[1].axhline(full["break_even"], c="#c23b33", ls=":", lw=1)
ax[1].set_xticks(x_, [str(g) for g in LO.game], rotation=45, fontsize=7); ax[1].set(xlabel="game left out", ylabel="break-even distance (ft)", title=f"Leave one game out: closeout break-even (slope {LO.slope.min():.1f}–{LO.slope.max():.1f} per 100 per ft)")
ax[1].set_ylim(7, 11); ax[1].spines[["top", "right"]].set_visible(False)
ax[2].scatter(TG.switch_rate * 100, TG.gap_nonswitch, s=TG.n_nonswitch * 1.5, c="#1d3f73", alpha=.7)
ax[2].axhline(0, c="k", lw=.6); ax[2].set(xlabel="defense's switch rate in the game (%)", ylabel="FG − shot quality on non-switch shots (pts)",
                                         title=f"Team effect? rank corr {rho:+.2f} (team-games = {len(TG)})"); ax[2].spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig(f"{FIG}/c_final_checks.png", bbox_inches="tight", dpi=130); plt.close()

json.dump(R, open(f"{OUT}/final_checks_summary.json", "w"), indent=1, default=str)
print(json.dumps({k: R[k] for k in ["leave_one_game_out"]}, indent=1, default=str)[:3000])
print(T[["section", "claim", "est", "p", "q", "survives"]].round(4).to_string())
print(json.dumps({k: v for k, v in R["team_effect"].items() if k != "table"}, indent=1))
