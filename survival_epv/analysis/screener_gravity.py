"""Screener gravity: does the screener's shooting threat change how his defender plays the pick, and does it matter?
A. Season (293 games): each screener's share of picks where his defender shows (vs drops soft) and switches,
   against his season three-point profile.
B. 10 tracked games: P(show | handler's defender goes over) by screener type, within the same defense.
C. Tracking: how far the screener's defender stays from the screener 1 s after the screen (gravity in feet).
D. Value: season screener points per pick vs show / soft by screener type; 10-game change in EPV across the pick.
Outputs: outputs/screener_gravity_summary.json; figure c_screener_gravity.
"""
import gzip, json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import spearmanr
import config as C
from src.data import load_all_events, tracking_frames
from src.aliases import read_agg, canon
OUT, FIG = C.OUT_DIR, C.FIG_DIR; rng = np.random.default_rng(61); R = {}

# ---------- screener shooting profile (season) ----------
S = read_agg("acb_shotsaggregates_20252026.csv").groupby("player_id")[["attempts", "three_attempts", "three_mades", "games_played"]].sum()
p0 = S.three_mades.sum() / S.three_attempts.sum()
S["three_rate"] = S.three_attempts / S.attempts.replace(0, np.nan)
S["three_pct_shrunk"] = (S.three_mades + 100 * p0) / (S.three_attempts + 100)
S["three_pg"] = S.three_attempts / S.games_played.replace(0, np.nan)
def stype(r):
    if r.three_attempts < 20: return "non-shooter"
    if r.three_attempts >= 40 and r.three_rate >= 0.30: return "shooter"
    return "occasional"
S["stype"] = S.apply(stype, axis=1)
ORDER = ["non-shooter", "occasional", "shooter"]; COL = {"non-shooter": "#9ca3af", "occasional": "#60a5fa", "shooter": "#7c3aed"}

# ---------- A. season: show vs soft share by screener ----------
P = read_agg("acb_picksaggregates_20252026.csv").groupby("player_id").sum(numeric_only=True)
P = P[(P.screener_picks_vs_show + P.screener_picks_vs_soft) >= 30].join(S, how="inner", rsuffix="_shots")
P["show_share"] = P.screener_picks_vs_show / (P.screener_picks_vs_show + P.screener_picks_vs_soft)
P["switch_share"] = P.screener_picks_vs_switch / P.screener_total_picks
P["pop3"] = (P.screener_score_3pt + P.screener_miss_3pt) / P.screener_total_picks
def wboot(d, col, w, B=2000):
    v, ww = d[col].values, d[w].values; est = float(np.average(v, weights=ww)); bs = []
    for _ in range(B):
        k = rng.integers(0, len(d), len(d)); bs.append(np.average(v[k], weights=ww[k]))
    return [est, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), int(len(d))]
P["n_ss"] = P.screener_picks_vs_show + P.screener_picks_vs_soft
A = {t: dict(show=wboot(P[P.stype == t], "show_share", "n_ss"), switch=wboot(P[P.stype == t], "switch_share", "screener_total_picks"),
             pop3_per_100=wboot(P[P.stype == t].assign(x=lambda d: d.pop3 * 100), "x", "screener_total_picks")) for t in ORDER if (P.stype == t).sum() >= 5}
rho = spearmanr(P.three_rate, P.show_share); rho2 = spearmanr(P.three_pg, P.show_share); rho3 = spearmanr(P.three_rate, P.switch_share)
def sdiff(a, b, col, w, B=4000):
    x, y = P[P.stype == a], P[P.stype == b]; bs = []
    for _ in range(B):
        i, j = rng.integers(0, len(x), len(x)), rng.integers(0, len(y), len(y))
        bs.append(np.average(x[col].values[i], weights=x[w].values[i]) - np.average(y[col].values[j], weights=y[w].values[j]))
    e = np.average(x[col], weights=x[w]) - np.average(y[col], weights=y[w])
    return [float(e), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
R["season"] = dict(n_screeners=int(len(P)), by_type=A, rho_three_rate_show=[float(rho[0]), float(rho[1])], rho_three_pg_show=[float(rho2[0]), float(rho2[1])],
                   rho_three_rate_switch=[float(rho3[0]), float(rho3[1])], shooter_minus_non_show=sdiff("shooter", "non-shooter", "show_share", "n_ss"),
                   shooter_minus_non_switch=sdiff("shooter", "non-shooter", "switch_share", "screener_total_picks"))
# value: screener points per pick vs show / soft by type (pooled within type)
V = {}
for t in ORDER:
    d = P[P.stype == t]
    if len(d) < 5: continue
    V[t] = {cv: float(d[f"screener_points_vs_{cv}"].sum() / d[f"screener_picks_vs_{cv}"].sum()) for cv in ["show", "soft", "switch"]}
    V[t].update({f"n_{cv}": int(d[f"screener_picks_vs_{cv}"].sum()) for cv in ["show", "soft", "switch"]})
R["season_value_screener_pts_per_pick"] = V
def _ppp(d, cv): return d[f"screener_points_vs_{cv}"].sum() / d[f"screener_picks_vs_{cv}"].sum()
def _stat(d):
    n, s_ = d[d.stype == "non-shooter"], d[d.stype == "shooter"]
    return [_ppp(n, "show") - _ppp(n, "soft"), _ppp(s_, "show") - _ppp(s_, "soft"), (_ppp(s_, "soft") - _ppp(n, "soft")) - (_ppp(s_, "show") - _ppp(n, "show"))]
_e = _stat(P); _bs = np.array([_stat(P.iloc[rng.integers(0, len(P), len(P))]) for _ in range(3000)])
R["season_drop_vs_show"] = {k: [float(_e[i]), float(np.percentile(_bs[:, i], 2.5)), float(np.percentile(_bs[:, i], 97.5))] for i, k in enumerate(["non_shooter_show_minus_soft", "shooter_show_minus_soft", "drop_penalty_for_shooters"])}

# ---------- B. 10 games: over picks, P(show) by screener type, within defense ----------
E = load_all_events(); K = E["picks"].copy(); K["stype"] = K.screenerId.map(lambda p: S.stype.get(canon(int(p)), "unknown"))
K["three_rate"] = K.screenerId.map(lambda p: S.three_rate.get(canon(int(p)), np.nan))
OV = K[(K.bhrDefType == "over") & K.scrDefType.isin(["show", "soft"]) & K.stype.isin(ORDER)].copy(); OV["show"] = (OV.scrDefType == "show").astype(float)
OV["key"] = OV.gid.astype(str) + "_" + OV.defTeamId.astype(str); OV["cid"] = OV.chanceId
def cboot(d, col, B=2000):
    c = d.groupby("cid")[col].agg(["sum", "count"]); k = rng.integers(0, len(c), (B, len(c))); bs = c["sum"].values[k].sum(1) / c["count"].values[k].sum(1)
    return [float(d[col].mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), int(len(d))]
B10 = {t: cboot(OV[OV.stype == t], "show") for t in ORDER if (OV.stype == t).sum() >= 15}
# within defense-team-game: shooter indicator demeaned
OV["sh"] = (OV.stype == "shooter").astype(float); dm = lambda c: OV[c] - OV.groupby("key")[c].transform("mean")
xs, ys = dm("sh").values, dm("show").values; beta = float((xs * ys).sum() / (xs ** 2).sum()); bb = []
for _ in range(2000):
    k = rng.integers(0, len(OV), len(OV)); bb.append((xs[k] * ys[k]).sum() / (xs[k] ** 2).sum())
SW = K[K.stype.isin(ORDER) & K.bhrDefType.isin(["over", "under", "switch"])].copy(); SW["sw"] = (SW.bhrDefType == "switch").astype(float); SW["cid"] = SW.chanceId
R["tracked_10g"] = dict(show_given_over=B10, within_defense_shooter_minus_other=[beta, float(np.percentile(bb, 2.5)), float(np.percentile(bb, 97.5))],
                        switch_rate={t: cboot(SW[SW.stype == t], "sw") for t in ORDER if (SW.stype == t).sum() >= 15})

# ---------- C. tracking gravity: screener's defender distance to screener / handler 1 s after the screen ----------
need = {}
for r in K.itertuples(): need.setdefault(int(r.gid), set()).update({int(r.frame) + 25})
pos = {}
for g, fs in need.items():
    for fi, r in tracking_frames(g, fs).items():
        pos[(g, fi)] = {p["playerId"]: p["xyz"][:2] for p in r["homePlayers"] + r["awayPlayers"]}
rows = []
for r in K.itertuples():
    q = pos.get((int(r.gid), int(r.frame) + 25))
    if not q or r.screenerDefId not in q or r.screenerId not in q or r.ballhandlerId not in q: continue
    sd, s_, h = np.array(q[r.screenerDefId]), np.array(q[r.screenerId]), np.array(q[r.ballhandlerId])
    rows.append(dict(cid=r.chanceId, stype=r.stype, cov=r.bhrDefType, scr=r.scrDefType, d_scr=float(np.linalg.norm(sd - s_)), d_hand=float(np.linalg.norm(sd - h)),
                     three_rate=r.three_rate))
G = pd.DataFrame(rows); Gn = G[G.stype.isin(ORDER) & (G["cov"] != "switch")]
R["tracking_gravity"] = {t: dict(d_screener=cboot(Gn[Gn.stype == t], "d_scr"), d_handler=cboot(Gn[Gn.stype == t], "d_hand")) for t in ORDER if (Gn.stype == t).sum() >= 15}
R["tracking_gravity"]["rho_three_rate_d_screener"] = [float(x) for x in spearmanr(Gn.three_rate, Gn.d_scr, nan_policy="omit")]

# ---------- D. 10-game EPV change across the pick by screener coverage and type ----------
FP = pd.read_csv(f"{OUT}/frame_predictions.csv.gz", usecols=["cid", "frame", "epv", "v_rb"])
fr = {c: g.frame.values for c, g in FP.groupby("cid")}; ep = {c: g.epv.values for c, g in FP.groupby("cid")}; vr = FP.groupby("cid").v_rb.first().to_dict()
rows = []
for r in K[(K.bhrDefType == "over") & K.scrDefType.isin(["show", "soft"]) & K.stype.isin(ORDER)].itertuples():
    f = fr.get(r.chanceId)
    if f is None: continue
    i0 = np.searchsorted(f, r.frame - 10, side="right") - 1
    if i0 < 0: continue
    f1 = r.frame + 50; term = f1 > f[-1]
    e1 = vr[r.chanceId] if term else ep[r.chanceId][np.searchsorted(f, f1)]
    rows.append(dict(cid=r.chanceId, stype=r.stype, scr=r.scrDefType, d=float(e1 - ep[r.chanceId][i0])))
DV = pd.DataFrame(rows)
R["dEPV_over_by_scr"] = {f"{t} | {s}": cboot(DV[(DV.stype == t) & (DV.scr == s)], "d") for t in ORDER for s in ["show", "soft"] if ((DV.stype == t) & (DV.scr == s)).sum() >= 15}

# ---------- figure ----------
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ts = [t for t in ORDER if t in A]; x = np.arange(len(ts))
m = [A[t]["show"][0] * 100 for t in ts]; lo = [A[t]["show"][1] * 100 for t in ts]; hi = [A[t]["show"][2] * 100 for t in ts]
ax[0].bar(x, m, color=[COL[t] for t in ts]); ax[0].errorbar(x, m, yerr=[np.subtract(m, lo), np.subtract(hi, m)], fmt="none", ecolor="#374151", capsize=4)
for xx, v, h in zip(x, m, hi): ax[0].text(xx, h + 1.5, f"{v:.0f}%", ha="center", fontsize=9)
ax[0].set_xticks(x, [f"{t}\n({A[t]['show'][3]} screeners)" for t in ts]); ax[0].set(ylabel="% of show + soft picks where his defender shows", title="Season (293 games): screener's defender shows")
t10 = [t for t in ORDER if t in B10]; x2 = np.arange(len(t10))
m2 = [B10[t][0] * 100 for t in t10]; lo2 = [B10[t][1] * 100 for t in t10]; hi2 = [B10[t][2] * 100 for t in t10]
ax[1].bar(x2, m2, color=[COL[t] for t in t10]); ax[1].errorbar(x2, m2, yerr=[np.subtract(m2, lo2), np.subtract(hi2, m2)], fmt="none", ecolor="#374151", capsize=4)
for xx, v, h in zip(x2, m2, hi2): ax[1].text(xx, h + 1.5, f"{v:.0f}%", ha="center", fontsize=9)
ax[1].set_xticks(x2, [f"{t}\n(n={B10[t][3]})" for t in t10]); ax[1].set(title="10 games: shows, when h goes over")
tg = [t for t in ORDER if t in R["tracking_gravity"]]; x3 = np.arange(len(tg))
for j, (k, lab, hatch) in enumerate([("d_screener", "from the screener", ""), ("d_handler", "from the handler", "//")]):
    m3 = [R["tracking_gravity"][t][k][0] for t in tg]; lo3 = [R["tracking_gravity"][t][k][1] for t in tg]; hi3 = [R["tracking_gravity"][t][k][2] for t in tg]
    xx3 = x3 + (j - .5) * .38
    ax[2].bar(xx3, m3, width=.36, color=[COL[t] for t in tg], hatch=hatch, edgecolor="white", label=lab)
    ax[2].errorbar(xx3, m3, yerr=[np.subtract(m3, lo3), np.subtract(hi3, m3)], fmt="none", ecolor="#374151", capsize=3)
    for xv, v, h in zip(xx3, m3, hi3): ax[2].text(xv, h + .2, f"{v:.1f}", ha="center", fontsize=8)
ax[2].set_xticks(x3, [f"{t}\n(n={R['tracking_gravity'][t]['d_screener'][3]})" for t in tg]); ax[2].set_ylim(0, 12)
ax[2].set(ylabel="feet", title="1 s after the screen: s's distance (ft)\nfrom the screener (solid) and the handler (hatched)")
for a in ax: a.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig(f"{FIG}/c_screener_gravity.png", bbox_inches="tight", dpi=130); plt.close()
json.dump(R, open(f"{OUT}/screener_gravity_summary.json", "w"), indent=1, default=str)
def rd(o):
    if isinstance(o, dict): return {k: rd(v) for k, v in o.items()}
    if isinstance(o, list): return [rd(v) for v in o]
    return round(o, 3) if isinstance(o, float) else o
print(json.dumps(rd(R), indent=1))
