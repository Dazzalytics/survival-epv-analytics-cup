"""Coverage edition, mechanism checks.
1. Why finishing drops after switches: contest at release (SkillCorner contestLevel, closestDefDist), shot type, and who
   contests (role of the closest defender), with FG - shotQuality within contest levels.
2. The whole chance after the pick: post-ups / isolations later in the chance and whether they target the switch
   mismatch; chance points by coverage.
3. Closeout coaching rule: value per foot of distance at the catch and the break-even distance; team view.
Outputs: outputs/coverage_mechanism_summary.json; figures c_switch_mechanism, c_after_pick, c_closeout_rule.
"""
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import config as C
from src.data import load_all_events, load_game_data

OUT, FIG = C.OUT_DIR, C.FIG_DIR; rng = np.random.default_rng(21); R = {}
E = load_all_events(); M = pd.read_pickle(f"{OUT}/chances.pkl").set_index("cid")
from src.roles import player_roles_map
role = player_roles_map()
COV = {"ice": "ice/blitz", "blitz": "ice/blitz"}; CV = ["over", "under", "switch"]
COL = {"over": "#2563eb", "under": "#ea580c", "switch": "#7c3aed"}

def boot(d, col, B=2000):
    c = d.groupby("cid")[col].agg(["sum", "count"]); k = rng.integers(0, len(c), (B, len(c)))
    bs = c["sum"].values[k].sum(1) / c["count"].values[k].sum(1)
    return [float(d[col].mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), int(len(d))]
def dboot(a, b, col, B=4000):
    x, y = a[col].values.astype(float), b[col].values.astype(float)
    bs = x[rng.integers(0, len(x), (B, len(x)))].mean(1) - y[rng.integers(0, len(y), (B, len(y)))].mean(1)
    return [float(x.mean() - y.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]

# ---------- pick -> chance's shot (same linkage as coverage_extensions) ----------
K = E["picks"]; K = K[K.chanceId.isin(M.index)].copy(); K["cov"] = K.bhrDefType.replace(COV)
last = K.sort_values("frame").groupby("chanceId").tail(1).set_index("chanceId")
SH = E["shots"].copy(); SH = SH[SH.chanceId.isin(last.index)].sort_values("startFrame").groupby("chanceId").tail(1)
SH = SH[~SH.fouled.astype(bool)].copy(); SH["cid"] = SH.chanceId
SH = SH.join(last[["cov", "ballhandlerId", "screenerId", "ballhandlerDefId", "screenerDefId"]], on="cid")
SH = SH[SH["cov"].isin(CV) & SH.shotQuality.notna()].copy()
SH["made"] = SH.outcome.astype(str).str.upper().isin(["MADE", "TRUE", "1", "FGM"]) | (SH.outcome == True)
if SH.made.mean() < .2 or SH.made.mean() > .8:            # fall back to chances table
    SH["made"] = M.loc[SH.cid, "made"].values
SH["made"] = SH.made.astype(float); SH["sq"] = SH.shotQuality / 100; SH["gap"] = (SH.made - SH.sq) * 100
SH["heavy"] = SH.contestLevel.isin(["plus", "blocked"]).astype(float) * 100
SH["open_"] = SH.contestLevel.isin(["open"]).astype(float) * 100
SH["cns"] = SH.catchAndShoot.fillna(False).astype(float) * 100
SH["three_"] = SH.three.astype(float) * 100
SH["def_big"] = SH.closestDefId.map(lambda p: role.get(p) == "big").astype(float) * 100
SH["shooter_pick"] = np.where(SH.shooterId == SH.ballhandlerId, "handler", np.where(SH.shooterId == SH.screenerId, "screener", "teammate"))
# after a switch the handler's original defender guards the screener and vice versa
SH["def_is_switched_big"] = ((SH["cov"] == "switch") & (SH.shooterId == SH.ballhandlerId) & (SH.closestDefId == SH.screenerDefId)).astype(float) * 100
A = {}
for cv in CV:
    g = SH[SH["cov"] == cv]
    A[cv] = {k: boot(g, k) for k in ["sq", "gap", "closestDefDist", "heavy", "open_", "cns", "three_", "def_big"]}
    A[cv]["shooter"] = g.shooter_pick.value_counts(normalize=True).round(3).to_dict()
    A[cv]["contest_mix"] = g.contestLevel.value_counts(normalize=True).round(3).to_dict()
sw, ov = SH[SH["cov"] == "switch"], SH[SH["cov"] == "over"]
R["switch_mechanism"] = dict(by_cov=A, switch_minus_over={k: dboot(sw, ov, k) for k in ["sq", "gap", "closestDefDist", "heavy", "open_", "def_big"]}, n=int(len(SH)))
# FG - SQ within contest levels (does the switch gap survive holding the contest level fixed?)
lv = ["open", "light", "average", "plus"]
W = {}
for l in lv:
    a, b = sw[sw.contestLevel == l], ov[ov.contestLevel == l]
    if len(a) >= 10 and len(b) >= 10: W[l] = dict(switch=boot(a, "gap"), over=boot(b, "gap"))
# contest-standardised gap: reweight switch shots to the over contest mix
mix = ov.contestLevel.value_counts(normalize=True)
gs = sw.groupby("contestLevel").gap.mean().reindex(mix.index)
R["switch_mechanism"]["gap_within_contest"] = W
R["switch_mechanism"]["switch_gap_at_over_contest_mix"] = float((gs * mix).sum() / mix[gs.notna()].sum())
# does SQ price the contest? SQ and FG by contest level, all shots after picks
R["switch_mechanism"]["sq_fg_by_contest"] = {l: [float(SH[SH.contestLevel == l].sq.mean() * 100), float(SH[SH.contestLevel == l].made.mean() * 100), int((SH.contestLevel == l).sum())] for l in lv + ["blocked"]}

fig, ax = plt.subplots(1, 4, figsize=(16, 3.7))
for j, (who, c) in enumerate([("over", COL["over"]), ("switch", COL["switch"])]):
    ks = [l for l in lv if l in W]; m = [W[l][who][0] for l in ks]; lo = [W[l][who][1] for l in ks]; hi = [W[l][who][2] for l in ks]
    xs = np.arange(len(ks)) + (j - .5) * .25
    ax[3].errorbar(xs, m, yerr=[np.subtract(m, lo), np.subtract(hi, m)], fmt="o", c=c, capsize=3, label=who)
ax[3].axhline(0, c="k", lw=.6); ax[3].set_xticks(range(len(ks)), [f"{l}\n(sw {W[l]['switch'][3]})" for l in ks]); ax[3].legend(frameon=False, fontsize=7)
ax[3].set_title("FG% − shot quality, same contest level", fontsize=10); ax[3].spines[["top", "right"]].set_visible(False)
for i, (k, t) in enumerate([("closestDefDist", "Closest defender at release (ft)"), ("heavy", "Heavily contested or blocked (%)"), ("def_big", "Closest defender is a big (%)")]):
    m = [A[c][k][0] for c in CV]; lo = [A[c][k][1] for c in CV]; hi = [A[c][k][2] for c in CV]
    ax[i].errorbar(range(3), m, yerr=[np.subtract(m, lo), np.subtract(hi, m)], fmt="none", ecolor="#374151", capsize=4)
    ax[i].scatter(range(3), m, c=[COL[c] for c in CV], s=60, zorder=3)
    for x_, v in enumerate(m): ax[i].annotate(f"{v:.1f}", (x_, v), xytext=(8, 0), textcoords="offset points", va="center", fontsize=8)
    ax[i].set_xticks(range(3), [f"{c}\n(n={A[c][k][3]})" for c in CV]); ax[i].set_title(t, fontsize=10); ax[i].spines[["top", "right"]].set_visible(False)
fig.suptitle("The shot after the chance's last pick: how it is contested, by coverage (10 games, SkillCorner shot events)", fontsize=10)
plt.tight_layout(); plt.savefig(f"{FIG}/c_switch_mechanism.png", bbox_inches="tight", dpi=130); plt.close()

# ---------- 2. the whole chance after the pick ----------
P = E["posts"].assign(kind="post"); I = E["isolations"].assign(kind="iso")
PI = pd.concat([P, I])[["chanceId", "startFrame", "ballhandlerId", "ballhandlerDefId", "kind"]]
pid = {c: g for c, g in PI.groupby("chanceId")}
K2 = K[K["cov"].isin(CV)].copy(); rows = []
for r in K2.itertuples():
    g = pid.get(r.chanceId); later = g[g.startFrame > r.frame] if g is not None else None
    hit = later is not None and len(later) > 0
    hunt = False
    if hit and r.cov == "switch":   # big (screener) posts the small defender, or handler isolates the big who switched onto him
        hunt = bool(((later.ballhandlerId == r.screenerId) & (later.ballhandlerDefId == r.ballhandlerDefId)).any() |
                    ((later.ballhandlerId == r.ballhandlerId) & (later.ballhandlerDefId == r.screenerDefId)).any())
    rows.append(dict(cid=r.chanceId, cov=r.cov, later=float(hit) * 100, hunt=float(hunt) * 100,
                     post=float(hit and (later.kind == "post").any()) * 100, iso=float(hit and (later.kind == "iso").any()) * 100,
                     v=float(M.at[r.chanceId, "v_rb"]), pts=float(M.at[r.chanceId, "pts"])))
AP = pd.DataFrame(rows)
B2 = {cv: {k: boot(AP[AP["cov"] == cv], k) for k in ["later", "post", "iso", "hunt", "v", "pts"]} for cv in CV}
R["after_pick"] = dict(by_cov=B2, switch_minus_over={k: dboot(AP[AP["cov"] == "switch"], AP[AP["cov"] == "over"], k) for k in ["later", "post", "iso", "v", "pts"]},
                       n=int(len(AP)))
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
for i, (k, t) in enumerate([("later", "A post-up or isolation follows in the chance (%)"), ("v", "Chance value (noise-reduced points)")]):
    m = [B2[c][k][0] for c in CV]; lo = [B2[c][k][1] for c in CV]; hi = [B2[c][k][2] for c in CV]
    ax[i].bar(range(3), m, color=[COL[c] for c in CV], alpha=.85)
    ax[i].errorbar(range(3), m, yerr=[np.subtract(m, lo), np.subtract(hi, m)], fmt="none", ecolor="#374151", capsize=4)
    for x_, v in enumerate(m): ax[i].text(x_, hi[x_], f"{v:.2f}" if k == "v" else f"{v:.1f}", ha="center", va="bottom", fontsize=8)
    ax[i].set_xticks(range(3), [f"{c}\n(n={B2[c][k][3]})" for c in CV]); ax[i].set_title(t, fontsize=10); ax[i].spines[["top", "right"]].set_visible(False)
    if k == "v": ax[i].set_ylim(0.9, 1.3)
sh = B2["switch"]["hunt"][0]
fig.suptitle(f"After the pick: the rest of the chance (10 games). After a switch, {sh:.1f}% of picks lead to a post-up or isolation against the mismatch.", fontsize=10)
plt.tight_layout(); plt.savefig(f"{FIG}/c_after_pick.png", bbox_inches="tight", dpi=130); plt.close()

# ---------- 3. closeout coaching rule ----------
co = E["closeouts"]; S = pd.read_pickle(f"{OUT}/frames_eval.pkl").sort_values(["cid", "frame"])
fr = {c: g.frame.values for c, g in S.groupby("cid")}; ep = {c: g.epv.values for c, g in S.groupby("cid")}
vterm = M.v_rb.to_dict(); dec = M.dec.to_dict(); rows = []
for r in co[co.chanceId.isin(M.index) & co.touchDistance.notna()].itertuples():
    f = fr.get(r.chanceId)
    if f is None: continue
    i0 = np.searchsorted(f, r.touchFrame - 0.4 * C.FPS, side="right") - 1
    if i0 < 0: continue
    f1 = r.touchFrame + 2 * C.FPS; term = f1 >= dec[r.chanceId]
    e1 = vterm[r.chanceId] if term else ep[r.chanceId][min(np.searchsorted(f, f1), len(f) - 1)]
    rows.append(dict(cid=r.chanceId, team=r.defTeamId, dist=float(r.touchDistance), d=float(e1 - ep[r.chanceId][i0])))
CO = pd.DataFrame(rows)
def fit(d):
    X = np.c_[np.ones(len(d)), d.dist.values]; return np.linalg.lstsq(X, d.d.values, rcond=None)[0]
mid = CO[(CO.dist >= 6) & (CO.dist <= 18)]
b = fit(mid); cids = mid.cid.unique(); bs = []
for _ in range(2000):
    s_ = mid.set_index("cid").loc[rng.choice(cids, len(cids))].reset_index(); bs.append(fit(s_))
bs = np.array(bs); be = -bs[:, 0] / bs[:, 1]
R["closeout_rule"] = dict(n=int(len(mid)), per_ft=[float(b[1]), float(np.percentile(bs[:, 1], 2.5)), float(np.percentile(bs[:, 1], 97.5))],
                          break_even_ft=[float(-b[0] / b[1]), float(np.percentile(be, 2.5)), float(np.percentile(be, 97.5))],
                          share_beyond_12ft=float((CO.dist > 12).mean()))
names = {}
for g in C.GAME_IDS:
    gd = load_game_data(g)
    for sd in ["homeTeam", "awayTeam"]: names[gd[sd]["id"] if "id" in gd[sd] else gd[sd].get("teamId")] = gd[sd].get("name", gd[sd].get("teamName"))
T = []
for t, g in CO.groupby("team"):
    if len(g) < 15: continue
    late = (g.dist > 12).astype(float) * 100; g = g.assign(late=late)
    T.append(dict(team=names.get(t, str(t)), n=int(len(g)), dist=boot(g, "dist"), late=boot(g, "late"), d=boot(g, "d")))
R["closeout_rule"]["teams"] = sorted(T, key=lambda x: x["dist"][0])
fig, ax = plt.subplots(1, 2, figsize=(12, 3.9), gridspec_kw=dict(width_ratios=[1.1, 1]))
bins = np.arange(4, 20, 2); cb = pd.cut(CO.dist, bins); gm = CO.groupby(cb, observed=True).d.agg(["mean", "size"])
xm = [iv.mid for iv in gm.index]
ax[0].scatter(xm, gm["mean"], s=gm["size"] * 1.2, c="#c23b33", alpha=.8, label="mean ΔEPV per 2-ft bin (size = n)")
xx = np.linspace(6, 18, 50); ax[0].plot(xx, b[0] + b[1] * xx, c="#1d3f73", lw=2, label=f"fit 6–18 ft: {b[1] * 100:+.1f} per 100 closeouts per ft")
ax[0].axhline(0, c="k", lw=.6); ax[0].axvline(-b[0] / b[1], c="#6b7280", ls="--", lw=1)
ax[0].text(-b[0] / b[1] + .3, -0.12, f"break-even ≈ {-b[0] / b[1]:.1f} ft", fontsize=8, color="#374151")
ax[0].set(xlabel="defender distance at the catch (ft)", ylabel="ΔEPV across the closeout (pts)", title="Every foot late costs the defense"); ax[0].legend(frameon=False, fontsize=7, loc="upper left")
TT = R["closeout_rule"]["teams"]; y = np.arange(len(TT))
ax[1].errorbar([t["dist"][0] for t in TT], y, xerr=[[t["dist"][0] - t["dist"][1] for t in TT], [t["dist"][2] - t["dist"][0] for t in TT]], fmt="o", c="#1d3f73", capsize=2)
ax[1].set_yticks(y, [f"{t['team']} (n={t['n']})" for t in TT], fontsize=7); ax[1].axvline(-b[0] / b[1], c="#6b7280", ls="--", lw=1)
ax[1].set(xlabel="mean defender distance at the catch (ft)", title="Team defenses (descriptive; most teams have 1–2 games)")
for a in ax: a.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig(f"{FIG}/c_closeout_rule.png", bbox_inches="tight", dpi=130); plt.close()

json.dump(R, open(f"{OUT}/coverage_mechanism_summary.json", "w"), indent=1, default=str)
def rd(o):
    if isinstance(o, dict): return {k: rd(v) for k, v in o.items()}
    if isinstance(o, list): return [rd(v) for v in o]
    return round(o, 3) if isinstance(o, float) else o
print(json.dumps(rd(R), indent=1))
