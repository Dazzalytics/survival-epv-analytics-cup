"""Coverage edition, robustness and coaching checks.
1. Season scale (293-game aggregates): within-handler FG% (2s, 3s, mix-adjusted) and pick outcome shares vs switch / over.
2. Who gets switched: splits by screener role; inverse-probability weighting (defense team, location, shot clock,
   screener and handler role); label-shuffle tests within game.
3. Coaching: attack the switch within 3 s vs hunt it; defenses that undo the mismatch (switch back / scram).
Outputs: outputs/coverage_robust_summary.json; figures c_season_switch, c_switch_robust, c_attack_vs_hunt.
"""
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
import config as C
from src.data import load_all_events

OUT, FIG = C.OUT_DIR, C.FIG_DIR; rng = np.random.default_rng(31); R = {}
E = load_all_events(); M = pd.read_pickle(f"{OUT}/chances.pkl").set_index("cid")
from src.roles import player_roles_map
role = player_roles_map()
COV = {"ice": "ice/blitz", "blitz": "ice/blitz"}

def boot(d, col, B=2000, grp="cid"):
    c = d.groupby(grp)[col].agg(["sum", "count"]); k = rng.integers(0, len(c), (B, len(c)))
    bs = c["sum"].values[k].sum(1) / c["count"].values[k].sum(1)
    return [float(d[col].mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), int(len(d))]
def dboot(a, b, col, B=4000):
    x, y = a[col].values.astype(float), b[col].values.astype(float)
    bs = x[rng.integers(0, len(x), (B, len(x)))].mean(1) - y[rng.integers(0, len(y), (B, len(y)))].mean(1)
    return [float(x.mean() - y.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), int(len(x)), int(len(y))]

# =============== 1. season scale ===============
from src.aliases import read_agg
pk = read_agg("acb_picksaggregates_20252026.csv")
pk = pk.groupby("player_id").sum(numeric_only=True)
def within(a, b, num, den, min_n=10, B=2000):
    """precision-weighted within-handler difference of rate num/den between coverage a and b"""
    na, nb = pk[den.format(a)], pk[den.format(b)]; ok = (na >= min_n) & (nb >= min_n)
    ra = pk[num.format(a)][ok] / na[ok]; rb = pk[num.format(b)][ok] / nb[ok]; w = 1 / (1 / na[ok] + 1 / nb[ok])
    d = (ra - rb).values; w = w.values; est = float((w * d).sum() / w.sum()); idx = np.arange(len(d)); bs = []
    for _ in range(B):
        k = rng.choice(idx, len(idx)); bs.append((w[k] * d[k]).sum() / w[k].sum())
    pooled = float(pk[num.format(a)][ok].sum() / na[ok].sum() - pk[num.format(b)][ok].sum() / nb[ok].sum())
    return dict(est=est, lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)), handlers=int(ok.sum()), pooled=pooled)
for c in ["over", "switch", "under"]:
    for k in ["", "_2pt", "_3pt"]:
        pk[f"fga{k}_vs_{c}"] = pk[f"handler_score{k}_vs_{c}"] + pk[f"handler_miss{k}_vs_{c}"]
    # mix-expected FG at the handler's own 2pt / 3pt FG% pooled over all coverages: isolates make rate from shot mix
    p2 = (pk.handler_score_2pt / (pk.handler_score_2pt + pk.handler_miss_2pt)).fillna(0)
    p3 = (pk.handler_score_3pt / (pk.handler_score_3pt + pk.handler_miss_3pt)).fillna(0)
    pk[f"xmade_vs_{c}"] = pk[f"fga_2pt_vs_{c}"] * p2 + pk[f"fga_3pt_vs_{c}"] * p3
    pk[f"mademinusx_vs_{c}"] = pk[f"handler_score_vs_{c}"] - pk[f"xmade_vs_{c}"]
    pk[f"shot3_vs_{c}"] = pk[f"fga_3pt_vs_{c}"]
S1 = {}
for a in ["switch", "under"]:
    S1[f"{a}_minus_over"] = dict(
        fg=within(a, "over", "handler_score_vs_{}", "fga_vs_{}"),
        fg2=within(a, "over", "handler_score_2pt_vs_{}", "fga_2pt_vs_{}"),
        fg3=within(a, "over", "handler_score_3pt_vs_{}", "fga_3pt_vs_{}"),
        fg_minus_mix=within(a, "over", "mademinusx_vs_{}", "fga_vs_{}"),
        three_share=within(a, "over", "shot3_vs_{}", "fga_vs_{}"),
        shot_taken=within(a, "over", "handler_shot_taken_vs_{}" if "handler_shot_taken_vs_over" in pk else "fga_vs_{}", "handler_picks_vs_{}"),
        no_outcome=within(a, "over", "handler_no_outcome_pick_vs_{}", "handler_picks_vs_{}", min_n=15),
        only_pass=within(a, "over", "handler_only_pass_pick_vs_{}", "handler_picks_vs_{}", min_n=15))
lg = {c: dict(fg=float(pk[f"handler_score_vs_{c}"].sum() / pk[f"fga_vs_{c}"].sum()), picks=int(pk[f"handler_picks_vs_{c}"].sum()),
              no_outcome=float(pk[f"handler_no_outcome_pick_vs_{c}"].sum() / pk[f"handler_picks_vs_{c}"].sum()),
              only_pass=float(pk[f"handler_only_pass_pick_vs_{c}"].sum() / pk[f"handler_picks_vs_{c}"].sum())) for c in ["over", "under", "switch"]}
R["season"] = dict(within=S1, league=lg)

# =============== 2. who gets switched ===============
K = E["picks"]; K = K[K.chanceId.isin(M.index)].copy(); K["cov"] = K.bhrDefType.replace(COV)
K["scr_role"] = K.screenerId.map(lambda p: role.get(p, "?")); K["bh_role"] = K.ballhandlerId.map(lambda p: role.get(p, "?"))
K["scr_big"] = np.where(K.scr_role == "big", "big screener", "guard/wing screener")
K["sc_band"] = pd.cut(K.shotClock, [-1, 8, 16, 30], labels=["0-8", "8-16", "16+"]).astype(str)
R["switch_rate_by_screener"] = {k: [float((g["cov"] == "switch").mean() * 100), int(len(g))] for k, g in K.groupby("scr_big")}
# rest of chance after each pick (same definitions as coverage_mechanism)
PI = pd.concat([E["posts"].assign(kind="post"), E["isolations"].assign(kind="iso")])[["chanceId", "startFrame", "ballhandlerId", "ballhandlerDefId", "kind"]]
pid = {c: g for c, g in PI.groupby("chanceId")}
def later(r):
    g = pid.get(r.chanceId); g = g[g.startFrame > r.frame] if g is not None else None
    return g if g is not None and len(g) else None
K["later"] = [100.0 if later(r) is not None else 0.0 for r in K.itertuples()]
K["v"] = M.loc[K.chanceId, "v_rb"].values; K["pts"] = M.loc[K.chanceId, "pts"].values; K["cid"] = K.chanceId
# shot after last pick
last = K.sort_values("frame").groupby("chanceId").tail(1)
SH = E["shots"]; SH = SH[SH.chanceId.isin(last.chanceId) & ~SH.fouled.astype(bool) & SH.shotQuality.notna()].sort_values("startFrame").groupby("chanceId").tail(1)
L2 = last.merge(SH[["chanceId", "shotQuality", "outcome"]], on="chanceId")
L2["gap"] = (L2.outcome.astype(float) - L2.shotQuality / 100) * 100
OS = K[K["cov"].isin(["over", "switch"])].copy(); OSL = L2[L2["cov"].isin(["over", "switch"])].copy()
split = {}
for k in ["big screener", "guard/wing screener"]:
    a, b = OS[(OS.scr_big == k)], OSL[(OSL.scr_big == k)]
    split[k] = dict(later=dboot(a[a["cov"] == "switch"], a[a["cov"] == "over"], "later"),
                    gap=dboot(b[b["cov"] == "switch"], b[b["cov"] == "over"], "gap"),
                    v=dboot(a[a["cov"] == "switch"], a[a["cov"] == "over"], "v"))
R["by_screener"] = split
# IPW: P(switch | defense team, location type, shot clock band, screener role, handler role) among over/switch picks
def ipw(D, ycol, B=300):
    X = pd.get_dummies(D[["defTeamId", "locationType", "sc_band", "scr_role", "bh_role"]].astype(str), drop_first=True, dtype=float).values
    t = (D["cov"] == "switch").values.astype(int); y = D[ycol].values.astype(float)
    def est(ii):
        lr = LogisticRegression(C=1.0, max_iter=2000).fit(X[ii], t[ii]); p = np.clip(lr.predict_proba(X[ii])[:, 1], .02, .98)
        tt, yy = t[ii], y[ii]; w0 = p / (1 - p)                         # ATT weights: switched picks vs re-weighted over picks
        return yy[tt == 1].mean() - np.sum(w0[tt == 0] * yy[tt == 0]) / np.sum(w0[tt == 0])
    base = est(np.arange(len(D))); cids = D.cid.values; u = np.unique(cids); idx = {c: np.where(cids == c)[0] for c in u}; bs = []
    for _ in range(B):
        bs.append(est(np.concatenate([idx[c] for c in rng.choice(u, len(u))])))
    return [float(base), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
R["ipw"] = dict(later=ipw(OS, "later"), v=ipw(OS, "v"), pts=ipw(OS, "pts"), gap=ipw(OSL, "gap"),
                raw=dict(later=dboot(OS[OS["cov"] == "switch"], OS[OS["cov"] == "over"], "later"), gap=dboot(OSL[OSL["cov"] == "switch"], OSL[OSL["cov"] == "over"], "gap")))
# label shuffle within game
def perm(D, col, B=2000):
    obs = D[D["cov"] == "switch"][col].mean() - D[D["cov"] == "over"][col].mean(); g = D.gid.values; lab = D["cov"].values.copy(); y = D[col].values; cnt = 0
    grp = [np.where(g == x)[0] for x in np.unique(g)]
    for _ in range(B):
        l2 = lab.copy()
        for ii in grp: l2[ii] = rng.permutation(lab[ii])
        d = y[l2 == "switch"].mean() - y[l2 == "over"].mean(); cnt += abs(d) >= abs(obs)
    return dict(obs=float(obs), p=float((cnt + 1) / (B + 1)))
R["permutation"] = dict(later=perm(OS, "later"), gap=perm(OSL, "gap"), v=perm(OS, "v"))

# =============== 3. coaching: attack now vs hunt; undoing the mismatch ===============
Mu = E["matchups"]; mu = {c: g for c, g in Mu.groupby("chanceId")}
SW = K[K["cov"] == "switch"].copy(); rows = []
for r in SW.itertuples():
    dec = M.at[r.chanceId, "dec"]; t_end = (dec - r.frame) / C.FPS
    g = later(r); hunt = g is not None
    quick = (t_end <= 3.0) and not hunt
    m = mu.get(r.chanceId); undone = False; t_undo = np.nan
    if m is not None:
        mm = m[(m.startFrame >= r.frame + 0.5 * C.FPS) & (m.startFrame < dec)]
        # after the switch: handler should be guarded by s, screener by h. A different defender on either = undone
        bad = mm[((mm.offPlayerId == r.ballhandlerId) & (mm.defPlayerId != r.screenerDefId)) | ((mm.offPlayerId == r.screenerId) & (mm.defPlayerId != r.ballhandlerDefId))]
        if len(bad): undone = True; t_undo = float((bad.startFrame.min() - r.frame) / C.FPS)
    rows.append(dict(cid=r.chanceId, t_end=t_end, plan="attack within 3 s" if quick else ("hunt (post-up / isolation)" if hunt else "other, slower"),
                     undone=undone, t_undo=t_undo, v=float(M.at[r.chanceId, "v_rb"]), pts=float(M.at[r.chanceId, "pts"]),
                     scr_big=r.scr_big, sc=r.shotClock))
SWd = pd.DataFrame(rows)
R["attack_vs_hunt"] = {k: dict(v=boot(g, "v"), pts=boot(g, "pts"), share=float(len(g) / len(SWd)), t_end=float(g.t_end.median()), shot_clock=float(g.sc.median()))
                       for k, g in SWd.groupby("plan")}
R["attack_minus_hunt"] = dict(v=dboot(SWd[SWd.plan == "attack within 3 s"], SWd[SWd.plan == "hunt (post-up / isolation)"], "v"),
                              pts=dboot(SWd[SWd.plan == "attack within 3 s"], SWd[SWd.plan == "hunt (post-up / isolation)"], "pts"))
# baseline: same split for over picks (attack within 3 s vs slower) so the attack premium is not just "quick chances are better"
OV = K[K["cov"] == "over"].copy(); OV["t_end"] = (M.loc[OV.chanceId, "dec"].values - OV.frame.values) / C.FPS
OV["plan"] = np.where((OV.t_end <= 3) & (OV.later == 0), "attack within 3 s", np.where(OV.later > 0, "post-up / isolation", "other, slower"))
R["over_baseline"] = {k: dict(v=boot(g, "v"), share=float(len(g) / len(OV))) for k, g in OV.groupby("plan")}
R["undone"] = dict(share=float(SWd.undone.mean()), median_t=float(SWd.t_undo.median()),
                   hunt_rate={str(k): boot(g.assign(h=(g.plan == "hunt (post-up / isolation)").astype(float) * 100), "h") for k, g in SWd.groupby("undone")},
                   v={str(k): boot(g, "v") for k, g in SWd.groupby("undone")})

# =============== figures ===============
CO = {"over": "#2563eb", "switch": "#7c3aed", "under": "#ea580c"}
fig, ax = plt.subplots(1, 2, figsize=(12, 3.6))
items = [("fg", "FG%"), ("fg2", "2-pt FG%"), ("fg3", "3-pt FG%"), ("fg_minus_mix", "FG% vs own 2/3 mix"), ("three_share", "3-pt share of FGA")]
for j, a in enumerate(["switch", "under"]):
    v = S1[f"{a}_minus_over"]; y = np.arange(len(items))[::-1]
    for yy, (k, lab) in zip(y, items):
        e = v[k]; ax[j].errorbar(e["est"] * 100, yy, xerr=[[e["est"] * 100 - e["lo"] * 100], [e["hi"] * 100 - e["est"] * 100]], fmt="o", c=CO[a], capsize=3)
        ax[j].text(e["hi"] * 100 + .3, yy, f"{e['est'] * 100:+.1f}", va="center", fontsize=8)
    ax[j].set_yticks(y, [f"{lab} (h={v[k]['handlers']})" for k, lab in items], fontsize=8); ax[j].axvline(0, c="k", lw=.6)
    ax[j].set(title=f"Same handler: {a} minus over (percentage points)", xlabel="within-handler difference, 95% CI"); ax[j].spines[["top", "right"]].set_visible(False)
fig.suptitle("Season aggregates (293 games): handler shooting against each coverage", fontsize=10)
plt.tight_layout(); plt.savefig(f"{FIG}/c_season_switch.png", bbox_inches="tight", dpi=130); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(12, 3.6))
for j, (k, t) in enumerate([("later", "Post-up or isolation follows: switch − over (pts)"), ("gap", "FG% − shot quality: switch − over (pts)")]):
    rows_ = [("raw", R["ipw"]["raw"][k][:3]), ("weighted for team, spot, clock, roles", R["ipw"][k])] + \
            [(f"{s} only (n={split[s][k][3]}/{split[s][k][4]})", split[s][k][:3]) for s in ["big screener", "guard/wing screener"]]
    y = np.arange(len(rows_))[::-1]
    for yy, (lab, e) in zip(y, rows_):
        ax[j].errorbar(e[0], yy, xerr=[[e[0] - e[1]], [e[2] - e[0]]], fmt="o", c="#7c3aed", capsize=3); ax[j].text(e[2] + .5, yy, f"{e[0]:+.1f}", va="center", fontsize=8)
    ax[j].set_yticks(y, [l for l, _ in rows_], fontsize=8); ax[j].axvline(0, c="k", lw=.6); ax[j].set_title(t + f"\nshuffle test p = {R['permutation'][k]['p']:.3f}", fontsize=9.5)
    ax[j].spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig(f"{FIG}/c_switch_robust.png", bbox_inches="tight", dpi=130); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
pl = ["attack within 3 s", "other, slower", "hunt (post-up / isolation)"]
for j, k in enumerate(["v", "pts"]):
    m = [R["attack_vs_hunt"][p][k][0] for p in pl]; lo = [R["attack_vs_hunt"][p][k][1] for p in pl]; hi = [R["attack_vs_hunt"][p][k][2] for p in pl]
    ax[j].bar(range(3), m, color=["#16a34a", "#9ca3af", "#7c3aed"], alpha=.85); ax[j].errorbar(range(3), m, yerr=[np.subtract(m, lo), np.subtract(hi, m)], fmt="none", ecolor="#374151", capsize=4)
    for x_, v in enumerate(m): ax[j].text(x_, hi[x_] + .02, f"{v:.2f}", ha="center", fontsize=8)
    ax[j].set_xticks(range(3), [f"{p}\n({R['attack_vs_hunt'][p][k][3]}, {R['attack_vs_hunt'][p]['share'] * 100:.0f}%)" for p in pl], fontsize=8)
    ax[j].set_title("Chance value" if k == "v" else "Points scored", fontsize=10); ax[j].spines[["top", "right"]].set_visible(False)
fig.suptitle("After a switch: attack it right away or hunt the mismatch? (10 games, 218 switched picks)", fontsize=10)
plt.tight_layout(); plt.savefig(f"{FIG}/c_attack_vs_hunt.png", bbox_inches="tight", dpi=130); plt.close()

json.dump(R, open(f"{OUT}/coverage_robust_summary.json", "w"), indent=1, default=str)
def rd(o):
    if isinstance(o, dict): return {k: rd(v) for k, v in o.items()}
    if isinstance(o, list): return [rd(v) for v in o]
    return round(o, 3) if isinstance(o, float) else o
print(json.dumps(rd(R), indent=1))
