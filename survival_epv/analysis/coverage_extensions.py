"""Coverage edition: three new checks.
A. Shot quality allowed and shot-making by coverage (pick -> the chance's shot), with a shooter-skill control
   from the season aggregates (SkillCorner shotQuality is shooter-agnostic).
B. Closeouts: closing speed vs static distance at the catch, for the value of the closeout (dEPV) and for
   shot-making on the shot that follows (FG - shotQuality).
Outputs: outputs/coverage_extensions_summary.json; figures c_shotmaking_by_coverage, c_closeout_speed.
"""
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import spearmanr
import config as C
from src.data import load_all_events

OUT, FIG = C.OUT_DIR, C.FIG_DIR; rng = np.random.default_rng(11); R = {}
M = pd.read_pickle(f"{OUT}/chances.pkl").set_index("cid")
S = pd.read_pickle(f"{OUT}/frames_eval.pkl").sort_values(["cid", "frame"])
E = load_all_events()
COV = {"ice": "ice/blitz", "blitz": "ice/blitz"}
COLS = {"over": "#2563eb", "under": "#ea580c", "switch": "#7c3aed", "ice/blitz": "#6b7280"}

def cboot(d, col, B=2000, grp="cid"):
    """mean with a chance/cluster bootstrap 95% CI"""
    c = d.groupby(grp)[col].agg(["sum", "count"]); k = rng.integers(0, len(c), (B, len(c)))
    bs = c["sum"].values[k].sum(1) / c["count"].values[k].sum(1)
    return float(d[col].mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), int(len(d))

# ---------- season shooter skill: shrunk FG by zone minus league FG (same beta prior as the skill layer) ----------
from src.aliases import read_agg, canon
A = read_agg("acb_shotsaggregates_20252026.csv")
ZC = {0: "zone_restricted_area", 1: "zone_paint_non_ra", 2: "zone_mid_range", 3: "zone_corner_3", 4: "zone_above_break_3"}
A = A.groupby("player_id")[[f"{v}_{x}" for v in ZC.values() for x in ["attempts", "mades"]]].sum()
SK = pd.DataFrame(index=A.index)
for z, col in ZC.items():
    n, y = A[f"{col}_attempts"].astype(float), A[f"{col}_mades"].astype(float); p0 = y.sum() / n.sum(); ok = n >= 20
    vb = max(float(np.var(y[ok] / n[ok]) - np.mean(p0 * (1 - p0) / n[ok])), 1e-5); n0 = p0 * (1 - p0) / vb - 1
    SK[z] = (y + n0 * p0) / (n + n0) - p0                     # shooter's FG above league in this zone

def skill(pid, z):
    try: return float(SK.at[canon(int(pid)), int(z)])
    except (KeyError, ValueError, TypeError): return 0.0

# ---------- A. shot quality allowed and shot-making by coverage ----------
K = E["picks"]; K = K[K.chanceId.isin(M.index)].copy(); K["cov"] = K.bhrDefType.replace(COV)
K = K.sort_values("frame").groupby("chanceId").tail(1)            # last pick before the chance's shot
s = M.loc[K.chanceId]
for c_ in ["sq", "made", "fouled", "zone", "shooterId", "heave"]: K[c_] = s[c_].values
D = K[K.sq.notna() & ~K.fouled.astype(bool) & ~K.heave.fillna(False).astype(bool) & (K["cov"] != "none")].copy()
D["cid"] = D.chanceId; D["sq"] = D.sq / 100; D["made"] = D.made.astype(float)
D["skill"] = [skill(p, z) for p, z in zip(D.shooterId, D.zone)]
D["gap"] = (D.made - D.sq) * 100; D["gap_adj"] = (D.made - D.sq - D.skill) * 100
D["sq100"] = D.sq * 100; D["skill100"] = D.skill * 100
A_ = {}
for cv in ["over", "under", "switch", "ice/blitz"]:
    g = D[D["cov"] == cv]
    if len(g) < 10: continue
    A_[cv] = {k: cboot(g, k) for k in ["sq100", "gap", "skill100", "gap_adj"]}
    A_[cv]["fg"] = float(g.made.mean() * 100)
def dboot(a, b, col, B=4000):
    x, y = a[col].values, b[col].values
    bs = x[rng.integers(0, len(x), (B, len(x)))].mean(1) - y[rng.integers(0, len(y), (B, len(y)))].mean(1)
    return [float(x.mean() - y.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
sw, ov, un = (D[D["cov"] == k] for k in ["switch", "over", "under"])
R["A_shotmaking_by_coverage"] = dict(by_cov=A_, switch_minus_over={k: dboot(sw, ov, k) for k in ["sq100", "gap", "gap_adj"]},
                                     under_minus_over={k: dboot(un, ov, k) for k in ["sq100", "gap", "gap_adj"]}, n=int(len(D)))

fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
cvs = [c for c in ["over", "under", "switch"] if c in A_]; x = np.arange(len(cvs))
for i, (k, t, yl) in enumerate([("sq100", "Shot quality allowed", "mean shotQuality (%)"),
                                 ("gap", "FG% − shot quality", "percentage points"),
                                 ("gap_adj", "FG% − shot quality − shooter's season skill", "percentage points")]):
    m = [A_[c][k][0] for c in cvs]; lo = [A_[c][k][1] for c in cvs]; hi = [A_[c][k][2] for c in cvs]
    ax[i].errorbar(x, m, yerr=[np.subtract(m, lo), np.subtract(hi, m)], fmt="none", ecolor="#374151", capsize=4)
    ax[i].scatter(x, m, c=[COLS[c] for c in cvs], s=60, zorder=3)
    for xx, mm in zip(x, m): ax[i].annotate(f"{mm:+.1f}" if k != "sq100" else f"{mm:.1f}", (xx, mm), xytext=(8, 0), textcoords="offset points", va="center", fontsize=8)
    ax[i].set_xticks(x, [f"{c}\n(n={A_[c][k][3]})" for c in cvs]); ax[i].set_title(t, fontsize=10); ax[i].set_ylabel(yl, fontsize=8)
    if k != "sq100": ax[i].axhline(0, c="k", lw=.6)
    ax[i].spines[["top", "right"]].set_visible(False)
fig.suptitle("Shot after the chance's last pick, by the coverage of the ball screen (10 games, shots without a foul; chance bootstrap 95% CI)", fontsize=10)
plt.tight_layout(); plt.savefig(f"{FIG}/c_shotmaking_by_coverage.png", bbox_inches="tight", dpi=130); plt.close()

# ---------- B. closeouts: closing speed vs distance ----------
co = E["closeouts"].copy(); co = co[co.chanceId.isin(M.index) & co.touchDistance.notna()].copy()
co["cid"] = co.chanceId
fr = {c: g.frame.values for c, g in S.groupby("cid")}; cl = {c: g.b_h_close.values for c, g in S.groupby("cid")}
ep = {c: g.epv.values for c, g in S.groupby("cid")}
vterm = M.v_rb.to_dict(); dec = M.dec.to_dict()
rows = []
for r in co.itertuples():
    f = fr.get(r.cid)
    if f is None: continue
    j = np.searchsorted(f, r.touchFrame)                 # first sampled frame at or after the catch
    if j >= len(f) or f[j] - r.touchFrame > C.SAMPLE_STEP: continue
    i0 = max(np.searchsorted(f, r.touchFrame - 0.4 * C.FPS, side="right") - 1, 0)
    f1 = r.touchFrame + 2.0 * C.FPS; term = f1 >= dec[r.cid]
    e1 = vterm[r.cid] if term else ep[r.cid][min(np.searchsorted(f, f1), len(f) - 1)]
    t_after = max((r.endFrame - r.touchFrame) / C.FPS, 0.04)
    t_app = (r.touchFrame - r.startFrame) / C.FPS          # closeout start -> catch (SkillCorner closeout event)
    sp_app = (r.startDistance - r.touchDistance) / t_app if (t_app >= 0.2 and not pd.isna(r.startDistance)) else np.nan
    rows.append(dict(cid=r.cid, gid=r.gid, dist=float(r.touchDistance), speed=float(sp_app), speed_frame=float(cl[r.cid][j]),
                     d_epv=float(e1 - ep[r.cid][i0]), closed_after=float((r.touchDistance - r.endDistance) / t_after),
                     shooter=r.ballhandlerId, action=r.bhrAction))
CO = pd.DataFrame(rows).dropna(subset=["speed"])
# shot by the catcher in the same chance (within 3 s of the catch)
sh = M[M.sq.notna() & ~M.fouled.astype(bool) & ~M.heave.fillna(False).astype(bool)]
CO = CO.join(sh[["sq", "made", "zone", "shooterId"]], on="cid")
CO["own_shot"] = CO.sq.notna() & (CO.shooterId == CO.shooter)
CO["dbin"] = pd.cut(CO.dist, [0, 8, 12, 40], labels=["<8 ft", "8–12 ft", "12+ ft"])
CO["sbin"] = pd.qcut(CO.speed, 3, labels=["slow", "medium", "fast"])
R["B_closeout_speed"] = dict(n=int(len(CO)), speed_terciles_ftps=[round(float(v), 1) for v in CO.speed.quantile([0, 1 / 3, 2 / 3, 1])],
                             corr_dist_speed=float(spearmanr(CO.dist, CO.speed)[0]))
# value of the closeout: two-way grid and a joint linear fit (standardised), chance bootstrap
grid = {}
for (db, sb), g in CO.groupby(["dbin", "sbin"], observed=True):
    if len(g) >= 15: grid[f"{db} | {sb}"] = cboot(g, "d_epv")
R["B_closeout_speed"]["dEPV_grid"] = grid
def joint(d, ycol, B=1000):
    z = lambda v: (v - v.mean()) / v.std()
    X = np.c_[np.ones(len(d)), z(d.dist), z(d.speed)]; y = d[ycol].values; b = np.linalg.lstsq(X, y, rcond=None)[0]
    cids = d.cid.values; u = np.unique(cids); idx = {c: np.where(cids == c)[0] for c in u}; bs = []
    for _ in range(B):
        ii = np.concatenate([idx[c] for c in rng.choice(u, len(u))]); bs.append(np.linalg.lstsq(X[ii], y[ii], rcond=None)[0])
    bs = np.array(bs)
    return {k: [float(b[i]), float(np.percentile(bs[:, i], 2.5)), float(np.percentile(bs[:, i], 97.5))] for i, k in [(1, "per_sd_distance"), (2, "per_sd_speed")]}
R["B_closeout_speed"]["dEPV_joint"] = joint(CO, "d_epv")
R["B_closeout_speed"]["dEPV_joint_single_frame_speed"] = joint(CO.dropna(subset=["speed_frame"]).assign(speed=lambda d: d.speed_frame), "d_epv")
R["B_closeout_speed"]["speed_definition"] = "approach speed: (distance at closeout start - distance at catch) / time, from the closeouts event; single-frame 0.2 s speed kept for comparison"
SH = CO[CO.own_shot].copy(); SH["sq"] = SH.sq / 100; SH["skill"] = [skill(p, z) for p, z in zip(SH.shooter, SH.zone)]
SH["gap"] = (SH.made.astype(float) - SH.sq - SH.skill) * 100; SH["sq100"] = SH.sq * 100
R["B_closeout_speed"]["shots"] = dict(n=int(len(SH)), sq_joint=joint(SH, "sq100"), gap_joint=joint(SH, "gap"),
                                      gap_by_speed={str(k): cboot(g, "gap") for k, g in SH.groupby("sbin", observed=True)},
                                      sq_by_speed={str(k): cboot(g, "sq100") for k, g in SH.groupby("sbin", observed=True)},
                                      gap_by_dist={str(k): cboot(g, "gap") for k, g in SH.groupby("dbin", observed=True)})

fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
for sb, c in zip(["slow", "medium", "fast"], ["#93c5fd", "#3b82f6", "#1e3a8a"]):
    g = [grid.get(f"{db} | {sb}") for db in ["<8 ft", "8–12 ft", "12+ ft"]]; xs = np.arange(3) + {"slow": -.15, "medium": 0, "fast": .15}[sb]
    m = [v[0] if v else np.nan for v in g]; lo = [v[1] if v else np.nan for v in g]; hi = [v[2] if v else np.nan for v in g]
    ax[0].errorbar(xs, m, yerr=[np.subtract(m, lo), np.subtract(hi, m)], fmt="o", c=c, capsize=2, label=f"{sb} closing")
ax[0].axhline(0, c="k", lw=.6); ax[0].set_xticks(range(3), ["<8 ft", "8–12 ft", "12+ ft"]); ax[0].legend(frameon=False, fontsize=7)
ax[0].set(xlabel="defender distance at the catch", ylabel="ΔEPV (pts)", title="Value of the closeout")
for i, (k, t) in enumerate([("sq_by_speed", "Shot quality of the catcher's shot"), ("gap_by_speed", "FG% − shot quality − shooter skill")]):
    v = R["B_closeout_speed"]["shots"][k]; ks = list(v); m = [v[q][0] for q in ks]; lo = [v[q][1] for q in ks]; hi = [v[q][2] for q in ks]
    ax[i + 1].errorbar(range(len(ks)), m, yerr=[np.subtract(m, lo), np.subtract(hi, m)], fmt="o-", c="#1e3a8a", capsize=3)
    ax[i + 1].set_xticks(range(len(ks)), [f"{q}\n(n={v[q][3]})" for q in ks]); ax[i + 1].set(title=t, xlabel="approach speed, closeout start to catch (tercile)")
    if "gap" in k: ax[i + 1].axhline(0, c="k", lw=.6)
for a in ax: a.spines[["top", "right"]].set_visible(False)
fig.suptitle("Closeouts: distance at the catch vs approach speed (10 games; chance bootstrap 95% CI)", fontsize=10)
plt.tight_layout(); plt.savefig(f"{FIG}/c_closeout_speed.png", bbox_inches="tight", dpi=130); plt.close()

json.dump(R, open(f"{OUT}/coverage_extensions_summary.json", "w"), indent=1)
def rd(o):
    if isinstance(o, dict): return {k: rd(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [rd(v) for v in o]
    return round(o, 3) if isinstance(o, float) else o
print(json.dumps(rd(R), indent=1))
