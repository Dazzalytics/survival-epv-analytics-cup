"""Storyline batch (2026-12-01). Model-based checks for the write-up.
1. Cost of time after a switch: EPV path from the screen, turnover risk absorbed (survival hazard), shot clock at
   the shot; attack vs hunt, with over as control.
2. Cost table: each defensive choice in EPV points per 100 events.
3. Season contest check (293 games): within-shooter FG by contest; drives off closeouts.
4. Where the switch finishing drop happens: FG - shot quality by shot type and distance; season pull-up share.
5. Without our EPV model: closeout rule, hard closeouts and hunting re-scored with chance points and
   shot-quality points.
6. Catch-and-shoot threes: closeout speed vs shot rate and shot quality (selection).
Outputs: outputs/storyline_batch_summary.json; figures c_time_cost.png, c_cost_table.png, c_season_contest.png
"""
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import config as C
from src.data import load_all_events
from src.aliases import read_agg, canon

OUT, FIG = C.OUT_DIR, C.FIG_DIR; FPS = C.FPS; rng = np.random.default_rng(31); R = {}
E = load_all_events(); CH = E["chances"].set_index("id")
FP = pd.read_csv(f"{OUT}/frame_predictions.csv.gz", usecols=["cid", "frame", "is_dec", "epv", "v_rb", "cum_to_cal", "end_class", "a_shot_clock"]).sort_values(["cid", "frame"])
G = {c: g for c, g in FP.groupby("cid")}
vrb = FP.groupby("cid").v_rb.first().to_dict(); endc = FP.groupby("cid").end_class.first().to_dict()
dec = FP[FP.is_dec == 1].groupby("cid").frame.first().to_dict()

def cboot(d, col, grp="cid", B=2000):
    c = d.groupby(grp)[col].agg(["sum", "count"]); k = rng.integers(0, len(c), (B, len(c)))
    bs = c["sum"].values[k].sum(1) / c["count"].values[k].sum(1)
    return [round(float(d[col].mean()), 4), round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4), int(len(d))]
def dboot(a, b, col, B=4000):
    x, y = a[col].dropna().values.astype(float), b[col].dropna().values.astype(float)
    bs = x[rng.integers(0, len(x), (B, len(x)))].mean(1) - y[rng.integers(0, len(y), (B, len(y)))].mean(1)
    return [round(float(x.mean() - y.mean()), 4), round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]

# ---------- chance-level outcomes (EPV-free) ----------
SH = E["shots"].sort_values("startFrame")
last = SH.groupby("chanceId").tail(1).set_index("chanceId")
def sq_points(cid):
    """shot-quality points: SkillCorner make probability x shot points for the chance's last shot; fouled
    shots take the points actually scored; no shot (turnover etc.) = 0"""
    if cid not in last.index: return 0.0
    s = last.loc[cid]
    if s.fouled or pd.isna(s.shotQuality): return float(CH.at[cid, "ptsScored"])
    return float(s.shotQuality / 100 * (3 if s.three else 2))
CH["sqpts"] = [sq_points(c) for c in CH.index]

# ---------- picks ----------
K = E["picks"]; K = K[K.chanceId.isin(G)].copy(); K["cov"] = K.bhrDefType.replace({"ice": "ice/blitz", "blitz": "ice/blitz"})
K["cid"] = K.chanceId; K["frame"] = K.frame.astype(int)
PI = pd.concat([E["posts"], E["isolations"]])[["chanceId", "startFrame"]]
pif = PI.groupby("chanceId").startFrame.apply(list).to_dict()
K["later"] = [any(f > fr for f in pif.get(c, [])) for c, fr in zip(K.cid, K.frame)]
K["dec"] = K.cid.map(dec); K["t_dec"] = (K.dec - K.frame) / FPS
K["grp"] = np.where(K.later, "hunt", np.where((K.t_dec <= 3) & (K.t_dec >= 0), "attack", "other"))
K["v"] = K.cid.map(vrb); K["pts"] = K.cid.map(CH.ptsScored).astype(float); K["sqpts"] = K.cid.map(CH.sqpts)
K["to"] = (K.cid.map(endc) == "to").astype(float) * 100
def at(cid, f):
    g = G[cid]; fr = g.frame.values; i = np.searchsorted(fr, f, side="right") - 1
    return None if i < 0 else g.iloc[i]
risk, e0 = [], []
for r in K.itertuples():
    a = at(r.cid, r.frame); d = at(r.cid, r.dec) if not pd.isna(r.dec) else None
    e0.append(np.nan if a is None else a.epv)
    risk.append(np.nan if (a is None or d is None or r.dec < r.frame) else (1 - (1 - d.cum_to_cal) / (1 - a.cum_to_cal)) * 100)
K["epv0"] = e0; K["risk"] = risk
# shot clock at the chance's last shot
K["shot_clock_at_shot"] = K.cid.map(last.shotClock)
K["late_shot"] = (K.shot_clock_at_shot < 4).astype(float) * 100
K.loc[K.shot_clock_at_shot.isna(), "late_shot"] = np.nan
LP = K.sort_values("frame").groupby("cid").tail(1)          # last pick of the chance
T = {}
for cv in ["over", "switch"]:
    for gname in ["attack", "hunt", "other", "all"]:
        d = K[(K["cov"] == cv) & ((K.grp == gname) | (gname == "all"))]
        T[f"{cv}|{gname}"] = dict(share=round(float(len(d) / max((K["cov"] == cv).sum(), 1) * 100), 1), t_dec=round(float(d.t_dec.median()), 2),
                                  risk=cboot(d.dropna(subset=["risk"]), "risk"), to=cboot(d, "to"), v=cboot(d.dropna(subset=["v"]), "v"),
                                  pts=cboot(d, "pts"), sqpts=cboot(d, "sqpts"))
sw, ov = K[K["cov"] == "switch"], K[K["cov"] == "over"]
R["time_cost"] = dict(groups=T,
    hunt_minus_attack_after_switch=dict(risk=dboot(sw[sw.grp == "hunt"], sw[sw.grp == "attack"], "risk"), v=dboot(sw[sw.grp == "hunt"], sw[sw.grp == "attack"], "v"),
                                        to=dboot(sw[sw.grp == "hunt"], sw[sw.grp == "attack"], "to")),
    hunt_minus_attack_after_over=dict(risk=dboot(ov[ov.grp == "hunt"], ov[ov.grp == "attack"], "risk"), v=dboot(ov[ov.grp == "hunt"], ov[ov.grp == "attack"], "v")),
    switch_minus_over=dict(risk=dboot(sw, ov, "risk"), to=dboot(sw, ov, "to"), t_dec=dboot(sw.dropna(subset=["t_dec"]), ov.dropna(subset=["t_dec"]), "t_dec"),
                           shot_clock_at_shot=dboot(LP[LP["cov"] == "switch"], LP[LP["cov"] == "over"], "shot_clock_at_shot"),
                           late_shot_pct=dboot(LP[LP["cov"] == "switch"], LP[LP["cov"] == "over"], "late_shot")))
# EPV path from the screen: mean EPV(t) - EPV(screen); after the decision the chance value is held
STEPS = np.arange(0, 8.01, 0.5); PATH = {}
for cv in ["over", "switch"]:
    for gname in ["attack", "hunt"]:
        d = K[(K["cov"] == cv) & (K.grp == gname)].dropna(subset=["epv0"]); M_ = []
        for r in d.itertuples():
            row = []
            for s in STEPS:
                f = r.frame + s * FPS
                if not pd.isna(r.dec) and f >= r.dec: row.append(r.v - r.epv0)
                else:
                    a = at(r.cid, f); row.append(a.epv - r.epv0)
            M_.append(row)
        M_ = np.array(M_); PATH[f"{cv}|{gname}"] = dict(n=int(len(M_)), mean=[round(float(x), 4) for x in M_.mean(0)])
R["epv_path"] = dict(steps_s=STEPS.tolist(), paths=PATH)
# value of shots by shot clock at the same shot quality (all 10-game shots, no heaves / fouls)
S10 = SH[~SH.fouled & (SH.complexShotType != "heave") & SH.shotQuality.notna() & SH.shotClock.notna()].copy()
S10["late"] = S10.shotClock < 4; S10["gap"] = (S10.outcome.astype(float) - S10.shotQuality / 100) * 100
R["late_clock_shots"] = dict(n_late=int(S10.late.sum()), sq_late=round(float(S10[S10.late].shotQuality.mean()), 1), sq_other=round(float(S10[~S10.late].shotQuality.mean()), 1),
                             fg_minus_sq_late=dboot(S10[S10.late], S10[~S10.late], "gap"))

# ---------- 2. cost table (EPV points per 100 events; positive = good for the offense) ----------
FL = json.load(open(f"{OUT}/finishing_layer_summary.json"))
SG = json.load(open(f"{OUT}/screener_gravity_summary.json"))
CV = json.load(open(f"{OUT}/closeout_velocity_summary.json"))
COR = pd.read_csv(f"{OUT}/closeout_velocity_rows.csv")
late_co = dboot(COR[COR.dist > 12], COR[COR.dist <= 9], "d_epv")
p100 = lambda v: [round(x * 100, 1) for v_ in [v] for x in v_[:3]]
# 10-game drop vs show against shooting screeners (over picks)
S_ = read_agg("acb_shotsaggregates_20252026.csv").groupby("player_id")[["attempts", "three_attempts"]].sum()
S_["rate"] = S_.three_attempts / S_.attempts.replace(0, np.nan)
def stype(pid):
    try: r = S_.loc[canon(int(pid))]
    except (KeyError, ValueError): return None
    return "non-shooter" if r.three_attempts < 20 else ("shooter" if (r.three_attempts >= 40 and r.rate >= .3) else "occasional")
K["stype"] = K.screenerId.map(stype)
OVK = K[(K["cov"] == "over") & K.scrDefType.isin(["show", "soft"]) & K.v.notna()]
dvs = {t: dboot(OVK[(OVK.stype == t) & (OVK.scrDefType == "soft")], OVK[(OVK.stype == t) & (OVK.scrDefType == "show")], "v") for t in ["non-shooter", "shooter"]}
COST = [
    ("Switch vs over (look value)", p100(FL["switch_minus_over_value"]["v_rb"]), "per 100 picks"),
    ("Switch vs over (finish-aware)", p100(FL["switch_minus_over_value"]["v_fa3"]), "per 100 picks"),
    ("Under vs over", p100(FL["under_minus_over_value"]["v_rb"]), "per 100 picks"),
    ("Hunt vs attack, after a switch", p100(R["time_cost"]["hunt_minus_attack_after_switch"]["v"]), "per 100 switches"),
    ("Drop vs show, shooting screener (10 games)", p100(dvs["shooter"]), "per 100 picks"),
    ("Drop vs show, non-shooting screener (10 games)", p100(dvs["non-shooter"]), "per 100 picks"),
    ("Closeout arriving 12+ ft vs within 9 ft", p100(late_co), "per 100 closeouts"),
    ("Each foot of closeout distance (6-18 ft)", [round(CV["rule_raw"]["per_ft_per100"], 1), None, None], "per 100 closeouts"),
    ("Slow vs hard closeout, same distance", [-x for x in p100(CV["matched_approach"]["d_epv_diff"])][::1], "per 100 closeouts"),
]
COST[-1] = (COST[-1][0], [COST[-1][1][0], COST[-1][1][2], COST[-1][1][1]], COST[-1][2])   # flip CI order after sign change
R["cost_table"] = [dict(item=a, value=v[0], lo=v[1], hi=v[2], unit=u) for a, v, u in COST]
R["cost_table_season_refs"] = dict(drop_penalty_vs_shooter_screener_pts_per_pick=SG["season_drop_vs_show"]["drop_penalty_for_shooters"])

# ---------- 3. season contest check ----------
A = read_agg("acb_shotsaggregates_20252026.csv").groupby("player_id").sum(numeric_only=True)
def within(num_a, den_a, num_b, den_b, min_n=15, B=2000):
    d = A[(A[den_a] >= min_n) & (A[den_b] >= min_n)]
    pa, pb = d[num_a] / d[den_a], d[num_b] / d[den_b]; diff = (pa - pb).values
    w = 1 / (pa * (1 - pa) / d[den_a] + pb * (1 - pb) / d[den_b]).clip(lower=1e-4).values
    est = float((w * diff).sum() / w.sum()); k = rng.integers(0, len(d), (B, len(d)))
    bs = (w[k] * diff[k]).sum(1) / w[k].sum(1)
    return [round(est * 100, 1), round(float(np.percentile(bs, 2.5)) * 100, 1), round(float(np.percentile(bs, 97.5)) * 100, 1), int(len(d))]
SC = dict(contested_minus_uncontested_2pt=within("contested_two_mades", "contested_two_attempts", "uncontested_two_mades", "uncontested_two_attempts"),
          contested_minus_uncontested_3pt=within("contested_three_mades", "contested_three_attempts", "uncontested_three_mades", "uncontested_three_attempts"))
for lv in ["light", "average", "plus"]:
    SC[f"{lv}_minus_open"] = within(f"cl_{lv}_mades", f"cl_{lv}_attempts", "cl_open_mades", "cl_open_attempts")
SC["pullup_minus_catch_and_shoot"] = within("cst_dribble_pull_up_mades", "cst_dribble_pull_up_attempts", "cst_catch_and_shoot_mades", "cst_catch_and_shoot_attempts")
SC["league_fg_by_contest"] = {lv: round(float(A[f"cl_{lv}_mades"].sum() / A[f"cl_{lv}_attempts"].sum() * 100), 1) for lv in ["open", "light", "average", "plus", "blocked"]}
SC["league_attempts_by_contest"] = {lv: int(A[f"cl_{lv}_attempts"].sum()) for lv in ["open", "light", "average", "plus", "blocked"]}
DR = read_agg("acb_drivesaggregates_20252026.csv").groupby("player_id").sum(numeric_only=True)
DR = DR[DR.total_drives >= 40].copy(); DR["ppd"] = DR.points / DR.total_drives; DR["co"] = DR.category_closeout_count / DR.total_drives
DR["iso"] = DR.category_iso_count / DR.total_drives; DR["pick"] = DR.category_pick_count / DR.total_drives
def wls(d, ycol, xcols, B=2000):
    X = np.c_[np.ones(len(d)), d[xcols].values]; y = d[ycol].values; w = d.total_drives.values
    sol = lambda ii: np.linalg.lstsq(X[ii] * np.sqrt(w[ii])[:, None], y[ii] * np.sqrt(w[ii]), rcond=None)[0]
    b = sol(np.arange(len(d))); bs = np.array([sol(rng.integers(0, len(d), len(d))) for _ in range(B)])
    return [round(float(b[1]), 3), round(float(np.percentile(bs[:, 1], 2.5)), 3), round(float(np.percentile(bs[:, 1], 97.5)), 3), int(len(d))]
SC["drives_points_per_drive_per_closeout_share"] = dict(raw=wls(DR, "ppd", ["co"]), with_iso_pick_shares=wls(DR, "ppd", ["co", "iso", "pick"]),
                                                        note="points per drive vs share of drives that start from a closeout, players with 40+ drives; slope per 1.0 share")
R["season_contest"] = SC

# ---------- 4. where the switch finishing drop happens ----------
D = LP[LP["cov"].isin(["over", "switch"])].join(last[["shotQuality", "outcome", "fouled", "complexShotType", "catchAndShoot", "distance", "three", "shooterId"]], on="cid")
D = D[D.shotQuality.notna() & ~D.fouled.fillna(True).astype(bool) & (D.complexShotType != "heave")].copy()
D["gap"] = (D.outcome.astype(float) - D.shotQuality / 100) * 100
D["stype2"] = np.where(D.catchAndShoot, "catch-and-shoot", np.where(D.complexShotType.isin(["dribblePullUp", "stepback", "offMove", "shakeAndRaise"]), "off the dribble (jumper)", "drive finish (layup, floater, dunk, hook)"))
D["dband"] = pd.cut(D.distance, [0, 6, 16, 100], labels=["0-6 ft", "6-16 ft", "16+ ft"])
D["by_handler"] = D.shooterId == D.ballhandlerId
BRK = {}
for col in ["stype2", "dband", "three", "by_handler"]:
    BRK[col] = {str(k): dict(switch=cboot(g[g["cov"] == "switch"], "gap") if (g["cov"] == "switch").sum() >= 8 else None,
                             over=cboot(g[g["cov"] == "over"], "gap"),
                             diff=dboot(g[g["cov"] == "switch"], g[g["cov"] == "over"], "gap") if (g["cov"] == "switch").sum() >= 8 else None)
                for k, g in D.groupby(col, observed=True)}
BRK["switch_share_by_type"] = {cv: {k: round(float(v), 1) for k, v in (D[D["cov"] == cv].stype2.value_counts(normalize=True) * 100).items()} for cv in ["over", "switch"]}
# season: handler's switch-minus-over FG gap vs his pull-up share
pk = read_agg("acb_picksaggregates_20252026.csv").groupby("player_id").sum(numeric_only=True)
for c in ["over", "switch"]: pk[f"fga_{c}"] = pk[f"handler_score_vs_{c}"] + pk[f"handler_miss_vs_{c}"]
h = pk[(pk.fga_over >= 10) & (pk.fga_switch >= 10)].copy()
h["gap"] = h.handler_score_vs_switch / h.fga_switch - h.handler_score_vs_over / h.fga_over
h["w"] = 1 / (0.25 / h.fga_switch + 0.25 / h.fga_over)
h = h.join(A[["cst_dribble_pull_up_attempts", "attempts"]].rename(columns={"attempts": "all_att"}))
h["pullup_share"] = h.cst_dribble_pull_up_attempts / h.all_att
hi_ = h[h.pullup_share >= h.pullup_share.median()]; lo_ = h[h.pullup_share < h.pullup_share.median()]
wm = lambda d: float((d.gap * d.w).sum() / d.w.sum() * 100)
bs = []
for _ in range(2000):
    a = hi_.iloc[rng.integers(0, len(hi_), len(hi_))]; b = lo_.iloc[rng.integers(0, len(lo_), len(lo_))]; bs.append(wm(a) - wm(b))
BRK["season_by_pullup_share"] = dict(n_handlers=int(len(h)), high_pullup_gap=round(wm(hi_), 1), low_pullup_gap=round(wm(lo_), 1),
                                     diff=[round(wm(hi_) - wm(lo_), 1), round(float(np.percentile(bs, 2.5)), 1), round(float(np.percentile(bs, 97.5)), 1)],
                                     median_pullup_share=round(float(h.pullup_share.median()), 3))
R["switch_finishing_breakdown"] = BRK

# ---------- 5. without our EPV model ----------
COR["pts"] = COR.cid.map(CH.ptsScored).astype(float); COR["sqpts"] = COR.cid.map(CH.sqpts)
W = COR[(COR.dist >= 6) & (COR.dist <= 18)]
def rule(d, y):
    b = np.polyfit(d.dist, d[y], 1); bs = []
    for _ in range(1000):
        dd = d.iloc[rng.integers(0, len(d), len(d))]; q = np.polyfit(dd.dist, dd[y], 1); bs.append([q[0] * 100, -q[1] / q[0] if q[0] > 1e-4 else np.nan])
    bs = np.array(bs)
    return dict(per_ft_per100=[round(float(b[0] * 100), 1), round(float(np.percentile(bs[:, 0], 2.5)), 1), round(float(np.percentile(bs[:, 0], 97.5)), 1)],
                break_even=round(float(-b[1] / b[0]), 1) if b[0] > 0 else None,
                break_even_ci=[round(float(np.nanpercentile(bs[:, 1], 5)), 1), round(float(np.nanpercentile(bs[:, 1], 95)), 1)])
def rel_rule(d, y):
    """for outcomes on another scale: break-even = distance where the outcome equals its overall mean"""
    out = rule(d.assign(_y=d[y] - d[y].mean()), "_y"); return out
# matched hard vs slow pairs on approach speed, re-scored
def pairs_of(d, col, q=1 / 3, seed=1):
    d = d.dropna(subset=[col]); lo, hi = d[col].quantile([q, 1 - q]); s_, h_ = d[d[col] <= lo], d[d[col] >= hi]; used, P = set(), []
    for i, hh in h_.sample(frac=1, random_state=seed).iterrows():
        c = s_[(s_.three == hh.three) & (s_.corner == hh.corner) & ((s_.dist - hh.dist).abs() <= 1.0) & ((s_.hoop_d - hh.hoop_d).abs() <= 4) & (~s_.index.isin(used))]
        if not pd.isna(hh.shot_clock): c = c[(c.shot_clock - hh.shot_clock).abs().fillna(0) <= 6]
        if len(c) == 0: continue
        j = (c.dist - hh.dist).abs().idxmin(); used.add(j); P.append((i, j))
    return d.loc[[p[0] for p in P]], d.loc[[p[1] for p in P]]
HA, SA = pairs_of(COR, "v_app")
def pdiff(a, b, col, B=4000):
    x, y = a[col].values.astype(float), b[col].values.astype(float); n = len(x)
    bs = [x[k].mean() - y[k].mean() for k in rng.integers(0, n, (B, n))]
    return [round(float(x.mean() - y.mean()), 3), round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)]
R["without_epv"] = dict(
    closeout_rule=dict(epv=rule(W, "d_epv"), chance_points=rel_rule(W, "pts"), shot_quality_points=rel_rule(W, "sqpts")),
    hard_minus_slow_matched=dict(n_pairs=len(HA), epv=pdiff(HA, SA, "d_epv"), chance_points=pdiff(HA, SA, "pts"), shot_quality_points=pdiff(HA, SA, "sqpts")),
    switch_minus_over=dict(epv=dboot(sw.dropna(subset=["v"]), ov.dropna(subset=["v"]), "v"), chance_points=dboot(sw, ov, "pts"), shot_quality_points=dboot(sw, ov, "sqpts")),
    hunt_minus_attack_after_switch=dict(epv=dboot(sw[sw.grp == "hunt"], sw[sw.grp == "attack"], "v"), chance_points=dboot(sw[sw.grp == "hunt"], sw[sw.grp == "attack"], "pts"),
                                        shot_quality_points=dboot(sw[sw.grp == "hunt"], sw[sw.grp == "attack"], "sqpts")),
    hunt_rate_switch_minus_over_pp=dboot(sw.assign(h=sw.later * 100.0), ov.assign(h=ov.later * 100.0), "h"))

# ---------- 6. catch-and-shoot threes ----------
COR = COR.join(last[["catchAndShoot", "shooterId", "three"]].rename(columns={"three": "shot3", "shooterId": "shooter_last"}), on="cid")
COR["own_cs3"] = (COR.shooter_last == COR.catcher) & COR.catchAndShoot.fillna(False).astype(bool) & COR.shot3.fillna(False).astype(bool)
T3 = COR[COR.three].copy(); T3["abin"] = pd.qcut(T3.v_app, 3, labels=["slow", "medium", "hard"]); T3["vbin"] = pd.qcut(T3.v_close, 3, labels=["slow", "medium", "hard"])
R["cs_threes"] = dict(n_three_point_catches=int(len(T3)), n_cs3_shots=int(T3.own_cs3.sum()),
    by_approach={str(k): dict(n=int(len(g)), cs3_rate=round(float(g.own_cs3.mean() * 100), 1), sq_of_cs3=round(float(g[g.own_cs3].sq.mean()), 1) if g.own_cs3.sum() else None,
                              n_cs3=int(g.own_cs3.sum())) for k, g in T3.groupby("abin", observed=True)},
    by_velocity_at_catch={str(k): dict(n=int(len(g)), cs3_rate=round(float(g.own_cs3.mean() * 100), 1), sq_of_cs3=round(float(g[g.own_cs3].sq.mean()), 1) if g.own_cs3.sum() else None)
                          for k, g in T3.groupby("vbin", observed=True)})
C3 = T3[T3.own_cs3].dropna(subset=["sq", "v_app"])
if len(C3) > 20:
    z = lambda v: (v - v.mean()) / v.std(); X = np.c_[np.ones(len(C3)), z(C3.dist), z(C3.v_app)]; b = np.linalg.lstsq(X, C3.sq.values, rcond=None)[0]
    bs = [np.linalg.lstsq(X[k], C3.sq.values[k], rcond=None)[0] for k in rng.integers(0, len(C3), (2000, len(C3)))]; bs = np.array(bs)
    R["cs_threes"]["sq_fit_per_sd"] = dict(dist=[round(float(b[1]), 2), round(float(np.percentile(bs[:, 1], 2.5)), 2), round(float(np.percentile(bs[:, 1], 97.5)), 2)],
                                           approach_speed=[round(float(b[2]), 2), round(float(np.percentile(bs[:, 2], 2.5)), 2), round(float(np.percentile(bs[:, 2], 97.5)), 2)], n=int(len(C3)))

json.dump(R, open(f"{OUT}/storyline_batch_summary.json", "w"), indent=1, default=float)

# ---------- figures ----------
fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
cols = {"over|attack": ("#2563eb", "-"), "over|hunt": ("#2563eb", "--"), "switch|attack": ("#7c3aed", "-"), "switch|hunt": ("#7c3aed", "--")}
for k, (c, ls) in cols.items():
    p = PATH[k]; ax[0].plot(STEPS, p["mean"], c=c, ls=ls, label=f"{k.replace('|', ': ')} (n={p['n']})")
ax[0].axhline(0, c="k", lw=.6); ax[0].legend(fontsize=8, frameon=False); ax[0].set(xlabel="seconds after the screen", ylabel="EPV minus EPV at the screen", title="EPV path after the pick (value held after the decision)")
gl = [("over|attack", "over: attack"), ("over|hunt", "over: hunt"), ("switch|attack", "switch: attack"), ("switch|hunt", "switch: hunt")]
for i, (k, lab) in enumerate(gl):
    m, l, hh, n = T[k]["risk"]; ax[1].errorbar(m, i, xerr=[[m - l], [hh - m]], fmt="o", c=cols[k][0], capsize=3)
    ax[1].annotate(f"{m:.1f}%  ({T[k]['t_dec']:.1f} s)", (m, i), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8)
ax[1].set_yticks(range(4), [g[1] for g in gl]); ax[1].invert_yaxis(); ax[1].set(xlabel="turnover risk absorbed, screen to decision (%) [median time]", title="What the extra time costs (survival hazard)")
for a in ax: a.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig(f"{FIG}/c_time_cost.png", bbox_inches="tight", dpi=130); plt.close()

fig, ax = plt.subplots(figsize=(9, 4.6)); CT = R["cost_table"]
for i, c in enumerate(CT):
    col = "#15803d" if c["value"] > 0 else "#c23b33"
    ax.barh(i, c["value"], color=col, alpha=.8)
    if c["lo"] is not None: ax.errorbar(c["value"], i, xerr=[[c["value"] - c["lo"]], [c["hi"] - c["value"]]], fmt="none", ecolor="#374151", capsize=3)
    ax.text(max(c["value"], c["hi"] if c["hi"] is not None else c["value"], 0) + .8, i, f"{c['value']:+.1f} {c['unit']}", va="center", ha="left", fontsize=7.5)
ax.set_yticks(range(len(CT)), [c["item"] for c in CT], fontsize=8.5); ax.invert_yaxis(); ax.axvline(0, c="k", lw=.6)
ax.set(xlabel="EPV points to the offense per 100 events (95% CI)", title="What each defensive choice is worth (10 tracked games, held-out EPV)")
ax.spines[["top", "right"]].set_visible(False); xl = ax.get_xlim(); ax.set_xlim(xl[0] - 6, xl[1] + 8)
plt.tight_layout(); plt.savefig(f"{FIG}/c_cost_table.png", bbox_inches="tight", dpi=130); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(11, 3.6)); lv = ["open", "light", "average", "plus", "blocked"]
ax[0].bar(lv, [SC["league_fg_by_contest"][k] for k in lv], color="#1d3f73")
for i, k in enumerate(lv): ax[0].text(i, SC["league_fg_by_contest"][k] + 1, f"{SC['league_fg_by_contest'][k]:.0f}%", ha="center", fontsize=8)
ax[0].set(ylabel="FG%", title="Season FG% by contest level (293 games, all shots)")
ws = [("light − open", SC["light_minus_open"]), ("average − open", SC["average_minus_open"]), ("plus − open", SC["plus_minus_open"]),
      ("contested − uncontested, 2s", SC["contested_minus_uncontested_2pt"]), ("contested − uncontested, 3s", SC["contested_minus_uncontested_3pt"])]
for i, (lab, (m, l, hh, n)) in enumerate(ws):
    ax[1].errorbar(m, i, xerr=[[m - l], [hh - m]], fmt="o", c="#c23b33", capsize=3); ax[1].annotate(f"{m:+.1f} (n={n})", (m, i), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8)
ax[1].set_yticks(range(len(ws)), [w[0] for w in ws], fontsize=8); ax[1].invert_yaxis(); ax[1].axvline(0, c="k", lw=.6)
ax[1].set(xlabel="same shooter, FG% difference (pts)", title="Within shooter (precision-weighted, bootstrap over players)")
for a in ax: a.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig(f"{FIG}/c_season_contest.png", bbox_inches="tight", dpi=130); plt.close()
print(json.dumps(R, indent=1, default=float))

# ---------- 1b. late-clock shots after a switch, holding the shot clock at the pick fixed ----------
LP2 = LP[LP["cov"].isin(["over", "switch"]) & LP.shot_clock_at_shot.notna() & LP.shotClock.notna()].copy()
LP2["band"] = pd.cut(LP2.shotClock, [0, 8, 14, 24.1], labels=["0-8 s", "8-14 s", "14-24 s"]); LP2["elapsed"] = LP2.shotClock - LP2.shot_clock_at_shot
BND = {}
for b, g in LP2.groupby("band", observed=True):
    s_, o_ = g[g["cov"] == "switch"], g[g["cov"] == "over"]
    BND[str(b)] = dict(n_switch=int(len(s_)), n_over=int(len(o_)), late_switch=round(float(s_.late_shot.mean()), 1), late_over=round(float(o_.late_shot.mean()), 1),
                       elapsed_switch=round(float(s_.elapsed.mean()), 2), elapsed_over=round(float(o_.elapsed.mean()), 2))
# pooled: switch effect on late share with band fixed effects (weighted mean of within-band differences)
wd = [(BND[b]["late_switch"] - BND[b]["late_over"], min(BND[b]["n_switch"], BND[b]["n_over"])) for b in BND if BND[b]["n_switch"] >= 10]
R["time_cost"]["late_shot_by_pick_clock"] = dict(bands=BND, pick_clock_switch=round(float(LP2[LP2["cov"] == "switch"].shotClock.mean()), 2),
    pick_clock_over=round(float(LP2[LP2["cov"] == "over"].shotClock.mean()), 2),
    elapsed_diff=dboot(LP2[LP2["cov"] == "switch"], LP2[LP2["cov"] == "over"], "elapsed"),
    within_band_late_diff=round(float(sum(d * w for d, w in wd) / sum(w for _, w in wd)), 1))
json.dump(R, open(f"{OUT}/storyline_batch_summary.json", "w"), indent=1, default=float)
print(json.dumps(R["time_cost"]["late_shot_by_pick_clock"]))
