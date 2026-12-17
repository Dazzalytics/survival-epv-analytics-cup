"""Frame-level state builder v2 (leakage-safe).
Actual rows: one per sampled frame of a usable chance, chance start -> decision frame.
Counterfactual (option) rows: for each frame where the handler holds the ball, one row per teammate
describing the state if the ball were passed to him (all players dead-reckoned over the pass flight time)."""
import json, numpy as np, pandas as pd
from scipy.spatial import ConvexHull
import config as C
from src.data import load_events, load_game_data, build_tracking_cache
from src.passmodel import p_intercept, lane_geometry, V_BALL

HX, HY = C.HOOP
START_TYPES = ["DEFOB", "FGM", "FGDRB", "FGORB", "FTM", "TO", "FTDRB", "JMP", "FTORB"]
COV_BHR = ["none", "over", "under", "switch", "ice", "blitz"]
COV_SCR = ["none", "soft", "show", "switch", "ice", "blitz"]
ACTIONS = ["none", "drive", "post", "iso", "pick", "handoff", "closeout"]
_TH = None
def thetas():
    global _TH
    if _TH is None: _TH = json.load(open(f"{C.CACHE_DIR}/catch_thetas_logo.json"))
    return _TH

def geo_zone(x, y):
    d = np.hypot(x - HX, y - HY)
    if d < C.RA_RADIUS: return 0
    if x < C.PAINT_X_MAX and abs(y) < C.PAINT_HALF_WIDTH: return 1
    if abs(y) >= C.CORNER_THREE_Y and x < C.BASELINE_X + 14.0: return 3
    if d >= C.THREE_RADIUS: return 4
    return 2

def event_zone(region, three):
    if three: return 3 if isinstance(region, str) and "corner" in region else 4
    if region == "ra": return 0
    if region == "key": return 1
    return 2

def _cat(v, cats): return cats.index(v) if v in cats else len(cats)
def in_paint(xy): return (xy[:, 0] < C.PAINT_X_MAX) & (np.abs(xy[:, 1]) < C.PAINT_HALF_WIDTH)

def chance_meta(ev, gd):
    ch = ev["chances"]; sh = ev["shots"]; to = ev["turnovers"]; fo = ev["fouls"]; ft = ev["free_throws"]
    po = ev["possessions"].set_index("id"); home = gd["homeTeam"]["teamId"]
    nxt = ch.dropna(subset=["lastChanceId"]).drop_duplicates("lastChanceId").set_index("lastChanceId")
    rows = []
    for _, c in ch.iterrows():
        cid = c["id"]; s = sh[sh.chanceId == cid].sort_values("startFrame")
        t = to[to.chanceId == cid]; f = fo[fo.chanceId == cid]; fts = ft[ft.chanceId == cid]
        r = dict(cid=cid, possessionId=c["possessionId"], period=c["period"], start=int(c["startFrame"]), end=int(c["endFrame"]),
                 off_home=c["offTeamId"] == home, offTeamId=c["offTeamId"], usable=bool(c["usable"]),
                 leftHoop=bool(po.loc[c["possessionId"], "leftHoop"]) if c["possessionId"] in po.index else True,
                 startType=c["startType"], outcome=c["outcome"], fcf=c["frontcourtFrame"],
                 margin0=(c["homeStartScore"] - c["awayStartScore"]) * (1 if c["offTeamId"] == home else -1),
                 pts=int(c["ptsScored"]), n_ft=len(fts), ft_made=int(fts.outcome.sum()) if len(fts) else 0,
                 live_to=bool(len(t) and t.stealerId.notna().any()))
        if len(s):
            s0 = s.iloc[-1]
            r.update(end_class="fga", dec=int(s0["startFrame"]), shot_id=s0["id"], three=bool(s0["three"]),
                     zone=event_zone(s0["region"], s0["three"]), sq=s0["shotQuality"], made=bool(s0["outcome"]),
                     shot_ft=int((fts.shotId == s0["id"]).sum()) if len(fts) else 0,
                     heave=s0["complexShotType"] == "heave", shooterId=s0["shooterId"])
        elif c["outcome"] == "TO" and len(t): r.update(end_class="to", dec=int(t.frame.min()))
        elif c["outcome"] == "FOU" and len(f): r.update(end_class="ft_trip" if len(fts) else "other", dec=int(f.frame.min()))
        else: r.update(end_class="to" if c["outcome"] == "TO" else "other", dec=int(c["endFrame"]))
        r["next_same"] = None; r["next_opp"] = None
        if cid in nxt.index:
            n = nxt.loc[cid]
            if n["offTeamId"] == c["offTeamId"]: r["next_same"] = n["startType"]
            else: r["next_opp"] = n["startType"]
        rows.append(r)
    return pd.DataFrame(rows)

def b_features(pos, vel, spd, det, err, pidf, oi, di, h, mdict, theta, pos_prev=None, dt=0.2):
    """Handler-centric spatial features for handler index h. Returns (features dict, aux)."""
    hx, hy = pos[h]; hdist = np.hypot(hx - HX, hy - HY)
    dd = np.hypot(pos[di, 0] - hx, pos[di, 1] - hy); order = np.argsort(dd); d1, d2 = dd[order[0]], dd[order[1]]; jd1 = di[order[0]]
    # closing speed of every defender toward the handler (needs previous positions)
    if pos_prev is not None:
        dd0 = np.hypot(pos_prev[di, 0] - pos_prev[h, 0], pos_prev[di, 1] - pos_prev[h, 1]); closev = (dd0 - dd) / dt
    else: closev = np.full(5, np.nan)
    u = np.array([HX - hx, HY - hy]); L = np.linalg.norm(u) + 1e-6; u /= L
    rel = pos[di] - pos[h]; proj = rel @ u; perp = np.abs(rel[:, 0] * u[1] - rel[:, 1] * u[0])
    between = (proj > 0) & (proj < L) & (perp < 4.0)
    lane_def = int(((proj > 0) & (proj < L) & (perp < C.LANE_WIDTH_FT)).sum())
    hv = vel[h]; h_spd_rim = float(hv @ u) if not np.isnan(hv).any() else np.nan
    dh = np.hypot(pos[di, 0] - HX, pos[di, 1] - HY); jr = int(np.argmin(dh)); rp = di[jr]
    rp_rel = pos[rp] - pos[h]; rp_proj = rp_rel @ u
    rp_perp = abs(rp_rel[0] * u[1] - rp_rel[1] * u[0]) if 0 < rp_proj < L else float(dh[jr])
    tms = [j for j in oi if j != h]
    tdist = np.array([np.hypot(pos[j, 0] - HX, pos[j, 1] - HY) for j in tms]); to_ = np.argsort(tdist)
    f = {}; aux = dict(slots=[], pint=[])
    lanes = []; margins = []; pints = []; gaps = []
    for k, idx in enumerate(to_):
        j = tms[idx]; pid = pidf[j]
        if pid in mdict and mdict[pid] in pidf[di]:
            jj = di[int(np.where(pidf[di] == mdict[pid])[0][0])]; matched = 1
        else:
            jj = di[int(np.argmin(np.hypot(pos[di, 0] - pos[j, 0], pos[di, 1] - pos[j, 1])))]; matched = 0
        gap = float(np.hypot(*(pos[jj] - pos[j])))
        ul, pl, Ll = lane_geometry(pos[h], pos[j], pos[di]); inl = (ul > 0) & (ul < Ll)
        lane = float(min(pl[inl].min(), 25.0)) if inl.any() else 25.0
        marg = float(((pl / C.DEF_CLOSE_SPEED) - ul / V_BALL)[inl].min()) if inl.any() else 2.0
        pint = float(p_intercept(ul, pl, Ll, theta))
        f[f"tm{k}_dist_hoop"] = tdist[idx]; f[f"tm{k}_gap"] = gap; f[f"tm{k}_matched"] = matched
        f[f"tm{k}_beyond_arc"] = float(geo_zone(*pos[j]) >= 3); f[f"tm{k}_lane"] = lane; f[f"tm{k}_pint"] = pint
        f[f"pos_tm{k}_x"] = pos[j, 0] - HX; f[f"pos_tm{k}_y"] = pos[j, 1]
        f[f"pos_tm{k}_dx"] = pos[jj, 0] - pos[j, 0]; f[f"pos_tm{k}_dy"] = pos[jj, 1] - pos[j, 1]
        lanes.append(lane); margins.append(marg); pints.append(pint); gaps.append(gap)
        aux["slots"].append(j); aux["pint"].append(pint)
    lanes = np.array(lanes); gaps = np.array(gaps); pints = np.array(pints)
    try: hull = ConvexHull(pos[oi]).volume
    except Exception: hull = np.nan
    hzone = geo_zone(hx, hy)
    # pressure (fixed, interpretable weights; no data-dependent scaling)
    w_close = 1 + np.clip(np.nan_to_num(closev), 0, None) / 10.0
    pr_ball = float(np.sum(np.exp(-dd / 6.0) * (1 + 0.5 * between) * w_close))
    pr_recv = float(np.mean(np.exp(-gaps / 6.0))); pr_lane = float(np.mean(np.exp(-lanes / 4.0)))
    f.update(dict(
        b_h_dist_hoop=hdist, b_h_angle=np.degrees(np.arctan2(abs(hy - HY), hx - HX)), b_h_zone=hzone,
        b_h_d1=d1, b_h_d2=d2, b_h_close=float(closev[order[0]]) if not np.isnan(closev[order[0]]) else np.nan,
        b_h_lane_def=lane_def, b_h_speed=spd[h], b_h_spd_rim=h_spd_rim,
        r_rp_dist=dh[jr], r_rp_in_ra=float(dh[jr] < C.RA_RADIUS), r_rp_in_paint=float(in_paint(pos[[rp]])[0]),
        r_rp_perp=rp_perp, r_n_def_rim8=int((dh < C.RIM_ZONE_FT).sum()), r_rim_adv=dh[jr] - hdist,
        r_n_off_rim8=int((np.hypot(pos[oi, 0] - HX, pos[oi, 1] - HY) < C.RIM_ZONE_FT).sum()),
        l_best=lanes.max(), l_mean=lanes.mean(), l_n_open=int((lanes > C.OPEN_LANE_FT).sum()), l_best_margin=max(margins),
        l_pint_min=pints.min(), l_pint_mean=pints.mean(),
        s_off_paint=int(in_paint(pos[oi]).sum()), s_def_paint=int(in_paint(pos[di]).sum()), s_off_hull=hull,
        s_def_sag=float(np.hypot(pos[di, 0] - HX, pos[di, 1]).mean() - np.hypot(pos[oi, 0] - HX, pos[oi, 1]).mean()),
        q_max_err=float(max(err[h], err[jd1], err[rp])), q_n_extrap=int((det == 0).sum()),
        pos_h_x=hx - HX, pos_h_y=hy, pos_hd_dx=pos[jd1, 0] - hx, pos_hd_dy=pos[jd1, 1] - hy,
        pr_ball=pr_ball, pr_recv=pr_recv, pr_lane=pr_lane, pr_index=pr_ball + pr_recv + pr_lane,
    ))
    aux.update(handler=h, d1_idx=jd1, rp_idx=rp, hzone=hzone)
    return f, aux

def _interval(df, f):
    if df is None or len(df) == 0: return None
    return df[(df.startFrame <= f) & (df.endFrame >= f)]

def build_game_states(gid, step=C.SAMPLE_STEP, with_options=True):
    ev = load_events(gid); gd = load_game_data(gid); T = build_tracking_cache(gid)
    P, PID, B, GC, SC, PER = T["P"], T["PID"], T["B"], T["GC"], T["SC"], T["PER"]
    theta = np.array(thetas()[str(gid)])
    meta = chance_meta(ev, gd); meta["gid"] = gid
    by = {k: ev[k].groupby("chanceId") for k in ["touches", "passes", "dribbles", "picks", "handoffs", "off_ball_screens",
                                                   "drives", "isolations", "posts", "closeouts", "matchups"] if len(ev[k])}
    def grp(k, cid):
        g = by.get(k)
        return g.get_group(cid) if g is not None and cid in g.groups else None
    out, opt = [], []
    Fmax = P.shape[0]
    for _, m in meta[meta.usable].iterrows():
        cid = m.cid; sg = 1.0 if m.leftHoop else -1.0
        oi = np.arange(5) if m.off_home else np.arange(5, 10); di = np.arange(5, 10) if m.off_home else np.arange(5)
        tch = grp("touches", cid); pas = grp("passes", cid); dri = grp("dribbles", cid); pik = grp("picks", cid)
        hof = grp("handoffs", cid); obs = grp("off_ball_screens", cid); drv = grp("drives", cid)
        iso = grp("isolations", cid); pst = grp("posts", cid); clo = grp("closeouts", cid); mup = grp("matchups", cid)
        if tch is not None: tch = tch.sort_values("startFrame")
        if clo is not None: clo = clo.assign(tf=clo.touchFrame.astype(float))
        frames = list(range(m.start, m.dec, step)) + [m.dec]
        paint_so_far = 0
        for f in frames:
            if f >= Fmax or P[f, 0, 5] != 1: continue
            pos = P[f, :, :2].astype(np.float64) * sg; spd = P[f, :, 2]; det = P[f, :, 3]; err = P[f, :, 4]; pidf = PID[f]
            fp = f - 5
            ok0 = fp >= 0 and P[fp, 0, 5] == 1 and (PID[fp] == pidf).all()
            pos0 = P[fp, :, :2].astype(np.float64) * sg if ok0 else None
            vel = (pos - pos0) * (C.FPS / 5) if ok0 else np.full((10, 2), np.nan)
            hid, in_air, no_touch = None, 0, 0
            if tch is not None:
                cur = tch[(tch.startFrame <= f) & (tch.endFrame >= f)]
                if len(cur): hid = cur.iloc[-1].playerId
                else:
                    prev = tch[tch.endFrame < f]
                    if len(prev): hid, in_air = prev.iloc[-1].playerId, 1
            bxy = B[f, :2].astype(np.float64) * sg
            if hid is None or hid not in pidf[oi]:
                no_touch = 1
                ref = bxy if not np.isnan(bxy).any() else np.array([HX, HY])
                h = oi[int(np.nanargmin(np.hypot(pos[oi, 0] - ref[0], pos[oi, 1] - ref[1])))]
            else:
                h = oi[int(np.where(pidf[oi] == hid)[0][0])]
            mm = _interval(mup, f)
            mdict = dict(zip(mm.offPlayerId, mm.defPlayerId)) if mm is not None and len(mm) else {}
            fb, aux = b_features(pos, vel, spd, det, err, pidf, oi, di, h, mdict, theta, pos0)
            paint_so_far = max(paint_so_far, int(aux["hzone"] <= 1))
            def cnt(df, col="frame"): return int((df[col] <= f).sum()) if df is not None else 0
            def last_before(df, col="frame"):
                if df is None: return None
                d = df[df[col] <= f]; return d.sort_values(col).iloc[-1] if len(d) else None
            def active(df): return int(((df.startFrame <= f) & (df.endFrame >= f)).any()) if df is not None else 0
            lp = last_before(pik); lh = last_before(hof); lo = last_before(obs); lc = last_before(clo, "tf")
            t_pick = (f - lp.frame) / C.FPS if lp is not None else 99.0
            t_ho = (f - lh.frame) / C.FPS if lh is not None else 99.0
            t_co = (f - lc.tf) / C.FPS if lc is not None else 99.0
            act = "none"
            if active(drv): act = "drive"
            elif active(pst): act = "post"
            elif active(iso): act = "iso"
            elif t_pick <= 2: act = "pick"
            elif t_ho <= 2: act = "handoff"
            elif t_co <= 2: act = "closeout"
            cov_on = lp is not None and t_pick <= 3
            A = dict(a_shot_clock=SC[f], a_game_clock=GC[f], a_period=int(PER[f]), a_margin=m.margin0,
                     a_t_since_start=(f - m.start) / C.FPS, a_start_type=_cat(m.startType, START_TYPES),
                     a_frontcourt=float(f >= m.fcf) if not pd.isna(m.fcf) else np.nan, a_in_air=in_air, a_no_touch=no_touch)
            Cf = dict(c_action=ACTIONS.index(act), c_n_pass=cnt(pas, "startFrame"), c_n_drib=cnt(dri), c_n_pick=cnt(pik),
                      c_t_since_pick=min(t_pick, 10.0), c_bhr_cov=_cat(lp.bhrDefType, COV_BHR) if cov_on else 0,
                      c_scr_cov=_cat(lp.scrDefType, COV_SCR) if cov_on else 0, c_t_since_handoff=min(t_ho, 10.0),
                      c_t_since_offscreen=min((f - lo.frame) / C.FPS, 10.0) if lo is not None else 10.0,
                      c_co_touch_dist=float(lc.touchDistance) if lc is not None else np.nan,
                      c_t_since_closeout=min(t_co, 10.0), c_paint_so_far=paint_so_far)
            row = dict(gid=gid, cid=cid, frame=f, is_dec=int(f == m.dec), t_to_dec=(m.dec - f) / C.FPS, **A, **fb, **Cf,
                       handler_id=int(pidf[h]), d1_id=int(pidf[aux["d1_idx"]]), rp_id=int(pidf[aux["rp_idx"]]))
            for k, j in enumerate(aux["slots"]): row[f"tm{k}_pid"] = int(pidf[j])
            out.append(row)
            # ---------- option rows: pass to each teammate (only when the handler holds the ball) ----------
            if with_options and not in_air and not no_touch and f < m.dec:
                vv = np.nan_to_num(vel)
                for k, j in enumerate(aux["slots"]):
                    Lp = float(np.hypot(*(pos[j] - pos[h]))); Tp = max(Lp / V_BALL, 0.12)
                    posT = pos + vv * Tp                          # dead-reckon everyone over the flight (closeout fit: no extra closure)
                    posT[:, 0] = np.clip(posT[:, 0], C.BASELINE_X, -C.BASELINE_X); posT[:, 1] = np.clip(posT[:, 1], -24.6, 24.6)
                    fbj, auxj = b_features(posT, vel, spd, det, err, pidf, oi, di, j, mdict, theta, pos, dt=Tp)
                    Aj = dict(A); Aj.update(a_shot_clock=SC[f] - Tp if not np.isnan(SC[f]) else np.nan, a_game_clock=GC[f] - Tp,
                                         a_t_since_start=A["a_t_since_start"] + Tp, a_in_air=0, a_no_touch=0)
                    Cj = dict(Cf); Cj.update(c_action=0, c_n_pass=Cf["c_n_pass"] + 1,
                                             c_paint_so_far=max(paint_so_far, int(auxj["hzone"] <= 1)))
                    for kk in ["c_t_since_pick", "c_t_since_handoff", "c_t_since_offscreen", "c_t_since_closeout"]:
                        Cj[kk] = min(Cf[kk] + Tp, 10.0)
                    opt.append(dict(gid=gid, cid=cid, frame=f, slot=k, recv_id=int(pidf[j]), pass_T=Tp, pass_L=Lp,
                                    p_int=aux["pint"][k], t_to_dec=(m.dec - f) / C.FPS, is_dec=0,
                                    **Aj, **fbj, **Cj, handler_id=int(pidf[j]), d1_id=int(pidf[auxj["d1_idx"]]), rp_id=int(pidf[auxj["rp_idx"]])))
    return pd.DataFrame(out), meta, pd.DataFrame(opt)

if __name__ == "__main__":
    import sys, time, os
    for gid in map(int, sys.argv[1:]):
        t = time.time(); S, M, O = build_game_states(gid)
        S.to_pickle(f"{C.CACHE_DIR}/states_{gid}.pkl"); M.to_pickle(f"{C.CACHE_DIR}/meta_{gid}.pkl"); O.to_pickle(f"{C.CACHE_DIR}/options_{gid}.pkl")
        print(gid, len(S), "rows", len(O), "option rows", round(time.time() - t, 1), "s", flush=True)
