"""Closeouts revisited after Mannings, "Eleven Feet Isn't Eleven Feet" (same 10 ACB games).
1. Tracking-based closing velocity at the catch (defender velocity toward the receiver, 0.2 s before the catch),
   replacing the closeouts-event approach speed. Value model: dEPV ~ distance + velocity (+ interaction),
   chance bootstrap, leave-one-game-out; break-even distance by velocity tercile.
2. Decisions: matched hard vs slow closeouts at the same distance (shot / drive / pass / other), then the value
   of the two groups (dEPV and chance points): does the hard closeout trade a shot for a drive of equal value?
3. Selection: shot quality of the catcher's own shot by closing velocity (shots only) vs value over all outcomes.
Outputs: outputs/closeout_velocity_summary.json, outputs/closeout_velocity_rows.csv, figures/c_closeout_velocity.png
"""
import gzip, json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import config as C
from src.data import load_all_events, tracking_frames

OUT, FIG = C.OUT_DIR, C.FIG_DIR; rng = np.random.default_rng(23); R = {}
FPS = C.FPS; HOOP = np.array([-40.76, 0.0])
E = load_all_events()
CH = E["chances"].set_index("id")
FP = pd.read_csv(f"{OUT}/frame_predictions.csv.gz", usecols=["cid", "frame", "is_dec", "epv", "v_rb", "a_shot_clock"]).sort_values(["cid", "frame"])
fr = {c: g.frame.values for c, g in FP.groupby("cid")}; ep = {c: g.epv.values for c, g in FP.groupby("cid")}
sc = {c: g.a_shot_clock.values for c, g in FP.groupby("cid")}
vterm = FP.groupby("cid").v_rb.first().to_dict()
dec = FP[FP.is_dec == 1].groupby("cid").frame.first().to_dict()

co = E["closeouts"]; co = co[co.chanceId.isin(fr) & co.touchDistance.notna() & co.ballhandlerId.notna()].copy()
co["touchFrame"] = co.touchFrame.astype(int)

# ---------- tracking: defender and receiver positions around the catch ----------
LAG = [10, 5, 0, 5]                                    # frames: -0.4 s, -0.2 s, catch, +0.2 s
need = {}
for r in co.itertuples():
    for k in range(-LAG[0], LAG[3] + 1): need.setdefault(int(r.gid), set()).add(r.touchFrame + k)
TRK = {}
for g, fs in need.items():
    TRK[g] = {fi: {int(p["playerId"]): (p["xyz"][0], p["xyz"][1]) for p in rec["homePlayers"] + rec["awayPlayers"]}
              for fi, rec in tracking_frames(g, fs).items()}

def pos(g, f, pid):
    p = TRK[g].get(f, {}).get(int(pid)); return None if p is None else np.array(p, float)

rows = []
for r in co.itertuples():
    g, t, d_id, o_id = int(r.gid), r.touchFrame, r.ballhandlerDefId, r.ballhandlerId
    D0, O0 = pos(g, t, d_id), pos(g, t, o_id)
    Db, Db2, Da = pos(g, t - 5, d_id), pos(g, t - 10, d_id), pos(g, t + 5, d_id)
    if D0 is None or O0 is None or Db is None: continue
    u = (O0 - D0) / max(np.linalg.norm(O0 - D0), 1e-6)       # unit vector defender -> receiver at the catch
    v02 = (D0 - Db) / 0.2                                  # defender velocity over the 0.2 s before the catch
    v04 = (D0 - Db2) / 0.4 if Db2 is not None else np.full(2, np.nan)
    vcen = (Da - Db) / 0.4 if Da is not None else np.full(2, np.nan)
    f = fr[r.chanceId]; i0 = np.searchsorted(f, t - 0.4 * FPS, side="right") - 1
    if i0 < 0: continue
    f1 = t + 2 * FPS; term = f1 >= dec.get(r.chanceId, 1e9)
    e1 = vterm[r.chanceId] if term else ep[r.chanceId][min(np.searchsorted(f, f1), len(f) - 1)]
    t_app = (r.touchFrame - r.startFrame) / FPS
    loc = np.array(r.location, float)
    rows.append(dict(cid=r.chanceId, gid=g, dist=float(r.touchDistance), dist_trk=float(np.linalg.norm(O0 - D0)),
                     v_close=float(v02 @ u), v_close04=float(v04 @ u), v_close_cen=float(vcen @ u), v_speed=float(np.linalg.norm(v02)),
                     v_app=float((r.startDistance - r.touchDistance) / t_app) if (t_app >= 0.2 and not pd.isna(r.startDistance)) else np.nan,
                     d_epv=float(e1 - ep[r.chanceId][i0]), epv0=float(ep[r.chanceId][i0]), pts=float(CH.at[r.chanceId, "ptsScored"]),
                     action=r.bhrAction if isinstance(r.bhrAction, str) else "other", three=("three" in str(r.region)),
                     corner=("corner" in str(r.region)), hoop_d=float(np.linalg.norm(loc - HOOP)),
                     shot_clock=float(sc[r.chanceId][i0]) if not pd.isna(sc[r.chanceId][i0]) else np.nan, catcher=int(r.ballhandlerId)))
CO = pd.DataFrame(rows)
R["n"] = int(len(CO)); R["dist_check_corr"] = float(np.corrcoef(CO.dist, CO.dist_trk)[0, 1])
R["corr_vclose_vapp"] = float(CO[["v_close", "v_app"]].corr().iloc[0, 1])
R["v_close_quantiles"] = [round(float(q), 1) for q in CO.v_close.quantile([.1, 1 / 3, .5, 2 / 3, .9])]

# own shot after the catch: SkillCorner shotQuality of the chance's last shot if the catcher took it
SH = E["shots"].sort_values("startFrame").groupby("chanceId").tail(1).set_index("chanceId")
sqcol = "shotQuality" if "shotQuality" in SH.columns else [c for c in SH.columns if "uality" in c][0]
CO["sq"] = [SH.at[c, sqcol] if (c in SH.index and SH.at[c, "shooterId"] == p) else np.nan for c, p in zip(CO.cid, CO.catcher)]

# ---------- 1. value model ----------
def boot_fit(d, cols, y="d_epv", B=1000):
    z = lambda v: (v - v.mean()) / v.std()
    X = np.c_[np.ones(len(d)), *[z(d[c]) if c != "inter" else z(d.dist) * z(d.v_close) for c in cols]]
    yy = d[y].values; b = np.linalg.lstsq(X, yy, rcond=None)[0]
    cids = d.cid.values; u = np.unique(cids); idx = {c: np.where(cids == c)[0] for c in u}; bs = []
    for _ in range(B):
        ii = np.concatenate([idx[c] for c in rng.choice(u, len(u))]); bs.append(np.linalg.lstsq(X[ii], yy[ii], rcond=None)[0])
    bs = np.array(bs)
    return {c: [round(float(b[i + 1]), 4), round(float(np.percentile(bs[:, i + 1], 2.5)), 4), round(float(np.percentile(bs[:, i + 1], 97.5)), 4)] for i, c in enumerate(cols)}
CA = CO.dropna(subset=["v_app"])
R["value_model"] = dict(
    approach_speed_event=boot_fit(CA, ["dist", "v_app"]),
    closing_velocity_tracking=boot_fit(CO, ["dist", "v_close"]),
    closing_velocity_0p4s=boot_fit(CO.dropna(subset=["v_close04"]).assign(v_close=lambda d: d.v_close04), ["dist", "v_close"]),
    closing_velocity_centred=boot_fit(CO.dropna(subset=["v_close_cen"]).assign(v_close=lambda d: d.v_close_cen), ["dist", "v_close"]),
    with_interaction=boot_fit(CO, ["dist", "v_close", "inter"]),
    on_chance_points=boot_fit(CO, ["dist", "v_close"], y="pts"))
# per foot / per ft/s in raw units, with the 6-18 ft rule
W = CO[(CO.dist >= 6) & (CO.dist <= 18)].copy()
def raw_fit(d):
    X = np.c_[np.ones(len(d)), d.dist, d.v_close]; b = np.linalg.lstsq(X, d.d_epv.values, rcond=None)[0]; return b
b = raw_fit(W); R["rule_raw"] = dict(per_ft_per100=float(b[1] * 100), per_ftps_per100=float(b[2] * 100),
                                      feet_equivalent_of_1ftps=float(b[2] / b[1]), n=int(len(W)))
W["vbin"] = pd.qcut(W.v_close, 3, labels=["drifting / backing off", "medium", "sprinting at the catcher"])
BE = {}
for k, g in W.groupby("vbin", observed=True):
    bb = np.polyfit(g.dist, g.d_epv, 1); bs = []
    for _ in range(1000):
        gg = g.iloc[rng.integers(0, len(g), len(g))]; q = np.polyfit(gg.dist, gg.d_epv, 1); bs.append(-q[1] / q[0] if q[0] > 1e-4 else np.nan)
    BE[str(k)] = dict(n=int(len(g)), v_range=[round(float(g.v_close.min()), 1), round(float(g.v_close.max()), 1)],
                      per_ft_per100=float(bb[0] * 100), break_even=float(-bb[1] / bb[0]),
                      be_ci=[float(np.nanpercentile(bs, 5)), float(np.nanpercentile(bs, 95))])
R["break_even_by_velocity"] = BE
LO = []
for g in sorted(CO.gid.unique()):
    d = CO[CO.gid != g]; z = lambda v: (v - v.mean()) / v.std()
    X = np.c_[np.ones(len(d)), z(d.dist), z(d.v_close)]; bb = np.linalg.lstsq(X, d.d_epv.values, rcond=None)[0]
    LO.append(dict(game=int(g), dist=float(bb[1]), vel=float(bb[2])))
LO = pd.DataFrame(LO); R["logo_value"] = dict(dist=[float(LO.dist.min()), float(LO.dist.max())], vel=[float(LO.vel.min()), float(LO.vel.max())])

# ---------- 2. matched hard vs slow closeouts at the same distance ----------
lo_t, hi_t = CO.v_close.quantile([1 / 3, 2 / 3])
slow, hard = CO[CO.v_close <= lo_t].copy(), CO[CO.v_close >= hi_t].copy()
pairs, used = [], set()
for i, h in hard.sample(frac=1, random_state=1).iterrows():
    c = slow[(slow.three == h.three) & (slow.corner == h.corner) & ((slow.dist - h.dist).abs() <= 1.0)
             & ((slow.hoop_d - h.hoop_d).abs() <= 4) & (~slow.index.isin(used))]
    if not pd.isna(h.shot_clock): c = c[(c.shot_clock - h.shot_clock).abs().fillna(0) <= 6]
    if len(c) == 0: continue
    j = (c.dist - h.dist).abs().idxmin(); used.add(j); pairs.append((i, j))
H, S_ = CO.loc[[p[0] for p in pairs]], CO.loc[[p[1] for p in pairs]]
def mix(d): return {a: round(float((d.action == a).mean() * 100), 1) for a in ["shot", "drive", "pass", "other"]}
def pboot(a, b, f, B=4000):
    x, y = np.array([f(r) for r in a.itertuples()], float), np.array([f(r) for r in b.itertuples()], float); n = len(x); bs = []
    for _ in range(B):
        k = rng.integers(0, n, n); bs.append(np.nanmean(x[k]) - np.nanmean(y[k]))
    return [round(float(np.nanmean(x) - np.nanmean(y)), 4), round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]
R["matched"] = dict(n_pairs=len(pairs), mean_dist=[round(float(H.dist.mean()), 2), round(float(S_.dist.mean()), 2)],
                    mean_v_close=[round(float(H.v_close.mean()), 1), round(float(S_.v_close.mean()), 1)],
                    hard_mix=mix(H), slow_mix=mix(S_),
                    shot_diff_pp=[v * 100 for v in pboot(H, S_, lambda r: r.action == "shot")],
                    drive_diff_pp=[v * 100 for v in pboot(H, S_, lambda r: r.action == "drive")],
                    d_epv_diff=pboot(H, S_, lambda r: r.d_epv), pts_diff=pboot(H, S_, lambda r: r.pts),
                    hard_d_epv=float(H.d_epv.mean()), slow_d_epv=float(S_.d_epv.mean()),
                    hard_pts=float(H.pts.mean()), slow_pts=float(S_.pts.mean()))
# value by decision, all closeouts (is a drive worth what the shot was?)
R["value_by_action"] = {a: dict(n=int(len(g)), d_epv=round(float(g.d_epv.mean()), 3), pts=round(float(g.pts.mean()), 3))
                        for a, g in CO.groupby("action")}

# ---------- 3. selection: shot quality on shots only ----------
SQ = CO.dropna(subset=["sq"]).copy(); SQ["vbin"] = pd.qcut(SQ.v_close, 3, labels=["slow", "medium", "hard"])
R["selection"] = dict(n_shots=int(len(SQ)), sq_by_velocity={str(k): round(float(g.sq.mean()), 1) for k, g in SQ.groupby("vbin", observed=True)},
                      sq_fit=boot_fit(SQ, ["dist", "v_close"], y="sq"),
                      shot_rate_by_velocity={str(k): round(float((g.action == "shot").mean() * 100), 1)
                                             for k, g in CO.assign(vbin=pd.qcut(CO.v_close, 3, labels=["slow", "medium", "hard"])).groupby("vbin", observed=True)})

CO.to_csv(f"{OUT}/closeout_velocity_rows.csv", index=False)
json.dump(R, open(f"{OUT}/closeout_velocity_summary.json", "w"), indent=1, default=float)

# ---------- figure ----------
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
vm = R["value_model"]
labs = [("approach_speed_event", "event approach speed\n(previous model)", "v_app"), ("closing_velocity_tracking", "tracking velocity\ntoward catcher, at catch", "v_close")]
for k, (key, lab, vc) in enumerate(labs):
    for j, (c, col) in enumerate([("dist", "#1d3f73"), (vc, "#c23b33")]):
        m, l, h = vm[key][c]; y = k * 3 + j
        ax[0].errorbar(m, y, xerr=[[m - l], [h - m]], fmt="o", c=col, capsize=3)
        ax[0].annotate(f"{m:+.3f}", (m, y), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8)
ax[0].set_yticks([0, 1, 3, 4], ["distance at catch", "approach speed", "distance at catch", "closing velocity"])
ax[0].axvline(0, c="k", lw=.6); ax[0].invert_yaxis(); ax[0].set(xlabel="ΔEPV per SD (points)", title="Value of the closeout: distance vs speed")
for t, (k, lab) in enumerate([(0, labs[0][1]), (1, labs[1][1])]): ax[0].text(ax[0].get_xlim()[0], t * 3 - .6, lab.replace("\n", " "), fontsize=8, color="#5b6878")
mt = R["matched"]; acts = ["shot", "drive", "pass", "other"]; colors = ["#1d3f73", "#e07a1f", "#7c3aed", "#9aa8b8"]
for i, (nm, mx) in enumerate([("slow", mt["slow_mix"]), ("hard", mt["hard_mix"])]):
    left = 0
    for a, c in zip(acts, colors):
        ax[1].barh(i, mx[a], left=left, color=c); ax[1].text(left + mx[a] / 2, i, f"{mx[a]:.0f}", ha="center", va="center", color="white", fontsize=8); left += mx[a]
ax[1].set_yticks([0, 1], [f"slow closeouts\n(EPV {mt['slow_d_epv']:+.3f}, pts {mt['slow_pts']:.2f})", f"hard closeouts\n(EPV {mt['hard_d_epv']:+.3f}, pts {mt['hard_pts']:.2f})"])
ax[1].legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in colors], acts, ncol=4, fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.12))
ax[1].set(xlim=(0, 100), title=f"{mt['n_pairs']} matched pairs, same distance ({mt['mean_dist'][1]:.1f} vs {mt['mean_dist'][0]:.1f} ft): what the catcher did (%)")
ax[1].title.set_fontsize(9)
for k, (nm, v) in enumerate(BE.items()):
    g = W[W.vbin == nm]; xs = np.linspace(6, 18, 2); bb = np.polyfit(g.dist, g.d_epv, 1)
    ax[2].plot(xs, np.polyval(bb, xs), c=["#15803d", "#b45309", "#c23b33"][k], label=f"{nm}: break-even {v['break_even']:.1f} ft (n={v['n']})")
ax[2].axhline(0, c="k", lw=.6); ax[2].legend(fontsize=7, frameon=False); ax[2].set(xlabel="defender distance at the catch (ft)", ylabel="ΔEPV (points)", title="Closeout value by distance, split by closing velocity")
for a in ax: a.spines[["top", "right"]].set_visible(False)
fig.suptitle("Closeouts with tracking-based closing velocity (10 games). Left: chance-bootstrap 95% CI.", fontsize=10)
plt.tight_layout(); plt.savefig(f"{FIG}/c_closeout_velocity.png", bbox_inches="tight", dpi=130); plt.close()
print(json.dumps(R, indent=1, default=float))

# ---------- 4. sensitivity: matched decision split with other speed definitions and extremes ----------
def matched_split(d, col, q=1 / 3, seed=1):
    d = d.dropna(subset=[col]); lo_, hi_ = d[col].quantile([q, 1 - q]); s_, h_ = d[d[col] <= lo_], d[d[col] >= hi_]; used, P = set(), []
    for i, h in h_.sample(frac=1, random_state=seed).iterrows():
        c = s_[(s_.three == h.three) & (s_.corner == h.corner) & ((s_.dist - h.dist).abs() <= 1.0) & ((s_.hoop_d - h.hoop_d).abs() <= 4) & (~s_.index.isin(used))]
        if not pd.isna(h.shot_clock): c = c[(c.shot_clock - h.shot_clock).abs().fillna(0) <= 6]
        if len(c) == 0: continue
        j = (c.dist - h.dist).abs().idxmin(); used.add(j); P.append((i, j))
    a, b = d.loc[[p[0] for p in P]], d.loc[[p[1] for p in P]]
    return dict(n_pairs=len(P), shot_pp=[v * 100 for v in pboot(a, b, lambda r: r.action == "shot")],
                drive_pp=[v * 100 for v in pboot(a, b, lambda r: r.action == "drive")], d_epv=pboot(a, b, lambda r: r.d_epv))
R["matched_sensitivity"] = {"v_close 0.2s, terciles": matched_split(CO, "v_close"), "v_close 0.2s, quartiles": matched_split(CO, "v_close", .25),
                            "v_close 0.4s, terciles": matched_split(CO, "v_close04"), "event approach speed, terciles": matched_split(CO, "v_app"),
                            "event approach speed, quartiles": matched_split(CO, "v_app", .25),
                            "v_close 0.2s, terciles, other seed": matched_split(CO, "v_close", seed=7)}
json.dump(R, open(f"{OUT}/closeout_velocity_summary.json", "w"), indent=1, default=float)
print(json.dumps(R["matched_sensitivity"], indent=0))

# ---------- 5. event approach speed: break-even by tercile, LOGO, scale; final figure ----------
CO["e1"] = CO.d_epv + CO.epv0
R["sd"] = dict(dist=float(CO.dist.std()), v_app=float(CO.v_app.std()), v_close=float(CO.v_close.std()))
WA = CO[(CO.dist >= 6) & (CO.dist <= 18)].dropna(subset=["v_app"]).copy()
WA["abin"] = pd.qcut(WA.v_app, 3, labels=["slow approach", "medium", "hard approach"])
BEA = {}
for k, g in WA.groupby("abin", observed=True):
    bb = np.polyfit(g.dist, g.d_epv, 1); bs = []
    for _ in range(1000):
        gg = g.iloc[rng.integers(0, len(g), len(g))]; q = np.polyfit(gg.dist, gg.d_epv, 1); bs.append(-q[1] / q[0] if q[0] > 1e-4 else np.nan)
    BEA[str(k)] = dict(n=int(len(g)), v_range=[round(float(g.v_app.min()), 1), round(float(g.v_app.max()), 1)], per_ft_per100=float(bb[0] * 100),
                       break_even=float(-bb[1] / bb[0]), be_ci=[float(np.nanpercentile(bs, 5)), float(np.nanpercentile(bs, 95))])
R["break_even_by_approach_speed"] = BEA
ba = np.linalg.lstsq(np.c_[np.ones(len(WA)), WA.dist, WA.v_app], WA.d_epv.values, rcond=None)[0]
R["rule_raw_approach"] = dict(per_ft_per100=float(ba[1] * 100), per_ftps_per100=float(ba[2] * 100), ftps_worth_one_ft=float(-ba[1] / ba[2]))
LA = []
for g in sorted(CA.gid.unique()):
    d = CA[CA.gid != g]; z = lambda v: (v - v.mean()) / v.std()
    bb = np.linalg.lstsq(np.c_[np.ones(len(d)), z(d.dist), z(d.v_app)], d.d_epv.values, rcond=None)[0]
    ms_ = matched_split(CO[CO.gid != g], "v_app"); LA.append(dict(game=int(g), dist=float(bb[1]), v_app=float(bb[2]), shot_pp=ms_["shot_pp"][0], d_epv=ms_["d_epv"][0]))
LA = pd.DataFrame(LA)
R["logo_approach"] = {k: [float(LA[k].min()), float(LA[k].max())] for k in ["dist", "v_app", "shot_pp", "d_epv"]}
mA = matched_split(CO, "v_app"); R["matched_approach_detail"] = mA
# chance points and EPV after, for the approach-speed matched pairs
def pairs_of(d, col, q=1 / 3, seed=1):
    d = d.dropna(subset=[col]); lo_, hi_ = d[col].quantile([q, 1 - q]); s_, h_ = d[d[col] <= lo_], d[d[col] >= hi_]; used, P = set(), []
    for i, h in h_.sample(frac=1, random_state=seed).iterrows():
        c = s_[(s_.three == h.three) & (s_.corner == h.corner) & ((s_.dist - h.dist).abs() <= 1.0) & ((s_.hoop_d - h.hoop_d).abs() <= 4) & (~s_.index.isin(used))]
        if not pd.isna(h.shot_clock): c = c[(c.shot_clock - h.shot_clock).abs().fillna(0) <= 6]
        if len(c) == 0: continue
        j = (c.dist - h.dist).abs().idxmin(); used.add(j); P.append((i, j))
    return d.loc[[p[0] for p in P]], d.loc[[p[1] for p in P]]
HA, SA = pairs_of(CO, "v_app")
R["matched_approach"] = dict(n_pairs=len(HA), mean_dist=[float(HA.dist.mean()), float(SA.dist.mean())], mean_v_app=[float(HA.v_app.mean()), float(SA.v_app.mean())],
                             hard_mix=mix(HA), slow_mix=mix(SA), epv_before_diff=pboot(HA, SA, lambda r: r.epv0),
                             d_epv_diff=pboot(HA, SA, lambda r: r.d_epv), pts_diff=pboot(HA, SA, lambda r: r.pts),
                             hard_d_epv=float(HA.d_epv.mean()), slow_d_epv=float(SA.d_epv.mean()))
json.dump(R, open(f"{OUT}/closeout_velocity_summary.json", "w"), indent=1, default=float)

fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
items = [("distance at catch", vm["approach_speed_event"]["dist"], "#1d3f73"), ("approach speed (event)", vm["approach_speed_event"]["v_app"], "#c23b33"),
         ("closing velocity at catch (tracking)", vm["closing_velocity_tracking"]["v_close"], "#e07a1f")]
for y, (lab, (m, l, h), col) in enumerate(items):
    ax[0].errorbar(m, y, xerr=[[m - l], [h - m]], fmt="o", c=col, capsize=3); ax[0].annotate(f"{m:+.3f}", (m, y), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8)
ax[0].set_yticks(range(3), [i[0] for i in items]); ax[0].invert_yaxis(); ax[0].axvline(0, c="k", lw=.6)
ax[0].set(xlabel="ΔEPV to the offense per SD (points)", title=f"Value of a closeout (n={R['n']})"); ax[0].set_ylim(2.5, -.6)
bars = [("slow approach", R["matched_approach"]["slow_mix"], R["matched_approach"]["slow_d_epv"]), ("hard approach", R["matched_approach"]["hard_mix"], R["matched_approach"]["hard_d_epv"]),
        ("drifting at catch", R["matched"]["slow_mix"], R["matched"]["slow_d_epv"]), ("sprinting at catch", R["matched"]["hard_mix"], R["matched"]["hard_d_epv"])]
for i, (nm, mx, dv) in enumerate(bars):
    left = 0; yy = i + (i >= 2) * .5
    for a, c in zip(acts, colors):
        ax[1].barh(yy, mx[a], left=left, color=c); ax[1].text(left + mx[a] / 2, yy, f"{mx[a]:.0f}", ha="center", va="center", color="white", fontsize=8); left += mx[a]
ax[1].set_yticks([0, 1, 2.5, 3.5], [f"{b[0]}\nΔEPV {b[2]:+.2f}" for b in bars], fontsize=8); ax[1].invert_yaxis(); ax[1].set_xlim(0, 100)
ax[1].legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in colors], acts, ncol=4, fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.1))
ax[1].set_title(f"Matched pairs at the same distance (~11.5 ft): what the catcher did (%)\ntop: event approach speed ({R['matched_approach']['n_pairs']} pairs); bottom: velocity at catch ({R['matched']['n_pairs']} pairs)", fontsize=9)
for k, (nm, v) in enumerate(BEA.items()):
    g = WA[WA.abin == nm]; xs = np.linspace(6, 18, 2); bb = np.polyfit(g.dist, g.d_epv, 1)
    ax[2].plot(xs, np.polyval(bb, xs), c=["#15803d", "#b45309", "#c23b33"][k], label=f"{nm} ({v['v_range'][0]:.0f}–{v['v_range'][1]:.0f} ft/s): break-even {v['break_even']:.1f} ft")
ax[2].axhline(0, c="k", lw=.6); ax[2].legend(fontsize=7, frameon=False); ax[2].set(xlabel="defender distance at the catch (ft)", ylabel="ΔEPV to the offense (points)", title="Closeout value by distance, split by approach speed")
for a in ax: a.spines[["top", "right"]].set_visible(False)
fig.suptitle("Closeouts: distance vs speed, 10 games (ΔEPV from 0.4 s before the catch to 2 s after; chance-bootstrap 95% CI)", fontsize=10)
plt.tight_layout(); plt.savefig(f"{FIG}/c_closeout_velocity.png", bbox_inches="tight", dpi=130); plt.close()
print(json.dumps({k: R[k] for k in ["sd", "break_even_by_approach_speed", "rule_raw_approach", "logo_approach", "matched_approach"]}, indent=0))
