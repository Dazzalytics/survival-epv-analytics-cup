"""Robustness of the closeout headline results (2026-12-01).
1. Stress tests for the hard-vs-slow result: within-game label shuffle (regression and matched pairs),
   split-half replication over all 126 splits of the 10 games, and Benjamini-Hochberg over the original 35 claims
   plus the claims added since.
2. Measurement window: ΔEPV from 0.4 s before the catch to +1 s, +2 s (default), +3 s and the end of the chance;
   also starting at the catch.
3. Rotation confound: kick-out after a drive / paint touch vs a perimeter swing, and whether the closer was the
   catcher's own man; balance in the matched pairs, re-matching on both, and subgroups.
Outputs: outputs/robust_closeouts_summary.json, figures/c_robust_closeouts.png
"""
import json, itertools, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import norm
import config as C
from src.data import load_all_events

OUT, FIG = C.OUT_DIR, C.FIG_DIR; FPS = C.FPS; rng = np.random.default_rng(41); R = {}
E = load_all_events(); CH = E["chances"].set_index("id")
CO = pd.read_csv(f"{OUT}/closeout_velocity_rows.csv")
ev = E["closeouts"]
# attach the event frames (match on chance + catch distance, nearest)
tf, sf, did = [], [], []
for r in CO.itertuples():
    g = ev[ev.chanceId == r.cid]; j = (g.touchDistance - r.dist).abs().idxmin()
    tf.append(int(g.at[j, "touchFrame"])); sf.append(int(g.at[j, "startFrame"])); did.append(int(g.at[j, "ballhandlerDefId"]))
CO["touchFrame"], CO["startFrame"], CO["closer"] = tf, sf, did

FP = pd.read_csv(f"{OUT}/frame_predictions.csv.gz", usecols=["cid", "frame", "is_dec", "epv", "v_rb"]).sort_values(["cid", "frame"])
fr = {c: g.frame.values for c, g in FP.groupby("cid")}; ep = {c: g.epv.values for c, g in FP.groupby("cid")}
vrb = FP.groupby("cid").v_rb.first().to_dict(); dec = FP[FP.is_dec == 1].groupby("cid").frame.first().to_dict()
def epv_at(cid, f):
    a = fr[cid]; i = np.searchsorted(a, f, side="right") - 1
    return ep[cid][max(i, 0)]
def d_window(r, start, end_s):
    f0 = r.touchFrame + start * FPS; e0 = epv_at(r.cid, f0)
    if end_s == "end": return vrb[r.cid] - e0
    f1 = r.touchFrame + end_s * FPS
    e1 = vrb[r.cid] if f1 >= dec.get(r.cid, 1e12) else epv_at(r.cid, f1)
    return e1 - e0
WIN = {"-0.4 s to +1 s": (-0.4, 1), "-0.4 s to +2 s (default)": (-0.4, 2), "-0.4 s to +3 s": (-0.4, 3),
       "-0.4 s to end of chance": (-0.4, "end"), "catch to +2 s": (0, 2)}
for k, (a, b) in WIN.items(): CO[k] = [d_window(r, a, b) for r in CO.itertuples()]
R["default_window_check"] = float(np.abs(CO["-0.4 s to +2 s (default)"] - CO.d_epv).max())

# ---------- matching ----------
def pairs_of(d, col="v_app", q=1 / 3, seed=1, extra=()):
    d = d.dropna(subset=[col]); lo, hi = d[col].quantile([q, 1 - q]); s_, h_ = d[d[col] <= lo], d[d[col] >= hi]; used, P = set(), []
    for i, hh in h_.sample(frac=1, random_state=seed).iterrows():
        c = s_[(s_.three == hh.three) & (s_.corner == hh.corner) & ((s_.dist - hh.dist).abs() <= 1.0) & ((s_.hoop_d - hh.hoop_d).abs() <= 4) & (~s_.index.isin(used))]
        for e in extra: c = c[c[e] == hh[e]]
        if not pd.isna(hh.shot_clock): c = c[(c.shot_clock - hh.shot_clock).abs().fillna(0) <= 6]
        if len(c) == 0: continue
        j = (c.dist - hh.dist).abs().idxmin(); used.add(j); P.append((i, j))
    return d.loc[[p[0] for p in P]], d.loc[[p[1] for p in P]]
def pdiff(a, b, col, B=4000):
    x, y = a[col].values.astype(float), b[col].values.astype(float); n = len(x)
    if n < 5: return [None, None, None, n]
    bs = np.array([x[k].mean() - y[k].mean() for k in rng.integers(0, n, (B, n))])
    return [round(float(x.mean() - y.mean()), 4), round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4), n]
CO["shot"] = (CO.action == "shot") * 100.0; CO["drive"] = (CO.action == "drive") * 100.0
CA = CO.dropna(subset=["v_app"]).copy()
H0, S0 = pairs_of(CA)
R["matched_full"] = dict(n=len(H0), d_epv=pdiff(H0, S0, "d_epv"), shot=pdiff(H0, S0, "shot"), drive=pdiff(H0, S0, "drive"))

# ---------- 1a. within-game shuffle ----------
def reg_coef(d, y, v):
    z = lambda s: (s - s.mean()) / s.std()
    X = np.c_[np.ones(len(d)), z(d.dist), v, d.three.astype(float), d.corner.astype(float), z(d.hoop_d), z(d.shot_clock.fillna(d.shot_clock.mean()))]
    return np.linalg.lstsq(X, d[y].values, rcond=None)[0][2]
zv = (CA.v_app - CA.v_app.mean()) / CA.v_app.std()
obs = {y: reg_coef(CA, y, zv.values) for y in ["d_epv", "shot", "drive"]}
gidx = [np.where(CA.gid.values == g)[0] for g in CA.gid.unique()]
NP = 5000; perm = {y: [] for y in obs}
for _ in range(NP):
    v = zv.values.copy()
    for ix in gidx: v[ix] = v[rng.permutation(ix)]
    for y in obs: perm[y].append(reg_coef(CA, y, v))
R["shuffle_regression"] = {y: dict(coef_per_sd=round(float(obs[y]), 4), p=float((np.sum(np.abs(perm[y]) >= abs(obs[y])) + 1) / (NP + 1))) for y in obs}
NM = 400; pm = {"d_epv": [], "shot": []}
for k in range(NM):
    d = CA.copy(); va = d.v_app.values.copy()
    for ix in gidx: va[ix] = va[rng.permutation(ix)]
    d["v_app"] = va; h, s = pairs_of(d, seed=k)
    pm["d_epv"].append(h.d_epv.mean() - s.d_epv.mean()); pm["shot"].append(h.shot.mean() - s.shot.mean())
R["shuffle_matched"] = {y: dict(obs=round(float(R["matched_full"][y][0]), 4), p=float((np.sum(np.abs(pm[y]) >= abs(R["matched_full"][y][0])) + 1) / (NM + 1)),
                             null_95=[round(float(np.percentile(pm[y], 2.5)), 4), round(float(np.percentile(pm[y], 97.5)), 4)]) for y in pm}

# ---------- 1b. split-half over all 126 splits ----------
games = sorted(CO.gid.unique()); SPL = []
for A in itertools.combinations(games[1:], 4):
    A = set((games[0],) + A); out = {}
    for nm, gs in [("a", A), ("b", set(games) - A)]:
        d = CA[CA.gid.isin(gs)]; h, s = pairs_of(d)
        W = CO[CO.gid.isin(gs) & (CO.dist >= 6) & (CO.dist <= 18)]; sl = np.polyfit(W.dist, W.d_epv, 1)
        out[nm] = dict(epv=h.d_epv.mean() - s.d_epv.mean(), shot=h.shot.mean() - s.shot.mean(), drive=h.drive.mean() - s.drive.mean(),
                       coef=reg_coef(d, "d_epv", ((d.v_app - d.v_app.mean()) / d.v_app.std()).values), slope=sl[0] * 100, be=-sl[1] / sl[0], n=len(h))
    SPL.append(out)
def share(key, sign):
    both = np.mean([(s_["a"][key] * sign > 0) and (s_["b"][key] * sign > 0) for s_ in SPL]) * 100
    each = np.mean([s_[h][key] * sign > 0 for s_ in SPL for h in "ab"]) * 100
    return dict(both_halves_pct=round(float(both), 1), each_half_pct=round(float(each), 1),
                half_range=[round(float(min(min(s_["a"][key], s_["b"][key]) for s_ in SPL)), 3), round(float(max(max(s_["a"][key], s_["b"][key]) for s_ in SPL)), 3)])
R["split_half"] = dict(n_splits=len(SPL), hard_minus_slow_epv=share("epv", -1), hard_minus_slow_shot=share("shot", -1), hard_minus_slow_drive=share("drive", 1),
                       approach_coef=share("coef", -1), slope_per_ft=share("slope", 1),
                       break_even_range=[round(float(min(min(s_["a"]["be"], s_["b"]["be"]) for s_ in SPL)), 2), round(float(max(max(s_["a"]["be"], s_["b"]["be"]) for s_ in SPL)), 2)],
                       pairs_per_half_median=float(np.median([s_[h]["n"] for s_ in SPL for h in "ab"])))

# ---------- 2. measurement window ----------
WR = {}
for k in WIN:
    W = CO[(CO.dist >= 6) & (CO.dist <= 18)]; b = np.polyfit(W.dist, W[k], 1); bs = []
    for _ in range(1000):
        ww = W.iloc[rng.integers(0, len(W), len(W))]; q = np.polyfit(ww.dist, ww[k], 1); bs.append([q[0] * 100, -q[1] / q[0] if q[0] > 1e-4 else np.nan])
    bs = np.array(bs)
    WR[k] = dict(per_ft_per100=[round(float(b[0] * 100), 2), round(float(np.percentile(bs[:, 0], 2.5)), 2), round(float(np.percentile(bs[:, 0], 97.5)), 2)],
                 break_even=round(float(-b[1] / b[0]), 2), break_even_ci=[round(float(np.nanpercentile(bs[:, 1], 5)), 2), round(float(np.nanpercentile(bs[:, 1], 95)), 2)],
                 hard_minus_slow=pdiff(H0, S0, k), approach_coef_per_sd=round(float(reg_coef(CA, k, zv.values)), 4))
R["window"] = WR

# ---------- 3. rotation confound ----------
DR = E["drives"]; PA = E["passes"]; MU = E["matchups"]; TO = E["touches"]
PAINT = {"key", "ra"}
kick, paint_pass, own, prev_pick = [], [], [], []
for r in CO.itertuples():
    d = DR[(DR.chanceId == r.cid) & (DR.endFrame <= r.touchFrame) & (DR.endFrame >= r.touchFrame - 3 * FPS)]
    p = PA[(PA.chanceId == r.cid) & (PA.receiverId == r.catcher) & ((PA.endFrame - r.touchFrame).abs() <= 3)]
    pr = p.iloc[-1].passerRegion if len(p) else None
    t = TO[(TO.chanceId == r.cid) & (TO.endFrame <= r.touchFrame) & (TO.endFrame >= r.touchFrame - 3 * FPS)]
    in_paint = any(PAINT & set(x) for x in t.regionsIn) if len(t) else False
    kick.append(bool(len(d)) or (pr in PAINT) or in_paint); paint_pass.append(pr in PAINT)
    pf = int(p.iloc[-1].startFrame) if len(p) else r.touchFrame - 15
    m = MU[(MU.chanceId == r.cid) & (MU.offPlayerId == r.catcher) & (MU.startFrame <= pf) & (MU.endFrame >= pf)]
    own.append(bool(len(m)) and int(m.iloc[-1].defPlayerId) == r.closer)
    k_ = E["picks"]; prev_pick.append(bool(len(k_[(k_.chanceId == r.cid) & (k_.frame <= r.touchFrame) & (k_.frame >= r.touchFrame - 4 * FPS)])))
CO["kickout"], CO["own_man"], CO["after_pick"] = kick, own, prev_pick
CA = CO.dropna(subset=["v_app"]).copy(); H0, S0 = pairs_of(CA)
bal = {c: dict(hard=round(float(H0[c].mean() * 100), 1), slow=round(float(S0[c].mean() * 100), 1)) for c in ["kickout", "own_man", "after_pick"]}
bal["start_distance_ft"] = dict(hard=round(float((H0.dist + H0.v_app * (H0.touchFrame - H0.startFrame) / FPS).mean()), 1),
                                slow=round(float((S0.dist + S0.v_app * (S0.touchFrame - S0.startFrame) / FPS).mean()), 1))
bal["epv_before_catch"] = dict(hard=round(float(H0.epv0.mean()), 3), slow=round(float(S0.epv0.mean()), 3))
H1, S1 = pairs_of(CA, extra=("kickout", "own_man"))
H2, S2 = pairs_of(CA, extra=("kickout", "own_man", "after_pick"))
sub = {}
for nm, msk in [("closer is the catcher's own man", CA.own_man), ("closer is a rotating helper", ~CA.own_man),
                ("perimeter swing (no drive or paint touch)", ~CA.kickout), ("kick-out after a drive or paint touch", CA.kickout)]:
    h, s = pairs_of(CA[msk]); sub[nm] = dict(n_closeouts=int(msk.sum()), pairs=len(h), d_epv=pdiff(h, s, "d_epv"), shot=pdiff(h, s, "shot"), drive=pdiff(h, s, "drive"))
def regc(d, y):
    z = lambda s: (s - s.mean()) / s.std()
    X = np.c_[np.ones(len(d)), z(d.dist), z(d.v_app), d.three.astype(float), d.corner.astype(float), z(d.hoop_d), z(d.shot_clock.fillna(d.shot_clock.mean())),
              d.kickout.astype(float), d.own_man.astype(float), d.after_pick.astype(float), z(d.epv0)]
    yy = d[y].values; b = np.linalg.lstsq(X, yy, rcond=None)[0]; cids = d.cid.values; u = np.unique(cids); ix = {c: np.where(cids == c)[0] for c in u}; bs = []
    for _ in range(1000):
        ii = np.concatenate([ix[c] for c in rng.choice(u, len(u))]); bs.append(np.linalg.lstsq(X[ii], yy[ii], rcond=None)[0][2])
    return [round(float(b[2]), 4), round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]
R["confound"] = dict(shares_all=dict(kickout=round(float(CA.kickout.mean() * 100), 1), own_man=round(float(CA.own_man.mean() * 100), 1), after_pick=round(float(CA.after_pick.mean() * 100), 1)),
                     balance_in_matched_pairs=bal,
                     rematched_on_kickout_and_own_man=dict(n=len(H1), d_epv=pdiff(H1, S1, "d_epv"), shot=pdiff(H1, S1, "shot"), drive=pdiff(H1, S1, "drive")),
                     rematched_plus_after_pick=dict(n=len(H2), d_epv=pdiff(H2, S2, "d_epv"), shot=pdiff(H2, S2, "shot"), drive=pdiff(H2, S2, "drive")),
                     subgroups=sub,
                     regression_with_all_controls=dict(d_epv_per_sd_approach=regc(CA, "d_epv"), shot_per_sd_approach=regc(CA, "shot"), drive_per_sd_approach=regc(CA, "drive")))

# ---------- 1c. Benjamini-Hochberg over the original 35 claims plus the new ones ----------
F = json.load(open(f"{OUT}/final_checks_summary.json"))["bh"]["table"]
SB = json.load(open(f"{OUT}/storyline_batch_summary.json"))
def p_ci(est, lo, hi):
    se = (hi - lo) / 3.92; return float(2 * (1 - norm.cdf(abs(est) / se))) if se > 0 else 0.0
new = [("1.3", "Hard − slow closeout, matched: ΔEPV", *R["matched_full"]["d_epv"][:3]),
       ("1.3", "Hard − slow closeout, matched: shot rate", *R["matched_full"]["shot"][:3]),
       ("1.3", "Hard − slow closeout, matched: drive rate", *R["matched_full"]["drive"][:3]),
       ("1.12", "Closeout from 12+ ft vs within 9 ft", *[x / 100 for x in [SB["cost_table"][6]["value"], SB["cost_table"][6]["lo"], SB["cost_table"][6]["hi"]]]),
       ("1.12", "Switch − over: handler's own shot, FG − shot quality", *SB["switch_finishing_breakdown"]["by_handler"]["True"]["diff"][:3]),
       ("1.12", "Switch − over: time from pick to shot", *SB["time_cost"]["late_shot_by_pick_clock"]["elapsed_diff"][:3]),
       ("1.12", "Hunt − attack after a switch: chance value", *SB["time_cost"]["hunt_minus_attack_after_switch"]["v"][:3]),
       ("1.12", "Season, same shooter: tight − open contest FG%", *SB["season_contest"]["plus_minus_open"][:3]),
       ("1.12", "Season, same shooter: contested − uncontested 3-pt FG%", *SB["season_contest"]["contested_minus_uncontested_3pt"][:3])]
T = [dict(section=r["section"], claim=r["claim"], est=r["est"], p=r["p"], origin="original 35") for r in F]
for s_, c_, e, lo, hi in new: T.append(dict(section=s_, claim=c_, est=e, p=p_ci(e, lo, hi), origin="added 2026-12-01"))
# use the permutation p for the matched results where it is larger (more conservative)
for t in T:
    if t["claim"] == "Hard − slow closeout, matched: ΔEPV": t["p"] = max(t["p"], R["shuffle_matched"]["d_epv"]["p"])
    if t["claim"] == "Hard − slow closeout, matched: shot rate": t["p"] = max(t["p"], R["shuffle_matched"]["shot"]["p"])
p = np.array([t["p"] for t in T]); o = np.argsort(p); q = np.empty_like(p); m = len(p); prev = 1.0
for rk, i in reversed(list(enumerate(o, 1))): prev = min(prev, p[i] * m / rk); q[i] = prev
for t, qq in zip(T, q): t["q"] = round(float(qq), 4); t["survives"] = bool(qq < 0.05); t["p"] = round(float(t["p"]), 5)
R["bh"] = dict(n_tests=m, n_survive=int(sum(t["survives"] for t in T)), new_survive=[t["claim"] for t in T if t["origin"] != "original 35" and t["survives"]],
               new_fail=[t["claim"] for t in T if t["origin"] != "original 35" and not t["survives"]],
               original_changed=[t["claim"] for t, r in zip(T, F) if t["survives"] != r["survives"]], table=sorted(T, key=lambda t: t["p"]))
CO.to_csv(f"{OUT}/robust_closeouts_rows.csv", index=False)
json.dump(R, open(f"{OUT}/robust_closeouts_summary.json", "w"), indent=1, default=float)

# ---------- figure ----------
fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
ks = list(WIN); y = np.arange(len(ks))
for i, k in enumerate(ks):
    m_, lo, hi, n = WR[k]["hard_minus_slow"]; ax[0].errorbar(m_, i, xerr=[[m_ - lo], [hi - m_]], fmt="o", c="#c23b33", capsize=3)
    ax[0].annotate(f"{m_:+.3f}  | {WR[k]['per_ft_per100'][0]:+.1f}/ft, BE {WR[k]['break_even']:.1f} ft", (m_, i), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=7.5)
ax[0].set_yticks(y, ks, fontsize=8); ax[0].invert_yaxis(); ax[0].axvline(0, c="k", lw=.6)
ax[0].set(xlabel="hard − slow closeout, ΔEPV (matched pairs)", title="Measurement window (label: value per foot, break-even)")
labs = [("all matched pairs", R["matched_full"]), ("re-matched on kick-out + own man", R["confound"]["rematched_on_kickout_and_own_man"]),
        ("… + pick in the last 4 s", R["confound"]["rematched_plus_after_pick"])] + [(k, v) for k, v in sub.items()]
for i, (k, v) in enumerate(labs):
    m_, lo, hi, n = v["d_epv"]
    if m_ is None: continue
    ax[1].errorbar(m_, i, xerr=[[m_ - lo], [hi - m_]], fmt="o", c="#7c3aed" if i < 3 else "#9aa8b8", capsize=3)
    ax[1].annotate(f"{m_:+.3f} (n={n})", (m_, i), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=7.5)
ax[1].set_yticks(range(len(labs)), [l[0] for l in labs], fontsize=8); ax[1].invert_yaxis(); ax[1].axvline(0, c="k", lw=.6)
ax[1].set(xlabel="hard − slow closeout, ΔEPV", title="Rotation confound: re-matching and subgroups")
ax[2].hist(pm["d_epv"], bins=30, color="#9aa8b8"); ax[2].axvline(R["matched_full"]["d_epv"][0], c="#c23b33", lw=2)
ax[2].set(xlabel="hard − slow ΔEPV with approach speed shuffled within game", ylabel="shuffles",
          title=f"Shuffle test: p = {R['shuffle_matched']['d_epv']['p']:.3f}; split-half: both halves agree in {R['split_half']['hard_minus_slow_epv']['both_halves_pct']:.0f}%")
for a in ax: a.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig(f"{FIG}/c_robust_closeouts.png", bbox_inches="tight", dpi=130); plt.close()
print(json.dumps({k: R[k] for k in R if k != "bh"}, indent=1, default=float)); print(json.dumps({k: R["bh"][k] for k in ["n_tests", "n_survive", "new_survive", "new_fail", "original_changed"]}, indent=1))
