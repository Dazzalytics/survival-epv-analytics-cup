"""Sprint-2 evaluation: baselines, ablations (offense + net), calibration, cumulative turnover-risk check,
pressure validation, catch-model and option-layer validation. Writes outputs/eval_*.json and figures."""
import json, numpy as np, pandas as pd, matplotlib, warnings
warnings.filterwarnings("ignore"); matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
import config as C
from src.data import load_all_events
from src.distribution import outcome_distribution, realized_class
from src.options import option_table, chosen_actions, decision_flags

S = pd.read_pickle(f"{C.OUT_DIR}/frames_oof.pkl").sort_values(["cid", "frame"]).reset_index(drop=True)
O = pd.read_pickle(f"{C.OUT_DIR}/options_oof.pkl"); M = pd.read_pickle(f"{C.OUT_DIR}/chances.pkl")
REL = pd.read_pickle(f"{C.OUT_DIR}/release_s1.pkl"); K = json.load(open(f"{C.OUT_DIR}/constants.json"))
PP = json.load(open(f"{C.CACHE_DIR}/pass_params.json"))
E = load_all_events(); G = sorted(S.gid.unique()); rng = np.random.default_rng(0); R = {}
plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
BLUE, ORANGE, GREY, RED, GREEN, PURPLE = "#2563eb", "#ea580c", "#6b7280", "#dc2626", "#16a34a", "#7c3aed"
def savefig(n): plt.savefig(f"{C.FIG_DIR}/{n}.png", bbox_inches="tight"); plt.close()
w = S.w.values; g = S.gid.values
def wmean(x, ww): return float(np.sum(x * ww) / np.sum(ww))
def loo_mean(y):
    o = np.zeros(len(y))
    for gg in G: m = g == gg; o[m] = wmean(y[~m], w[~m])
    return o
GIDX = {gg: np.where(g == gg)[0] for gg in G}
def boot(fn, B=1000):
    v = [fn(np.concatenate([GIDX[x] for x in rng.choice(G, len(G))])) for _ in range(B)]
    return [float(np.mean(v)), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
mse = lambda p, t, i=slice(None): float(np.sum(w[i] * (t[i] - p[i]) ** 2) / np.sum(w[i]))

# realized points incl. same-team next chance (EPV includes continuation)
_ch = E["chances"]; _n = _ch.dropna(subset=["lastChanceId"]).drop_duplicates("lastChanceId").set_index("lastChanceId"); _off = _ch.set_index("id").offTeamId
M["pts_cont"] = M.pts + M.cid.map(lambda c: float(_n.loc[c].ptsScored) if c in _n.index and _n.loc[c].offTeamId == _off.get(c) else 0.0)
S["pts_cont"] = S.cid.map(M.set_index("cid").pts_cont)

# ---------------- 1. EPV ablations (offense and net) ----------------
ABL = ["shot_clock", "start+shot_clock", "A", "A+C", "v1 (no pos, no pressure)", "A+B+C-rim", "A+B+C-lanes", "A+B+C-pos", "A+B+C-pressure", "A+B+C"] if C.ABLATIONS else []
for tgt, pref, main in [("v_rb", "epv_ab_", "epv"), ("v_net", "epvn_ab_", "epv_net")]:
    y = S[tgt].values; S[pref + "const"] = loo_mean(y); c0 = mse(S[pref + "const"].values, y)
    rows = [dict(model=m, mse=mse(S[pref + m].values, y), r2=1 - mse(S[pref + m].values, y) / c0) for m in ["const"] + ABL]
    rows.append(dict(model="H1 final (2-seed bag, monotone)", mse=mse(S[main].values, y), r2=1 - mse(S[main].values, y) / c0))
    R[f"h1_{tgt}"] = rows
    gain = lambda a, b: boot(lambda i: mse(S[pref + a].values, y, i) - mse(S[pref + b].values, y, i))
    if C.ABLATIONS: R[f"h1_gains_{tgt}"] = {"context (A) vs constant": gain("const", "A"), "events (A+C) vs A": gain("A", "A+C"),
        "tracking (A+B+C) vs A+C": gain("A+C", "A+B+C"), "positions block": gain("A+B+C-pos", "A+B+C"),
        "pressure features": gain("A+B+C-pressure", "A+B+C"), "rim features": gain("A+B+C-rim", "A+B+C"),
        "lane features (incl. catch model)": gain("A+B+C-lanes", "A+B+C"), "v2 vs v1 feature set": gain("v1 (no pos, no pressure)", "A+B+C")}
yr = S.pts_cont.values; c0 = mse(S["epv_ab_const"].values, yr)
R["h1_realized_r2"] = 1 - mse(S.epv.values, yr) / c0

# ---------------- 2. hazards ----------------
lab = S.haz.values; jl = np.array([C.HAZ_CLASSES.index(l) for l in lab])
def wll(P, i=slice(None)):
    pr = np.clip(P[np.arange(len(jl)), jl], 1e-6, 1); return float(-np.sum(w[i] * np.log(pr[i])) / np.sum(w[i]))
base = np.zeros((len(S), 4))
for gg in G:
    m = g == gg
    for k, c in enumerate(C.HAZ_CLASSES): base[m, k] = wmean((lab[~m] == c).astype(float), w[~m])
HM = lambda name: S[[f"hab_{name}_{c}" for c in C.HAZ_CLASSES]].values
rows = [dict(model="base rates", logloss=wll(base))] + [dict(model=m, logloss=wll(HM(m))) for m in ABL]
rows.append(dict(model="H2 final (2-seed bag)", logloss=wll(S[[f"h_{c}" for c in C.HAZ_CLASSES]].values)))
for r in rows: r["skill"] = 1 - r["logloss"] / rows[0]["logloss"]
R["h2"] = rows
hg = lambda a, b: boot(lambda i: wll(HM(a), i) - wll(HM(b), i))
if C.ABLATIONS: R["h2_gains"] = {"tracking (A+B+C vs A+C)": hg("A+C", "A+B+C"), "positions block": hg("A+B+C-pos", "A+B+C"),
                 "pressure features": hg("A+B+C-pressure", "A+B+C"), "lane features (incl. catch model)": hg("A+B+C-lanes", "A+B+C"),
                 "rim features": hg("A+B+C-rim", "A+B+C"), "v2 vs v1 feature set": hg("v1 (no pos, no pressure)", "A+B+C")}

# ---------------- 3. cumulative turnover risk calibration ----------------
dt = C.SAMPLE_STEP / C.FPS
S["h_to_step"] = 1 - (1 - S.h_to.clip(0, 0.999)) ** dt           # exact conversion: 1-s window -> 0.2-s step (constant hazard)
S["h_to_naive"] = S.h_to                                          # naive: compound the whole 1-s window every 0.2 s
S["cum_to"] = 1 - S.groupby("cid").h_to_step.transform(lambda x: np.cumprod(1 - x.values))
S["cum_to_naive"] = 1 - S.groupby("cid").h_to_naive.transform(lambda x: np.cumprod(1 - x.values))
last = S.groupby("cid").tail(1); is_to = (last.end_class == "to").values
exp_to = S.groupby("cid").h_to_step.sum()                         # expected # of turnovers (Nelson-Aalen style)
R["cum_to"] = dict(observed_to_share=float(is_to.mean()), expected_from_hazard=float(exp_to.mean()),
                   mean_cum_at_end_exact=float(last.cum_to.mean()), mean_cum_at_end_naive=float(last.cum_to_naive.mean()),
                   ratio_naive_to_observed=float(last.cum_to_naive.mean() / is_to.mean()))
q = pd.qcut(exp_to.rank(method="first"), 10, labels=False); dd = pd.DataFrame({"pred": exp_to, "obs": M.set_index("cid").loc[exp_to.index].end_class.eq("to").astype(float), "q": q})
cal_to = dd.groupby("q").agg(pred=("pred", "mean"), obs=("obs", "mean"), n=("obs", "size"))
R["cum_to"]["decile_calibration"] = cal_to.round(4).to_dict(orient="list")

# ---------------- 4. pressure validation ----------------
S["to_next1"] = (S.haz == "to").astype(float)
pq = pd.qcut(S.pr_index.rank(method="first"), 10, labels=False)
pv = S.groupby(pq).apply(lambda d: pd.Series({"pr": d.pr_index.mean(), "obs_to1s": wmean(d.to_next1.values, d.w.values), "h_to": wmean(d.h_to.values, d.w.values)}))
R["pressure"] = dict(corr_pr_index_h_to=float(np.corrcoef(S.pr_index, S.h_to)[0, 1]),
                     auc_pr_index_to1s=float(roc_auc_score(S.to_next1, S.pr_index)), auc_h_to_to1s=float(roc_auc_score(S.to_next1, S.h_to)),
                     by_decile=pv.round(4).to_dict(orient="list"),
                     comp_auc={c: float(roc_auc_score(S.to_next1, S[c])) for c in ["pr_ball", "pr_recv", "pr_lane", "l_pint_mean"]})

# ---------------- 5. component heads & outcome distribution ----------------
def mc_ll(P, j, ww): return float(-np.sum(ww * np.log(np.clip(P[np.arange(len(j)), j], 1e-6, 1))) / ww.sum())
def base_freq(labels, ww, gc, n, by=None):
    o = np.zeros((len(labels), n))
    for gg in G:
        m = gc == gg
        for k in range(n):
            if by is None: o[m, k] = wmean((labels[~m] == k).astype(float), ww[~m])
            else:
                for b in np.unique(by[m]):
                    mb = m & (by == b); tr = (~m) & (by == b)
                    o[mb, k] = wmean((labels[tr] == k).astype(float), ww[tr]) if tr.sum() else wmean((labels[~m] == k).astype(float), ww[~m])
    return np.clip(o, 1e-6, 1)
j4 = S.end_class.map({c: i for i, c in enumerate(C.END_CLASSES)}).values
R["h4"] = dict(model=mc_ll(S[[f"pe_{c}" for c in C.END_CLASSES]].values, j4, w), base=mc_ll(base_freq(j4, w, g, 4), j4, w))
F = S[S.end_class == "fga"]; wf = F.w.values; j5 = F.zone.astype(int).values
R["h5"] = dict(model=mc_ll(F[[f"pz_{z}" for z in C.ZONES]].values, j5, wf), base=mc_ll(base_freq(j5, wf, F.gid.values, 5), j5, wf))
xz = np.choose(j5, [F[f"x_{z}"].values for z in C.ZONES]); zm = F.groupby("zone").xfg.transform("mean").values
R["h6"] = dict(model=float(np.sum(wf * (F.xfg - xz) ** 2) / wf.sum()), base=float(np.sum(wf * (F.xfg - zm) ** 2) / wf.sum()))
fz = np.clip(np.choose(j5, [F[f"f_{z}"].values for z in C.ZONES]), 1e-6, 1 - 1e-6); fy = F.fouled.values; fb = wmean(fy, wf)
R["h7"] = dict(model=float(-np.sum(wf * (fy * np.log(fz) + (1 - fy) * np.log(1 - fz))) / wf.sum()), base=float(-np.sum(wf * (fy * np.log(fb) + (1 - fy) * np.log(1 - fb))) / wf.sum()))
r1 = REL[REL.oreb.notna() & (~REL.made.astype(bool)) & (REL.fouled_ft == 0)]
R["s1"] = dict(n=len(r1), auc=float(roc_auc_score(r1.oreb, r1.p_oreb)), brier=float(np.mean((r1.oreb - r1.p_oreb) ** 2)), base=float(np.var(r1.oreb)))
rs = S[S.is_dec == 1].dropna(subset=["shot_value"])
R["h3"] = dict(n=len(rs), mse=float(np.mean((rs.v_shot_now - rs.shot_value) ** 2)), base=float(np.var(rs.shot_value)),
               corr=float(np.corrcoef(rs.v_shot_now, rs.shot_value)[0, 1]), epv_minus_shotvalue_at_release=float((rs.epv - rs.shot_value).mean()))
v_other = float(M[M.end_class == "other"].v_rb.mean()); nft = float(M[M.end_class == "ft_trip"].n_ft.mean())
D = outcome_distribution(S, K, v_other, nft); S = pd.concat([S, D], axis=1)
S["rclass"] = S.cid.map(pd.Series(realized_class(M).values, index=M.cid))
jo = S.rclass.map({c: i for i, c in enumerate(C.OUTCOME_CLASSES)}).values
PO = S[[f"p_{c}" for c in C.OUTCOME_CLASSES]].values; PO = PO / PO.sum(1, keepdims=True)
pts_c = np.clip(S.pts.values, 0, 4).astype(int); PPt = S[[f"pp_{k}" for k in range(5)]].values
R["dist"] = dict(logloss=mc_ll(PO, jo, w), base=mc_ll(base_freq(jo, w, g, 9), jo, w), points_logloss=mc_ll(PPt / PPt.sum(1, keepdims=True), pts_c, w),
                 points_base=mc_ll(base_freq(pts_c, w, g, 5), pts_c, w), implied_vs_h1_corr=float(np.corrcoef(S.epv_implied, S.epv)[0, 1]),
                 class_pred=[wmean(S[f"p_{c}"].values, w) for c in C.OUTCOME_CLASSES], class_obs=[wmean((S.rclass == c).values.astype(float), w) for c in C.OUTCOME_CLASSES])
# rest-of-possession TO (H4) vs hazard-implied consistency
S["rop_to_hazard"] = 1 - S.groupby("cid").h_to_step.transform(lambda x: np.cumprod((1 - x.values)[::-1])[::-1])
R["rop_consistency"] = dict(corr=float(np.corrcoef(S.pe_to, S.rop_to_hazard)[0, 1]), mean_pe_to=float(S.pe_to.mean()), mean_hazard_rop=float(S.rop_to_hazard.mean()))
# Bellman
S["epv_next1s"] = S.groupby("cid").epv.shift(-5); b = S.dropna(subset=["epv_next1s"])
vf = float(M[(M.end_class.isin(["ft_trip", "other"])) & (M.outcome == "FOU")].v_rb.mean())
rhs = b.h_shot * b.v_shot_now + b.h_foul * vf + b.h_none * b.epv_next1s
R["bellman"] = dict(corr=float(np.corrcoef(b.epv, rhs)[0, 1]), mae=float((b.epv - rhs).abs().mean()), mean=float((b.epv - rhs).mean()))

# ---------------- 6. catch model & option layer ----------------
R["catch"] = {k: PP[k] for k in ["tau", "v_def", "s", "eps", "logloss_oof", "logloss_base", "auc_oof", "mean_pred", "mean_obs"]}
R["catch"]["calib"] = PP["calib"]; R["closeout"] = PP["closeout"]
T = option_table(S, O, K); Tn = option_table(S, O, K, net=True)
Dch = chosen_actions(S, E, T); Dch = decision_flags(T, Dch)
pc = Dch[(Dch.kind == "pass") & Dch["rank"].notna()]
R["option_validation"] = dict(n_passes=int(len(pc)), share_chosen_top=float((pc["rank"] == 1).mean()), chance_top=0.25,
                              mean_rank=float(pc["rank"].mean()), chance_mean_rank=2.5,
                              rank_dist=pc["rank"].value_counts(normalize=True).sort_index().round(3).to_dict())
# receiver value calibration: predicted value of the receiver at pass start vs EPV observed 0.2-0.4 s after the catch
pas = E["passes"][E["passes"].complete.astype(bool)][["id", "chanceId", "startFrame", "endFrame", "receiverId"]]
Sf = S.set_index(["cid", "frame"]).epv
rows = []
for r in pas.itertuples():
    d = Dch[(Dch.cid == r.chanceId) & (Dch.kind == "pass")]
    t = T[(T.cid == r.chanceId) & (T.frame <= r.startFrame)].tail(1)
    if not len(t) or pd.isna(r.endFrame): continue
    t = t.iloc[0]; slot = [k for k in range(4) if t.get(f"recv_id_{k}") == r.receiverId]
    if not slot: continue
    after = S[(S.cid == r.chanceId) & (S.frame >= r.endFrame + 5)].head(1)
    if not len(after): continue
    rows.append(dict(pred=t[f"epv_{slot[0]}"], obs=after.epv.iloc[0], gid=t.gid))
RC = pd.DataFrame(rows)
R["receiver_calibration"] = dict(n=len(RC), corr=float(np.corrcoef(RC.pred, RC.obs)[0, 1]), mean_pred=float(RC.pred.mean()), mean_obs=float(RC.obs.mean()),
                                 slope=float(np.polyfit(RC.pred, RC.obs, 1)[0]))
R["decisions"] = dict(n=int(len(Dch)), flag_rate=float(Dch.flag.mean()), flag_rate_shots=float(Dch[Dch.kind == "shot"].flag.mean()),
                      flag_rate_passes=float(Dch[Dch.kind == "pass"].flag.mean()))

# ---------------- figures ----------------
fig, ax = plt.subplots(1, 4, figsize=(15, 3.4))
qq = pd.qcut(S.epv, 10, duplicates="drop"); cal = S.groupby(qq, observed=True).apply(lambda d: pd.Series({"p": wmean(d.epv.values, d.w.values), "t": wmean(d.v_rb.values, d.w.values), "r": wmean(d.pts_cont.values, d.w.values)}))
ax[0].plot(cal.p, cal.t, "o-", c=BLUE, label="target"); ax[0].plot(cal.p, cal.r, "s--", c=ORANGE, label="realized (+cont.)")
l = [cal.p.min() - .05, cal.p.max() + .05]; ax[0].plot(l, l, c=GREY, lw=.8); ax[0].set(xlabel="predicted EPV", ylabel="observed", title="EPV calibration (deciles)"); ax[0].legend(frameon=False, fontsize=7)
for c, col in [("to", RED), ("shot", BLUE), ("foul", PURPLE)]:
    qh = pd.qcut(S[f"h_{c}"].rank(method="first"), 10, labels=False); cc = S.groupby(qh).apply(lambda d: pd.Series({"p": wmean(d[f"h_{c}"].values, d.w.values), "o": wmean((d.haz == c).values.astype(float), d.w.values)}))
    ax[1].plot(cc.p, cc.o, "o-", c=col, label=c)
ax[1].plot([0, .6], [0, .6], c=GREY, lw=.8); ax[1].set(xlabel="predicted P(event in next 1 s)", ylabel="observed", title="Hazard reliability"); ax[1].legend(frameon=False, fontsize=7)
ax[2].plot(cal_to.pred, cal_to.obs, "o-", c=RED); mx = max(cal_to.pred.max(), cal_to.obs.max()) * 1.1; ax[2].plot([0, mx], [0, mx], c=GREY, lw=.8)
ax[2].set(xlabel="expected turnovers per chance (Σ per-step hazard)", ylabel="observed turnover share", title="Cumulative turnover risk (deciles)")
cp = pd.DataFrame(PP["calib"]); ax[3].plot(cp.pred, cp.obs, "o-", c=GREEN); ax[3].plot([0, .1], [0, .1], c=GREY, lw=.8)
ax[3].set(xlabel="predicted P(intercept)", ylabel="observed", title=f"Catch model (held-out, AUC {PP['auc_oof']:.2f})")
plt.tight_layout(); savefig("v2_calibration")
fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
pvd = pd.DataFrame(R["pressure"]["by_decile"]); ax[0].plot(pvd.pr, pvd.obs_to1s, "o-", c=RED, label="observed TO in next 1 s"); ax[0].plot(pvd.pr, pvd.h_to, "s--", c=GREY, label="model h_to")
ax[0].set(xlabel="pressure index (decile mean)", ylabel="P(turnover in next 1 s)", title="Pressure index vs turnover"); ax[0].legend(frameon=False, fontsize=7)
rk = pc["rank"].value_counts(normalize=True).sort_index(); ax[1].bar(rk.index, rk.values, color=BLUE); ax[1].axhline(.25, c=GREY, ls="--", lw=.8, label="random")
ax[1].set(xlabel="rank of the chosen receiver among 4 options (1 = highest value)", ylabel="share of passes", title=f"Chosen receiver rank (n={len(pc)})"); ax[1].legend(frameon=False)
plt.tight_layout(); savefig("v2_pressure_options")

S.to_pickle(f"{C.OUT_DIR}/frames_eval.pkl"); T.to_pickle(f"{C.OUT_DIR}/option_table.pkl"); Tn.to_pickle(f"{C.OUT_DIR}/option_table_net.pkl"); Dch.to_pickle(f"{C.OUT_DIR}/decisions.pkl")
json.dump(R, open(f"{C.OUT_DIR}/eval_summary.json", "w"), indent=1, default=float)
print(json.dumps(R, indent=1, default=lambda x: round(float(x), 4))[:9000])
