"""Sprint-2 pipeline: states(v2) -> targets (offense + net) -> S1 + H1..H7 (LOGO OOF) -> option scoring -> ablations."""
import os, time, json, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
import config as C
from src.data import load_all_events
from src.features import feature_set, MONOTONE_H1
from src.targets import league_ft_pct, continuation_values, chance_values, hazard_label, foul_make_ratio, consistent_start_values
from src.models import logo, logo_multi, PARAMS_SPARSE
t0 = time.time()
def log(*a): print(f"[{time.time()-t0:6.0f}s]", *a, flush=True)

S = pd.concat([pd.read_pickle(f"{C.CACHE_DIR}/states_{g}.pkl") for g in C.GAME_IDS], ignore_index=True)
M = pd.concat([pd.read_pickle(f"{C.CACHE_DIR}/meta_{g}.pkl") for g in C.GAME_IDS], ignore_index=True)
O = pd.concat([pd.read_pickle(f"{C.CACHE_DIR}/options_{g}.pkl") for g in C.GAME_IDS], ignore_index=True)
E = load_all_events(); FULL = feature_set(list(S.columns), "A+B+C")
log("rows", len(S), "option rows", len(O), "chances", S.cid.nunique(), "features", len(FULL))

# ---------- S1 offensive rebound ----------
rb = E["rebounds"]; rb = rb[rb.fgReb == True].drop_duplicates("shotId").set_index("shotId").defensive
Mi = M.set_index("cid")
rel = S[S.is_dec == 1].copy(); rel["end_class"] = rel.cid.map(Mi.end_class); rel = rel[rel.end_class == "fga"].copy()
rel["shot_id"] = rel.cid.map(Mi.shot_id); rel["made"] = rel.cid.map(Mi.made); rel["fouled_ft"] = rel.cid.map(Mi.shot_ft)
rel["oreb"] = rel.shot_id.map(lambda s: np.nan if s not in rb.index else float(not bool(rb[s])))
s1 = rel[(~rel.made.astype(bool)) & (rel.fouled_ft == 0) & rel.oreb.notna()]
S1_COLS = ["b_h_dist_hoop", "b_h_zone", "b_h_angle", "r_rp_dist", "r_n_def_rim8", "r_n_off_rim8", "s_off_paint",
           "s_def_paint", "tm0_dist_hoop", "tm0_gap", "tm1_dist_hoop", "a_shot_clock", "s_def_sag"]
S1P = dict(max_iter=60, min_samples_leaf=80, max_leaf_nodes=4, learning_rate=0.05)
pr = logo_multi(s1, S1_COLS, s1.oreb.astype(int), [rel, S, O], "clf", classes=[0, 1], seeds=C.SEEDS, params=S1P)
rel["p_oreb"] = pr[0][:, 1]; S["p_oreb_now"] = pr[1][:, 1]; O["p_oreb_now"] = pr[2][:, 1]
log("S1 on", len(s1), "missed shots")

# ---------- targets ----------
FTP = league_ft_pct(); po = rel.set_index("cid").p_oreb
VRAW = continuation_values(M)                                   # realized points by start type (reported only)
VST, fp = consistent_start_values(M, po, FTP); VR = VST          # one noise-reduced scale for continuation, putback and opponent
log("start values fixed point:", fp["iterations"], "iterations")
M = chance_values(M, po, FTP, VST, VR); Mi = M.set_index("cid")
for c in ["v_rb", "v_net", "pts", "end_class", "zone", "xfg", "fouled", "shot_value", "three", "heave", "outcome", "startType"]:
    S[c] = S.cid.map(Mi[c])
S["haz"] = hazard_label(S, M)
nrow = S.groupby("cid").cid.transform("size")
S["w"] = (1.0 / nrow) * np.clip(2.0 / S.q_max_err.clip(lower=0.5), 0.25, 1.0)
S["keep"] = (S.groupby("cid").cumcount() % 2 == 0) | (S.is_dec == 1)
TR = S[S.keep]; S2 = [0, 1]
consts = dict(foul_make_ratio=foul_make_ratio(M), ft_pct=FTP, v_start=VST, v_start_rb=VR, v_start_realized=VRAW, v_putback=VST.get("FGORB"), start_value_fixed_point=fp,
              oreb_zone=rel[rel.oreb.notna()].groupby("b_h_zone").p_oreb.mean().to_dict())

# ---------- H1 EPV (offense) and H1n (net) — also scored on option rows ----------
e = logo_multi(TR, FULL, TR.v_rb, [S, O], "reg", TR.w, seeds=S2, monotone=MONOTONE_H1); S["epv"], O["epv"] = e; log("H1")
e = logo_multi(TR, FULL, TR.v_net, [S, O], "reg", TR.w, seeds=S2, monotone=MONOTONE_H1); S["epv_net"], O["epv_net"] = e; log("H1n")
H = logo_multi(TR, FULL, TR.haz, [S, O], "clf", TR.w, seeds=S2, classes=C.HAZ_CLASSES)
for j, c in enumerate(C.HAZ_CLASSES): S[f"h_{c}"] = H[0][:, j]; O[f"h_{c}"] = H[1][:, j]
log("H2")
rel2 = S[(S.is_dec == 1) & (S.end_class == "fga")].copy(); H3P = dict(max_iter=150, min_samples_leaf=30, max_leaf_nodes=8)
S["v_shot_now"], O["v_shot_now"] = logo_multi(rel2, FULL, rel2.shot_value, [S, O], "reg", seeds=C.SEEDS, params=H3P)
S["xfg_now"], O["xfg_now"] = logo_multi(rel2, FULL, rel2.xfg, [S, O], "reg", seeds=C.SEEDS, params=H3P); log("H3")
# ---------- H4-H7 (outcome distribution) ----------
H4 = logo(TR, FULL, TR.end_class, "clf", TR.w, seeds=(0,), classes=C.END_CLASSES, pred_df=S, params=PARAMS_SPARSE)
for j, c in enumerate(C.END_CLASSES): S[f"pe_{c}"] = H4[:, j]
F = TR[TR.end_class == "fga"].copy()
H5 = logo(F, FULL, F.zone.astype(int), "clf", F.w, seeds=(0,), classes=list(range(5)), pred_df=S, params=PARAMS_SPARSE)
for j, z in enumerate(C.ZONES): S[f"pz_{z}"] = H5[:, j]
F["ev_zone"] = F.zone.astype(int); S["ev_zone"] = 0; cols67 = FULL + ["ev_zone"]; ovs = [{"ev_zone": z} for z in range(5)]
H6 = logo(F, cols67, F.xfg, "reg", F.w, seeds=(0,), pred_df=S, override=ovs)
H7 = logo(F, cols67, F.fouled.astype(int), "clf", F.w, seeds=(0,), classes=[0, 1], pred_df=S, override=ovs, params=PARAMS_SPARSE)
for j, z in enumerate(C.ZONES): S[f"x_{z}"] = H6[j]; S[f"f_{z}"] = H7[j][:, 1]
S = S.drop(columns=["ev_zone"]); log("H4-H7")

# ---------- ablations (H1, H1n, H2; 1 seed) ----------
ABL = ["shot_clock", "start+shot_clock", "A", "A+C", "v1 (no pos, no pressure)", "A+B+C-rim", "A+B+C-lanes", "A+B+C-pos", "A+B+C-pressure", "A+B+C"] if C.ABLATIONS else []   # feature ablations are optional (SEPV_ABLATIONS=1)
abl = {}
for name in ABL:
    cols = feature_set(list(S.columns), name)
    abl[f"epv_ab_{name}"] = logo(TR, cols, TR.v_rb, "reg", TR.w, seeds=(0,), pred_df=S)
    abl[f"epvn_ab_{name}"] = logo(TR, cols, TR.v_net, "reg", TR.w, seeds=(0,), pred_df=S)
    Hh = logo(TR, cols, TR.haz, "clf", TR.w, seeds=(0,), classes=C.HAZ_CLASSES, pred_df=S)
    for j, c in enumerate(C.HAZ_CLASSES): abl[f"hab_{name}_{c}"] = Hh[:, j]
    log("ablation", name)
S = pd.concat([S, pd.DataFrame(abl, index=S.index)], axis=1)

os.makedirs(C.OUT_DIR, exist_ok=True)
S.to_pickle(f"{C.OUT_DIR}/frames_oof.pkl"); M.to_pickle(f"{C.OUT_DIR}/chances.pkl"); O.to_pickle(f"{C.OUT_DIR}/options_oof.pkl")
rel.to_pickle(f"{C.OUT_DIR}/release_s1.pkl")
json.dump({k: (v if not isinstance(v, dict) else {str(a): b for a, b in v.items()}) for k, v in consts.items()},
          open(f"{C.OUT_DIR}/constants.json", "w"), indent=1)
log("saved")
