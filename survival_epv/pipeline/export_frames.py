"""Write outputs/frame_predictions.csv.gz: one row per held-out frame state with model outputs, calibrated
cumulative turnover risk and the option-layer values (shoot / keep / pass to each teammate)."""
import numpy as np, pandas as pd
import config as C
S = pd.read_pickle(f"{C.OUT_DIR}/frames_eval.pkl").sort_values(["cid", "frame"])
T = pd.read_pickle(f"{C.OUT_DIR}/option_table.pkl"); M = pd.read_pickle(f"{C.OUT_DIR}/chances.pkl").set_index("cid")
exp_ = S.groupby("cid").h_to_step.sum(); isto = M.loc[exp_.index].end_class.eq("to"); g = S.groupby("cid").gid.first()
cf = {gg: float(isto[g != gg].sum() / exp_[g != gg].sum()) for gg in g.unique()}   # leave-one-game-out rescale
S["cum_to_cal"] = 1 - (S.assign(h=(S.h_to_step * S.gid.map(cf)).clip(0, .999)).groupby("cid").h.transform(lambda x: np.cumprod(1 - x.values)))
oc = ["v_keep", "v_shoot", "v_best_pass", "best_pass_slot"] + [f"{a}_{k}" for a in ["recv_id", "p_catch", "v_pass", "v_cs"] for k in range(4)]
S = S.merge(T[["cid", "frame"] + oc], on=["cid", "frame"], how="left")
COLS = ['gid', 'cid', 'frame', 'is_dec', 'a_shot_clock', 'handler_id', 'epv', 'epv_net', 'h_none', 'h_shot', 'h_to', 'h_foul', 'v_shot_now', 'xfg_now', 'p_oreb_now', 'pe_fga', 'pe_ft_trip', 'pe_to', 'pe_other', 'p_2pt_make', 'p_2pt_miss', 'p_3pt_make', 'p_3pt_miss', 'p_and_one', 'p_shooting_foul', 'p_ft_trip', 'p_turnover', 'p_other', 'pp_0', 'pp_1', 'pp_2', 'pp_3', 'pp_4', 'pr_index', 'pr_ball', 'l_pint_mean', 'b_h_d1', 'c_action', 'c_bhr_cov', 'v_rb', 'v_net', 'pts', 'end_class', 'haz', 'cum_to_cal', 'v_keep', 'v_shoot', 'v_best_pass', 'best_pass_slot', 'recv_id_0', 'recv_id_1', 'recv_id_2', 'recv_id_3', 'p_catch_0', 'p_catch_1', 'p_catch_2', 'p_catch_3', 'v_pass_0', 'v_pass_1', 'v_pass_2', 'v_pass_3', 'v_cs_0', 'v_cs_1', 'v_cs_2', 'v_cs_3']
if __name__ == "__main__":
    out = S[COLS]
    out.to_csv(f"{C.OUT_DIR}/frame_predictions.csv.gz", index=False, float_format="%.4f"); print(out.shape)
