"""Option layer: value of shooting now, keeping the ball, and passing to each teammate; decision review."""
import numpy as np, pandas as pd
import config as C

def option_table(S, O, consts, net=False):
    """One row per (frame, option). Pass value = (1 - p_int) * V_receiver + p_int * V_turnover."""
    vto = -consts["v_start_rb"].get("TO", 1.2) if net else 0.0
    ev = "epv_net" if net else "epv"
    held = S[(S.a_in_air == 0) & (S.a_no_touch == 0) & (S.is_dec == 0)][["gid", "cid", "frame", "handler_id", ev, "v_shot_now", "a_shot_clock", "h_to"]]
    O = O.copy(); O["p_catch"] = 1 - O.p_int
    O["v_pass"] = O.p_catch * O[ev] + O.p_int * vto
    O["v_cs"] = O.v_shot_now                         # value if the receiver shoots on the catch
    piv = O.pivot_table(index=["cid", "frame"], columns="slot", values=["v_pass", "p_catch", "recv_id", "v_cs", ev], aggfunc="first")
    piv.columns = [f"{a}_{b}" for a, b in piv.columns]
    T = held.merge(piv.reset_index(), on=["cid", "frame"], how="inner")
    T["v_keep"] = T[ev]; T["v_shoot"] = T.v_shot_now
    if net:   # shooting value net of the opponent's ensuing chance (same accounting as the net target)
        vr = consts["v_start_rb"]; x = T.v_shoot / 2.4
        T["v_shoot"] = T.v_shoot - (x * vr.get("FGM", 1.0) + (1 - x) * 0.67 * vr.get("FGDRB", 1.0))
    pc = [f"v_pass_{k}" for k in range(4)]
    T["v_best_pass"] = T[pc].max(1); T["best_pass_slot"] = T[pc].values.argmax(1)
    T["v_best"] = T[["v_shoot", "v_best_pass"]].max(1)
    return T

def chosen_actions(S, E, T):
    """Map each real pass/shot to the last sampled frame at or before it; return chosen-option value and alternatives."""
    rows = []
    fr = T.groupby("cid")
    pas = E["passes"]; pas = pas[pas.complete.astype(bool) | pas.turnover.astype(bool)]
    for r in pas.itertuples():
        if r.chanceId not in fr.groups: continue
        g = fr.get_group(r.chanceId); g = g[g.frame <= r.startFrame]
        if not len(g) or r.startFrame - g.frame.iloc[-1] > 6: continue
        x = g.iloc[-1]; slot = None
        for k in range(4):
            if not pd.isna(r.receiverId) and x.get(f"recv_id_{k}") == r.receiverId: slot = k
        rows.append(dict(cid=r.chanceId, gid=x.gid, frame=x.frame, kind="pass", slot=slot, turnover=bool(r.turnover),
                         v_chosen=x[f"v_pass_{slot}"] if slot is not None else np.nan, rank=None if slot is None else
                         int((x[[f"v_pass_{k}" for k in range(4)]].values > x[f"v_pass_{slot}"]).sum()) + 1,
                         v_best_alt=max(x.v_shoot, max(x[f"v_pass_{k}"] for k in range(4) if k != slot)) if slot is not None else np.nan,
                         v_keep=x.v_keep, sc=x.a_shot_clock, v_best=x.v_best))
    sh = E["shots"]
    for r in sh.itertuples():
        if r.chanceId not in fr.groups: continue
        g = fr.get_group(r.chanceId); g = g[g.frame <= r.startFrame]
        if not len(g) or r.startFrame - g.frame.iloc[-1] > 6: continue
        x = g.iloc[-1]
        rows.append(dict(cid=r.chanceId, gid=x.gid, frame=x.frame, kind="shot", slot=None, turnover=False, v_chosen=x.v_shoot,
                         rank=None, v_best_alt=x.v_best_pass, v_keep=x.v_keep, sc=x.a_shot_clock, v_best=x.v_best))
    return pd.DataFrame(rows)

def decision_flags(T, D, margin=0.15, persist_frames=3):
    """Flag a decision when an alternative beat the chosen option by > margin on each of the last `persist_frames` sampled frames (0.6 s)."""
    flags = []
    by = T.groupby("cid")
    for r in D.itertuples():
        g = by.get_group(r.cid); g = g[g.frame <= r.frame].tail(persist_frames)
        if len(g) < persist_frames: flags.append(False); continue
        if r.kind == "shot": gap = g.v_best_pass - g.v_shoot
        else:
            if pd.isna(r.slot): flags.append(False); continue
            k = int(r.slot); alts = g[["v_shoot"] + [f"v_pass_{j}" for j in range(4) if j != k]].max(1); gap = alts - g[f"v_pass_{k}"]
        flags.append(bool((gap > margin).all()))
    D = D.copy(); D["flag"] = flags; D["gap"] = D.v_best_alt - D.v_chosen
    return D
