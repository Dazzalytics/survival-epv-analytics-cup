"""Feature groups and leakage guard (v2: + positions block, + pressure, + catch-model lane risk)."""
import config as C

def feature_groups(cols):
    tm = [c for c in cols if c.startswith("tm") and not c.endswith("_pid")]
    A = [c for c in cols if c.startswith("a_")]
    B_hand = [c for c in cols if c.startswith("b_")]
    B_rim = [c for c in cols if c.startswith("r_")]
    B_lane = [c for c in cols if c.startswith("l_")] + [c for c in tm if c.endswith("_lane") or c.endswith("_pint")]
    B_pos = [c for c in cols if c.startswith("pos_")]
    B_press = [c for c in cols if c.startswith("pr_")]
    B_other = [c for c in cols if c.startswith("s_") or c.startswith("q_")] + [c for c in tm if not (c.endswith("_lane") or c.endswith("_pint"))]
    Cc = [c for c in cols if c.startswith("c_")]
    return dict(A=A, B_hand=B_hand, B_rim=B_rim, B_lane=B_lane, B_pos=B_pos, B_press=B_press, B_other=B_other, C=Cc)

def feature_set(cols, name):
    g = feature_groups(cols)
    core = g["B_hand"] + g["B_rim"] + g["B_lane"] + g["B_other"]
    full = g["A"] + core + g["B_pos"] + g["B_press"] + g["C"]
    drop = lambda *ks: [c for c in full if not any(c in g[k] for k in ks)]
    sets = {
        "A": g["A"], "A+C": g["A"] + g["C"], "A+B": g["A"] + core + g["B_pos"] + g["B_press"], "A+B+C": full,
        "v1 (no pos, no pressure)": g["A"] + core + g["C"],
        "A+B+C-rim": drop("B_rim"), "A+B+C-lanes": drop("B_lane"), "A+B+C-pos": drop("B_pos"), "A+B+C-pressure": drop("B_press"),
        "shot_clock": ["a_shot_clock"], "start+shot_clock": ["a_start_type", "a_shot_clock"],
    }
    return sets[name]

CATEGORICAL = {"a_start_type", "a_period", "b_h_zone", "c_action", "c_bhr_cov", "c_scr_cov", "ev_zone"}
MONOTONE_H1 = {"b_h_d1": 1, "a_shot_clock": 1, "l_best": 1, "r_rp_dist": 1}

def assert_no_leak(cols):
    bad = [c for c in cols for s in C.BANNED_FEATURE_SUBSTRINGS if s.lower() in c.lower()]
    bad += [c for c in cols if c in {"frame", "is_dec", "t_to_dec", "gid", "cid", "handler_id", "d1_id", "rp_id", "slot", "recv_id", "p_int", "pass_T", "pass_L"}]
    bad += [c for c in cols if c.endswith("_pid")]
    assert not bad, f"Leaky/bookkeeping columns in features: {bad}"
