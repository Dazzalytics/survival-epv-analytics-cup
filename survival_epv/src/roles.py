"""Player roles (big / wing / guard) from where each player stands off the ball.

Role = each player's median distance to the hoop as an off-ball attacker over half-court frames (every 5th state frame
plus decision frames, ball handler within 30 ft): closest 30% of player-frames = big, farthest 30% = guard, rest = wing.
No heights or positions are used (none are in the data)."""
import os, numpy as np, pandas as pd
import config as C
from src.data import build_tracking_cache
from src.states import HX, HY

def player_roles_map(q=(0.3, 0.7)):
    path = f"{C.CACHE_DIR}/roles.pkl"
    if os.path.exists(path): return pd.read_pickle(path)
    S = pd.read_pickle(f"{C.OUT_DIR}/frames_eval.pkl").reset_index(drop=True)
    M = pd.read_pickle(f"{C.OUT_DIR}/chances.pkl").set_index("cid")
    k = S.groupby("cid").cumcount()
    s = S[((S.is_dec == 1) | (k % 5 == 0)) & (S.a_frontcourt == 1) & (S.b_h_dist_hoop <= 30)]
    rec = []
    for gid in C.GAME_IDS:
        T = build_tracking_cache(gid); P, PID = T["P"], T["PID"]
        for r in s[s.gid == gid].itertuples():
            m = M.loc[r.cid]; f = int(r.frame); sg = 1.0 if m.leftHoop else -1.0
            oi = np.arange(5) if m.off_home else np.arange(5, 10)
            pos = P[f, :, :2].astype(np.float64) * sg; pidf = PID[f]
            hh = np.where(pidf[oi] == r.handler_id)[0]
            if not len(hh): continue
            h = oi[hh[0]]
            for j in oi:
                if j != h: rec.append((int(pidf[j]), float(np.hypot(pos[j, 0] - HX, pos[j, 1] - HY))))
    d = pd.DataFrame(rec, columns=["pid", "dist"]); med = d.groupby("pid").dist.median(); n = d.groupby("pid").size()
    lo, hi = np.quantile(np.repeat(med.values, n.values), q)
    role = pd.Series(np.where(med < lo, "big", np.where(med > hi, "guard", "wing")), index=med.index).to_dict()
    pd.to_pickle(role, path)
    return role
