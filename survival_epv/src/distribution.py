"""Assemble the factored scoring-outcome distribution from H4-H7 + S1 (per frame)."""
import numpy as np, pandas as pd
from scipy.stats import binom
import config as C

def outcome_distribution(S, consts, v_other, n_ft_trip=2.0):
    ftp = consts["ft_pct"]; vput = consts["v_putback"]; oz = {int(k): v for k, v in consts["oreb_zone"].items()}
    P = {c: np.zeros(len(S)) for c in C.OUTCOME_CLASSES}; V = {c: np.zeros(len(S)) for c in C.OUTCOME_CLASSES}
    pfga = S.pe_fga.values
    fr = consts.get("foul_make_ratio", 1.0)  # fouled shots convert less often than their xFG
    for zi, z in enumerate(C.ZONES):
        pz = S[f"pz_{z}"].values * pfga; x = S[f"x_{z}"].clip(0, 1).values; f = S[f"f_{z}"].values; pts = C.ZONE_PTS[z]
        k = "2pt" if pts == 2 else "3pt"
        P[f"{k}_make"] += pz * (1 - f) * x; P[f"{k}_miss"] += pz * (1 - f) * (1 - x)
        xf = np.clip(x * fr, 0, 1)
        P["and_one"] += pz * f * xf; P["shooting_foul"] += pz * f * (1 - xf)
        V[f"{k}_make"] += pz * (1 - f) * x * pts; V[f"{k}_miss"] += pz * (1 - f) * (1 - x) * oz.get(zi, 0.32) * vput
        V["and_one"] += pz * f * xf * (pts + ftp); V["shooting_foul"] += pz * f * (1 - xf) * pts * ftp
    P["ft_trip"] = S.pe_ft_trip.values; V["ft_trip"] = P["ft_trip"] * n_ft_trip * ftp
    P["turnover"] = S.pe_to.values; P["other"] = S.pe_other.values; V["other"] = P["other"] * v_other
    out = pd.DataFrame({f"p_{c}": P[c] for c in C.OUTCOME_CLASSES}, index=S.index)
    out["epv_implied"] = sum(V.values())
    # points scored in THIS chance: 0..4
    pp = np.zeros((len(S), 5))
    for zi, z in enumerate(C.ZONES):
        pts = C.ZONE_PTS[z]; pz = S[f"pz_{z}"].values * pfga; x = S[f"x_{z}"].clip(0, 1).values; f = S[f"f_{z}"].values
        pp[:, pts] += pz * (1 - f) * x; pp[:, 0] += pz * (1 - f) * (1 - x)
        xf = np.clip(x * consts.get("foul_make_ratio", 1.0), 0, 1)
        pp[:, pts] += pz * f * xf * (1 - ftp); pp[:, pts + 1] += pz * f * xf * ftp
        for k in range(pts + 1): pp[:, k] += pz * f * (1 - xf) * binom.pmf(k, pts, ftp)
    for k in range(3): pp[:, k] += P["ft_trip"] * binom.pmf(k, 2, ftp)
    pp[:, 0] += P["turnover"] + P["other"]
    for k in range(5): out[f"pp_{k}"] = pp[:, k]
    out["exp_mix_rim"] = S.pz_rim; out["exp_mix_3"] = S.pz_corner3 + S.pz_above3
    return out

def realized_class(M):
    def f(r):
        if r.end_class == "fga":
            k = "3pt" if r.three else "2pt"
            if r.shot_ft > 0: return "and_one" if r.made else "shooting_foul"
            return f"{k}_make" if r.made else f"{k}_miss"
        return {"to": "turnover", "ft_trip": "ft_trip"}.get(r.end_class, "other")
    return M.apply(f, axis=1)
