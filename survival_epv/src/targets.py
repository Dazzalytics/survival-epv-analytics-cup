"""Targets and labels. Uses only provided data. shotQuality enters ONLY here (targets / soft labels)."""
import numpy as np, pandas as pd, os
import config as C

def league_ft_pct():
    from src.data import read_csv
    a = read_csv("aggregates/acb_shotsaggregates_20252026.csv")
    a = a[a.team_name != "total"]
    return float(a.ft_mades.sum() / a.ft_attempts.sum())

def continuation_values(M):
    """Mean realized chance points by start type (usable chances, 10 games)."""
    return M[M.usable].groupby("startType").pts.mean().to_dict()

def zone_xfg(M):
    s = M[(M.end_class == "fga") & M.sq.notna()]
    return (s.groupby("zone").sq.mean() / 100).to_dict()

def foul_make_ratio(M):
    fo = M[(M.end_class == "fga") & (M.shot_ft > 0) & M.sq.notna()]
    return float(fo.made.mean() / (fo.sq.mean() / 100))

def chance_values(M, p_oreb, ftp, vstart, vopp=None):
    """Rao-Blackwellised chance value (offense points, incl. same-team continuation) and the NET value
    (minus the expected value of the opponent's ensuing chance). p_oreb: Series indexed by cid (OOF S1 at release)."""
    zx = zone_xfg(M); vput = vstart.get("FGORB", 0.85); fr = foul_make_ratio(M)
    VO = vopp if vopp is not None else vstart   # opponent chance values (ideally incl. their continuation)
    V = lambda st: VO.get(st, 0.0)
    v_ft_after = ftp * V("FTM") + (1 - ftp) * V("FTDRB")     # opponent's chance after a free-throw trip
    vnet = np.zeros(len(M))
    v = np.zeros(len(M)); shotv = np.full(len(M), np.nan); xfg = np.full(len(M), np.nan)
    for i, r in enumerate(M.itertuples()):
        cont = vstart.get(r.next_same, 0.0) if isinstance(r.next_same, str) else 0.0
        if r.end_class == "fga":
            pts = 3 if r.three else 2
            x = r.sq / 100 if not pd.isna(r.sq) else zx.get(r.zone, 0.45)
            if r.shot_ft > 0:
                xf = min(x * fr, 1.0); sv = xf * (pts + ftp) + (1 - xf) * (pts * ftp); opp = v_ft_after
            else:
                po = p_oreb.get(r.cid, 0.32)
                sv = x * pts + (1 - x) * po * vput; opp = x * V("FGM") + (1 - x) * (1 - po) * V("FGDRB")
            v[i] = sv; shotv[i] = sv; xfg[i] = x; vnet[i] = sv - opp
        elif r.end_class == "to":
            v[i] = 0.0; vnet[i] = -(V("TO") if r.live_to else V("DEFOB"))
        else:  # ft_trip / other (non-bonus foul, out of bounds, EPD, jump)
            v[i] = r.n_ft * ftp + cont
            if r.n_ft > 0: vnet[i] = v[i] - v_ft_after
            elif isinstance(r.next_opp, str): vnet[i] = v[i] - V(r.next_opp)
            else: vnet[i] = v[i]
    M = M.copy(); M["v_rb"] = v; M["v_net"] = vnet; M["shot_value"] = shotv; M["xfg"] = xfg
    M["fouled"] = (M.shot_ft > 0).astype(float).where(M.end_class == "fga")
    return M

def consistent_start_values(M, p_oreb, ftp, tol=1e-5, max_iter=100):
    """Start-type values on ONE scale: V(start) = mean noise-reduced chance value (v_rb, incl. same-team
    continuation) of usable chances with that start. v_rb itself uses V for the continuation and the putback
    (V_put = V(FGORB)), so V is solved as a fixed point, starting from realized points. The same V is used for
    the opponent's next chance in the net target."""
    V = continuation_values(M); hist = []
    for it in range(max_iter):
        Mk = chance_values(M, p_oreb, ftp, V)
        Vn = Mk[Mk.usable].groupby("startType").v_rb.mean().to_dict()
        d = max(abs(Vn[k] - V.get(k, 0.0)) for k in Vn); hist.append(d); V = Vn
        if d < tol: break
    return V, dict(iterations=it + 1, max_change=hist)

def hazard_label(S, M):
    """Event in [t, t+1s): shot / to / foul (non-shot foul ending chance) / none."""
    ec = S.cid.map(M.set_index("cid").end_class); oc = S.cid.map(M.set_index("cid").outcome)
    within = S.t_to_dec < C.HAZARD_FRAMES / C.FPS
    lab = np.where(~within, "none",
          np.where(ec == "fga", "shot", np.where(ec == "to", "to", np.where(oc == "FOU", "foul", "none"))))
    return pd.Series(lab, index=S.index)
