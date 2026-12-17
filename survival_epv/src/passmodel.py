"""Pass catch (interception) model and closeout (defender recovery) model, both fitted from the 10 games.
Physics-lite, few parameters, maximum likelihood / least squares; LOGO-validated."""
import json, numpy as np, pandas as pd
from scipy.optimize import minimize
import config as C
from src.data import load_events, load_game_data, build_tracking_cache

V_BALL = 50.0      # ft/s, median pass speed in the data (≈50 at all distances)
R_REACH = 2.5      # ft, defender reach radius

def lane_geometry(ph, pr, D):
    """For a pass from ph to pr and defender positions D (k,2): projection u in [0,L], perpendicular distance."""
    v = pr - ph; L = np.linalg.norm(v) + 1e-6; w = v / L
    rel = D - ph; u = rel @ w; p = np.abs(rel[:, 0] * w[1] - rel[:, 1] * w[0])
    return u, p, L

def p_intercept(u, p, L, theta):
    """theta = (log tau, log v_def, log s, logit eps). Defender i intercepts if he can reach the ball path before the ball passes."""
    tau, vd, s = np.exp(theta[0]), np.exp(theta[1]), np.exp(theta[2]); eps = 1 / (1 + np.exp(-theta[3]))
    inl = (u > 0) & (u < L)
    tb = np.clip(u, 0, L) / V_BALL
    td = tau + np.maximum(0, p - R_REACH) / vd
    m = np.where(inl, td - tb, 10.0)
    q = 1 / (1 + np.exp(np.clip(m / s, -30, 30)))       # per-defender interception prob
    return 1 - (1 - eps) * np.prod(1 - q)

def build_pass_table(gids=C.GAME_IDS):
    rows = []
    for gid in gids:
        ev = load_events(gid); gd = load_game_data(gid); T = build_tracking_cache(gid)
        P, PID, B = T["P"], T["PID"], T["B"]
        home = gd["homeTeam"]["teamId"]; po = ev["possessions"].set_index("id").leftHoop
        for r in ev["passes"].itertuples():
            if pd.isna(r.startFrame): continue
            f0 = int(r.startFrame); f1 = int(r.endFrame) if not pd.isna(r.endFrame) else f0 + 8
            if f0 >= len(P) or P[f0, 0, 5] != 1: continue
            sg = 1.0 if po.get(r.possessionId, True) else -1.0
            oi = np.arange(5) if r.offTeamId == home else np.arange(5, 10); di = np.setdiff1d(np.arange(10), oi)
            pos = P[f0, :, :2].astype(float) * sg
            jp = np.where(PID[f0, oi] == r.passerId)[0]
            if not len(jp): continue
            h = oi[jp[0]]
            # intended receiver: actual receiver if complete; else teammate best aligned with ball travel direction
            if r.complete and not pd.isna(r.receiverId) and (PID[f0, oi] == r.receiverId).any():
                j = oi[np.where(PID[f0, oi] == r.receiverId)[0][0]]
            else:
                if f1 >= len(B) or np.isnan(B[f1, 0]): continue
                dirb = B[f1, :2] * sg - pos[h]
                cands = [k for k in oi if k != h]
                ang = [np.dot(dirb, pos[k] - pos[h]) / (np.linalg.norm(dirb) * np.linalg.norm(pos[k] - pos[h]) + 1e-6) for k in cands]
                j = cands[int(np.argmax(ang))]
            u, p, L = lane_geometry(pos[h], pos[j], pos[di])
            # closeout data: receiver's nearest defender at start and same defender's distance at catch
            dd0 = np.hypot(*(pos[di] - pos[j]).T); k = di[int(np.argmin(dd0))]
            d1 = np.nan
            if r.complete and f1 < len(P) and P[f1, 0, 5] == 1:
                pos1 = P[f1, :, :2].astype(float) * sg
                kk = np.where(PID[f1] == PID[f0, k])[0]; jj = np.where(PID[f1] == PID[f0, j])[0]
                if len(kk) and len(jj): d1 = float(np.hypot(*(pos1[kk[0]] - pos1[jj[0]])))
            rows.append(dict(gid=gid, pass_id=r.id, cid=r.chanceId, f0=f0, f1=f1, tp=(f1 - f0) / C.FPS, L=L, u=u, p=p,
                             y=int(bool(r.turnover)), d0=float(dd0.min()), d1=d1, backcourt=bool(r.backcourt), inbounds=bool(r.inbounds)))
    return pd.DataFrame(rows)

def fit_catch(df, theta0=(np.log(0.25), np.log(15.0), np.log(0.1), -4.0)):
    def nll(th):
        pr = np.array([p_intercept(r.u, r.p, r.L, th) for r in df.itertuples()]); pr = np.clip(pr, 1e-6, 1 - 1e-6)
        return -np.sum(df.y * np.log(pr) + (1 - df.y) * np.log(1 - pr)) + 0.5 * np.sum((np.array(th) - np.array(theta0)) ** 2)  # weak prior
    res = minimize(nll, np.array(theta0), method="Nelder-Mead", options=dict(maxiter=600, xatol=1e-3, fatol=1e-3))
    return res.x

def fit_closeout(df):
    """d1 = max(d_min, d0 - v_c * max(0, T - tau_c)) fitted by least squares on completed passes."""
    d = df.dropna(subset=["d1"]); d = d[(d.tp > 0.1) & (d.tp < 2.0)]
    def loss(th):
        vc, tau, dmin = np.exp(th)
        pred = np.maximum(dmin, d.d0 - vc * np.maximum(0, d.tp - tau)); return np.mean((pred - d.d1) ** 2)
    res = minimize(loss, np.log([8.0, 0.2, 2.0]), method="Nelder-Mead"); return np.exp(res.x), d

if __name__ == "__main__":
    from sklearn.metrics import roc_auc_score
    df = build_pass_table(); df.to_pickle(f"{C.CACHE_DIR}/pass_table.pkl")
    print("passes", len(df), "intercepted", df.y.sum())
    # LOGO validation of the catch model
    oof = np.zeros(len(df)); thetas = {}
    for g in C.GAME_IDS:
        tr = df[df.gid != g]; th = fit_catch(tr); thetas[g] = th.tolist()
        te = df.gid == g; oof[te.values] = [p_intercept(r.u, r.p, r.L, th) for r in df[te].itertuples()]
    base = np.array([df[df.gid != g].y.mean() for g in df.gid])
    ll = lambda p: -np.mean(df.y * np.log(np.clip(p, 1e-6, 1)) + (1 - df.y) * np.log(np.clip(1 - p, 1e-6, 1)))
    th_all = fit_catch(df)
    cal = pd.DataFrame({"p": oof, "y": df.y}); cal["b"] = pd.qcut(cal.p.rank(method="first"), 10, labels=False)
    calt = cal.groupby("b").agg(pred=("p", "mean"), obs=("y", "mean"), n=("y", "size"))
    (vc, tau_c, dmin), dco = fit_closeout(df)
    pred = np.maximum(dmin, dco.d0 - vc * np.maximum(0, dco.tp - tau_c))
    out = dict(theta=th_all.tolist(), tau=float(np.exp(th_all[0])), v_def=float(np.exp(th_all[1])), s=float(np.exp(th_all[2])),
               eps=float(1 / (1 + np.exp(-th_all[3]))), logloss_oof=float(ll(oof)), logloss_base=float(ll(base)),
               auc_oof=float(roc_auc_score(df.y, oof)), mean_pred=float(oof.mean()), mean_obs=float(df.y.mean()),
               calib=calt.round(4).to_dict(orient="list"),
               closeout=dict(v_c=float(vc), tau_c=float(tau_c), d_min=float(dmin), n=len(dco), rmse=float(np.sqrt(np.mean((pred - dco.d1) ** 2))),
                             rmse_naive=float(np.sqrt(np.mean((dco.d0 - dco.d1) ** 2))), corr=float(np.corrcoef(pred, dco.d1)[0, 1])))
    json.dump(out, open(f"{C.CACHE_DIR}/pass_params.json", "w"), indent=1); print(json.dumps(out, indent=1))
