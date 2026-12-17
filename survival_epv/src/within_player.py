"""Within-handler coverage comparison from the 293-game season aggregates.

Each handler is compared with himself across coverages, so differences cannot come from WHICH handlers a
coverage is used against. Remaining confounders: team scheme (aggregates are by offensive player, not by
defense) and situation (clock, location, screener) within a handler's picks.

For handler h with n_a picks against coverage a and n_b against b, and metric m (per pick):
    diff_h = m_b,h / n_b,h - m_a,h / n_a,h,      w_h = 1 / (1/n_a,h + 1/n_b,h)
    estimate = sum_h w_h diff_h / sum_h w_h       (95% CI: bootstrap over handlers)
The pooled difference over the same handlers is reported alongside: if within ~= pooled, handler selection
does not drive the gap.
"""
import numpy as np, pandas as pd

METRICS = {
    "handler_pts": "handler points per pick",
    "handler_plus_ast_pts": "handler points + assisted points (2 or 3 per assisted basket) per pick",
    "turnovers": "handler turnovers per pick",
}


def load_handlers(path):
    P = pd.read_csv(path)
    P = P[P.team_name != "total"].copy()          # one row per handler x team stint
    cols = {}
    for c in ["over", "under", "switch", "ice", "blitz"]:
        cols[f"n_{c}"] = P[f"handler_picks_vs_{c}"].fillna(0)
        cols[f"handler_pts_{c}"] = P[f"handler_points_vs_{c}"].fillna(0)
        cols[f"handler_plus_ast_pts_{c}"] = (cols[f"handler_pts_{c}"] + 2 * P[f"handler_assist_2pt_vs_{c}"].fillna(0)
                                             + 3 * P[f"handler_assist_3pt_vs_{c}"].fillna(0))
        cols[f"turnovers_{c}"] = P[f"handler_turnover_vs_{c}"].fillna(0)
    out = pd.DataFrame(cols, index=P.index)
    out.insert(0, "player_name", P.player_name.values); out.insert(1, "team_name", P.team_name.values)
    return out


def within_diff(H, a, b, metric, min_picks=15, B=2000, seed=11):
    s = H[(H[f"n_{a}"] >= min_picks) & (H[f"n_{b}"] >= min_picks)]
    ra = s[f"{metric}_{a}"] / s[f"n_{a}"]; rb = s[f"{metric}_{b}"] / s[f"n_{b}"]
    w = (1 / (1 / s[f"n_{a}"] + 1 / s[f"n_{b}"])).values; d = (rb - ra).values
    rng = np.random.default_rng(seed); n = len(s)
    bs = [np.average(d[i], weights=w[i]) for i in (rng.integers(0, n, n) for _ in range(B))]
    pooled = s[f"{metric}_{b}"].sum() / s[f"n_{b}"].sum() - s[f"{metric}_{a}"].sum() / s[f"n_{a}"].sum()
    return dict(comparison=f"{b} - {a}", metric=metric, handlers=int(n), picks_a=int(s[f"n_{a}"].sum()),
                picks_b=int(s[f"n_{b}"].sum()), within=float(np.average(d, weights=w)),
                lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)), pooled_same_handlers=float(pooled))


def run(path, min_picks=15, pairs=(("over", "under"), ("over", "switch"))):
    H = load_handlers(path)
    rows = [within_diff(H, a, b, m, min_picks) for a, b in pairs for m in METRICS]
    # sensitivity to the minimum-picks threshold
    sens = [within_diff(H, a, b, m, k) | {"min_picks": k} for a, b in pairs for m in ["handler_pts", "handler_plus_ast_pts"]
            for k in (5, 15, 30)]
    return pd.DataFrame(rows), pd.DataFrame(sens)
