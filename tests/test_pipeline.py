"""Data-integrity and leakage tests. Run: python -m pytest -q tests"""
import os
import numpy as np, pandas as pd, pytest
import config as C
from src.data import load_all_events, load_matches, build_tracking_cache, load_events
from src.features import feature_set, assert_no_leak
import src.states as st

@pytest.fixture(scope="module")
def E(): return load_all_events()

@pytest.fixture(scope="module")
def S():
    _need_states()
    return pd.concat([pd.read_pickle(f"{C.CACHE_DIR}/states_{g}.pkl") for g in C.GAME_IDS], ignore_index=True)

@pytest.fixture(scope="module")
def M():
    _need_states()
    return pd.concat([pd.read_pickle(f"{C.CACHE_DIR}/meta_{g}.pkl") for g in C.GAME_IDS], ignore_index=True)

# value in the README, allowed difference
README_NUMBERS = {
    "closeouts.value_per_ft_per100": (4.1, 0.05), "closeouts.break_even_ft": (9.0, 0.05),
    "closeouts.n": (563, 0), "closeouts.matched_pairs": (128, 0), "closeouts.hard_minus_slow_matched.0": (-0.080, 0.005),
    "closeouts.break_even_slow_hard.0": (7.5, 0.05), "switches.season_same_handler_fg_pp.0": (-6.6, 0.05),
    "switches.hunting_switch_minus_over_pp": (18.8, 0.05), "switches.hunting_weighted_pp.0": (16.3, 0.05),
    "model.bellman_corr": (0.82, 0.005), "model.hazard_logloss_skill_vs_base_rates": (0.39, 0.005),
}


def _get(R, key):
    for k in key.split("."): R = R[int(k)] if isinstance(R, list) else R[k]
    return R


def _need_states():
    if not os.path.exists(f"{C.CACHE_DIR}/states_{C.GAME_IDS[-1]}.pkl"): pytest.skip("run `python run_all.py` first")


def test_results_reproduce_readme():
    """The headline numbers in the README, within rounding."""
    p = f"{C.OUT_DIR}/results.json"
    if not os.path.exists(p): pytest.skip("run `python run_all.py` first")
    import json; R = json.load(open(p))
    for k, (want, tol) in README_NUMBERS.items():
        got = _get(R, k); assert abs(got - want) <= tol, (k, got, want)


def test_score_reconstruction(E):
    m = load_matches(); sh, ft = E["shots"], E["free_throws"]
    sh = sh.assign(p=np.where(sh.outcome, np.where(sh.three, 3, 2), 0)); ft = ft.assign(p=ft.outcome.astype(int))
    for gid, g in m.items():
        tot = lambda t: sh[(sh.gid == gid) & (sh.offTeamId == t)].p.sum() + ft[(ft.gid == gid) & (ft.offTeamId == t)].p.sum()
        assert (tot(g["home_team"]["id"]), tot(g["away_team"]["id"])) == (g["home_score"], g["away_score"]), gid

def test_orientation_matches_event_locations(E):
    po = E["possessions"].set_index("id").leftHoop; ok = n = 0
    for gid in C.GAME_IDS:
        T = build_tracking_cache(gid)
        for r in E["shots"][E["shots"].gid == gid].itertuples():
            j = np.where(T["PID"][r.startFrame] == r.shooterId)[0]
            if not len(j) or not isinstance(r.location, list): continue
            sg = 1 if po[r.possessionId] else -1
            d = np.hypot(T["P"][r.startFrame, j[0], 0] * sg - r.location[0], T["P"][r.startFrame, j[0], 1] * sg - r.location[1])
            n += 1; ok += d < 2
    assert ok / n > 0.99

def test_window_stops_at_decision(S, M):
    dec = S.cid.map(M.drop_duplicates("cid").set_index("cid").dec)
    assert (S.frame <= dec).all()
    assert ((S.frame == dec) == (S.is_dec == 1)).all()

def test_only_usable_chances(S, M):
    u = M.drop_duplicates("cid").set_index("cid").usable
    assert S.cid.map(u).all()

def test_feature_sets_have_no_leaky_columns(S):
    for name in ["A", "A+C", "A+B", "A+B+C", "A+B+C-rim", "A+B+C-lanes"]:
        assert_no_leak(feature_set(list(S.columns), name))
    full = feature_set(list(S.columns), "A+B+C")
    assert "t_to_dec" not in full and "is_dec" not in full

def test_event_counts_are_causal(S, E):
    rs = S.sample(400, random_state=0)
    pa = E["passes"]; pk = E["picks"]
    for r in rs.itertuples():
        assert r.c_n_pass == ((pa.chanceId == r.cid) & (pa.startFrame <= r.frame)).sum()
        assert r.c_n_pick == ((pk.chanceId == r.cid) & (pk.frame <= r.frame)).sum()

def test_features_invariant_to_future_events(monkeypatch):
    """Removing all action/touch/matchup events after a cutoff must not change features of earlier frames."""
    if not os.path.exists(f"{C.CACHE_DIR}/catch_thetas_logo.json"): pytest.skip("run `python run_all.py` first")
    gid = 188630
    base, _, _ = st.build_game_states(gid, with_options=False)
    cutoff = int(base.frame.quantile(0.5))
    orig = st.load_events
    def trunc(g):
        ev = orig(g)
        for k in ["touches", "passes", "dribbles", "picks", "handoffs", "off_ball_screens", "drives",
                  "isolations", "posts", "closeouts", "matchups"]:
            df = ev[k]
            col = "startFrame" if "startFrame" in df.columns else "frame"
            ev[k] = df[df[col] <= cutoff]
        return ev
    monkeypatch.setattr(st, "load_events", trunc)
    tr, _, _ = st.build_game_states(gid, with_options=False)
    cols = feature_set(list(base.columns), "A+B+C")
    a = base[base.frame <= cutoff].set_index(["cid", "frame"])[cols]
    b = tr.set_index(["cid", "frame"]).loc[a.index, cols]
    diff = ~np.isclose(a.values.astype(float), b.values.astype(float), equal_nan=True)
    assert diff.sum() == 0, a.columns[diff.any(0)].tolist()

def test_hazard_labels_consistent():
    import os
    p = f"{C.OUT_DIR}/frames_oof.pkl"
    if not os.path.exists(p): pytest.skip("models not run yet")
    F = pd.read_pickle(p)
    assert ((F.haz != "none") <= (F.t_to_dec < C.HAZARD_FRAMES / C.FPS)).all()

def test_option_rows_are_pre_decision_and_held():
    import os
    if not os.path.exists(f"{C.OUT_DIR}/options_oof.pkl"): pytest.skip("models not run yet")
    O = pd.read_pickle(f"{C.OUT_DIR}/options_oof.pkl")
    assert (O.t_to_dec > 0).all() and O.p_int.between(0, 1).all()
    assert_no_leak(feature_set(list(O.columns), "A+B+C"))


def test_within_player_removes_handler_selection():
    """Synthetic: coverage has no effect, but 'under' is used mostly against high scorers.
    Pooled comparison is biased; the within-handler estimate is ~0."""
    from src.within_player import within_diff
    rng = np.random.default_rng(0); n = 400
    skill = rng.uniform(0.4, 1.2, n)
    n_over = rng.integers(20, 80, n); n_under = (10 + 60 * (skill - 0.4)).astype(int)
    H = pd.DataFrame(dict(n_over=n_over, n_under=n_under,
                          handler_pts_over=rng.poisson(skill * n_over), handler_pts_under=rng.poisson(skill * n_under)))
    r = within_diff(H, "over", "under", "handler_pts", min_picks=10, B=200)
    assert r["pooled_same_handlers"] > 0.05 and abs(r["within"]) < 0.03

