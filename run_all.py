"""Reproduce every number and figure in the README from SkillCorner's open data.

    python run_all.py            # full run (about 30-45 min on 2 CPU cores, ~4 GB RAM)
    python run_all.py --from analysis     # re-run only the analysis steps (models already trained)

The data are read straight from SkillCorner's GitHub repository into memory at a pinned commit; nothing from the
dataset is written to disk. Model features, held-out predictions, summaries and figures are written to outputs/.
"""
import argparse, os, runpy, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.join(HERE, "survival_epv")
sys.path.insert(0, PKG)          # modules import `config` and `src.*` from the package folder

STEPS = [  # (name, kind, target)
    ("pass and closeout model", "script", "src/passmodel.py"),
    ("catch-model parameters per held-out game", "script", "pipeline/fit_thetas.py"),
    ("frame states for the 10 games", "states", None),
    ("train models leaving one game out", "script", "pipeline/run_models.py"),
    ("validation", "script", "pipeline/evaluate.py"),
    ("held-out frame predictions", "script", "pipeline/export_frames.py"),
    ("analysis: coverage mechanism", "script", "analysis/coverage_mechanism.py"),
    ("analysis: shot quality and closeout speed by coverage", "script", "analysis/coverage_extensions.py"),
    ("analysis: season test, hunting, weighting, shuffle tests", "script", "analysis/coverage_robust.py"),
    ("analysis: finishing layer", "script", "analysis/finishing_layer.py"),
    ("analysis: leave-one-game-out and multiple testing", "script", "analysis/final_checks.py"),
    ("analysis: closeout velocity and matched pairs", "script", "analysis/closeout_velocity.py"),
    ("analysis: screener gravity", "script", "analysis/screener_gravity.py"),
    ("analysis: cost table and time after a switch", "script", "analysis/storyline_batch.py"),
    ("analysis: closeout robustness", "script", "analysis/robust_closeouts.py"),
    ("README Figure 1", "script", "analysis/readme_fig1.py"),
    ("README Table 1 and results.json", "script", "analysis/results.py"),
    ("eight-plays page", "script", "plays/plays_page.py"),
]


def run_states():
    import config as C
    from src.states import build_game_states
    for gid in C.GAME_IDS:
        t = time.time(); S, M, O = build_game_states(gid)
        S.to_pickle(f"{C.CACHE_DIR}/states_{gid}.pkl"); M.to_pickle(f"{C.CACHE_DIR}/meta_{gid}.pkl"); O.to_pickle(f"{C.CACHE_DIR}/options_{gid}.pkl")
        print(f"   game {gid}: {len(S)} states, {len(O)} option rows ({time.time() - t:.0f} s)", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="start", default=None, help="start at the first step whose name contains this text, e.g. 'analysis'")
    ap.add_argument("--ablations", action="store_true", help="also train the feature-ablation models (adds ~40 min)")
    a = ap.parse_args()
    if a.ablations: os.environ["SEPV_ABLATIONS"] = "1"
    import config as C
    for d in [C.OUT_DIR, C.CACHE_DIR, C.FIG_DIR]: os.makedirs(d, exist_ok=True)
    steps = STEPS
    if a.start:
        i = next((k for k, s in enumerate(STEPS) if a.start in s[0]), None)
        if i is None: sys.exit(f"no step matches '{a.start}'")
        steps = STEPS[i:]
    t0 = time.time()
    for k, (name, kind, target) in enumerate(steps, 1):
        t = time.time(); print(f"[{k}/{len(steps)}] {name}", flush=True)
        if kind == "states": run_states()
        else: runpy.run_path(os.path.join(PKG, target), run_name="__main__")
        print(f"   done in {time.time() - t:.0f} s", flush=True)
    print(f"All steps finished in {(time.time() - t0) / 60:.1f} min. Results: {C.OUT_DIR}/results.json, "
          f"Table 1: {C.OUT_DIR}/table1.md, Figure 1: {C.FIG_DIR}/readme_fig1_closeouts.png", flush=True)


if __name__ == "__main__":
    main()
