# All outputs from a full run

Everything here was written by `python run_all.py` (no edits by hand). A second full run on GitHub's own machines, loading the data from SkillCorner's repository, reproduced the same headline numbers (checked by `tests/test_pipeline.py`). Rerunning the code rebuilds this whole folder in `outputs/`.

All model numbers come from games the model did not see: every model is trained on nine games and scores the tenth.

What is not here: frame-level predictions and the eight-plays page. They contain player positions derived from SkillCorner's tracking data, so they are produced locally by running the code.

- `results.json`: every number quoted in the main README.
- `table1.md`: what each defensive choice is worth, in EPV per 100 events, with supporting evidence.
- `summaries/`: one file per step, with all estimates, confidence intervals and sample sizes (listed at the end).

## 1. Model validation

![Calibration](figures/v2_calibration.png)

**`v2_calibration.png`**: four held-out checks.
- EPV calibration by decile.
- Reliability of the next-second shot, turnover and foul hazards.
- Cumulative turnover risk against observed turnovers.
- Calibration of the pass-catch model (AUC 0.82).

![Pressure and options](figures/v2_pressure_options.png)

**`v2_pressure_options.png`**: two checks.
- Ball pressure against turnovers in the next second, observed and predicted.
- How often the passer chose the receiver the model valued highest (41% against 25% at random).

Numbers: `summaries/eval_summary.json`.
- `h2`: hazard log-loss, 39% below base rates.
- `bellman`: EPV against the hazard decomposition, correlation 0.82.
- `h1_*`, `h3`–`h7`, `s1`, `dist`: the value, putback, rebound and outcome models.
- `catch`, `closeout`, `option_validation`, `receiver_calibration`: the passing layer.

## 2. Closeouts (README section 1)

| Figure | What it shows |
| --- | --- |
| `readme_fig1_closeouts.png` | README Figure 1: closeout value by distance at the catch, all closeouts, and slow against hard approaches |
| `c_closeout_rule.png` | Value per foot and the 9 ft break-even; average distance at the catch by team (descriptive) |
| `c_closeout_velocity.png` | Distance against approach speed against closing velocity; matched hard and slow pairs (what the catcher did next); break-even by approach speed |
| `c_closeout_speed.png` | Closeout value by distance and speed band; the catcher's shot quality and shot-making by approach speed |
| `c_robust_closeouts.png` | Hard against slow at five measurement windows; re-matching for defensive rotation; the label-shuffle test and split-half replication |
| `c_season_contest.png` | Season (293 games): FG% by contest level, and the same shooter tight against open |

## 3. Switches and finishing (README section 2)

| Figure | What it shows |
| --- | --- |
| `readme_fig2_switch_finishing.png` | README Figure 2: the same handler's FG% against a switch minus against over (season) |
| `c_season_switch.png` | Season: the same handler against switch, under and over (FG%, 2s, 3s, own shot mix, three-point share) |
| `c_shotmaking_by_coverage.png` | 10 games: shot quality allowed, FG% minus shot quality, and the same after shooter skill, by coverage |
| `c_switch_mechanism.png` | How the shot after a pick is contested: defender distance, heavy contests, a big as the closest defender |
| `c_finishing_terms.png` | Finishing adjustments on top of shot quality and shooter skill, and their held-out fit |
| `c_finishing_calib.png` | Calibration by coverage, and the switch value once finishing is priced |

## 4. Attacking or hunting the switch (README section 3)

| Figure | What it shows |
| --- | --- |
| `c_after_pick.png` | How often a post-up or isolation follows, and chance value, by coverage |
| `c_attack_vs_hunt.png` | After a switch: attacking within 3 s, slower play, and hunting the mismatch |
| `c_time_cost.png` | EPV path from the screen, and turnover risk absorbed while hunting |
| `c_switch_robust.png` | The hunting gap raw, weighted, and split by screener role, with shuffle tests |

## 5. Summary and robustness

| Figure | What it shows |
| --- | --- |
| `c_cost_table.png` | Every defensive choice in EPV per 100 events, including some not in the README. Its per-foot row (+4.2) uses a 6–18 ft fit; the README uses the main estimate (+4.1) |
| `c_final_checks.png` | Leave-one-game-out stability of the hunting gap, the switch finishing gap and the closeout break-even; team effect against switch effect |
| `c_screener_gravity.png` | Supporting check: how a shooting screener changes how his defender plays the pick |

Multiple testing: `summaries/robust_closeouts_summary.json` → `bh` (20 of 32 claims survive Benjamini–Hochberg, with each claim's p and q).

## Summary files

| File | Step |
| --- | --- |
| `eval_summary.json` | Model validation |
| `constants.json` | Fitted constants (free-throw rate, start-of-chance and putback values, offensive-rebound rates by zone) |
| `closeout_velocity_summary.json` | Closeout distance, speed and matched pairs |
| `robust_closeouts_summary.json` | Closeout robustness and multiple testing |
| `coverage_mechanism_summary.json` | Switch mechanism, after the pick, closeout rule |
| `coverage_extensions_summary.json` | Shot quality and shot-making by coverage, closeout speed |
| `coverage_robust_summary.json` | Season tests, weighting, shuffle tests, attack against hunt |
| `finishing_layer_summary.json` | Finishing layer |
| `final_checks_summary.json` | Leave-one-game-out and team effect |
| `storyline_batch_summary.json` | Cost table, time after a switch, season contest, checks without our model |
| `screener_gravity_summary.json` | Screener gravity |
