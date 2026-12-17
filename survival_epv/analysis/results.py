"""Collect the headline numbers used in the README into outputs/results.json and write README Table 1 to
outputs/table1.md. Every value is read from the analysis summaries produced earlier in the run."""
import json
import config as C
OUT = C.OUT_DIR
J = lambda n: json.load(open(f"{OUT}/{n}"))
EV, FC, RB, CV, SB, RC, X = (J("eval_summary.json"), J("final_checks_summary.json"), J("coverage_robust_summary.json"),
                             J("closeout_velocity_summary.json"), J("storyline_batch_summary.json"), J("robust_closeouts_summary.json"),
                             J("coverage_extensions_summary.json"))
h2 = {r["model"]: r for r in EV["h2"]}
full = FC["leave_one_game_out"]["full"]; rng = FC["leave_one_game_out"]["range"]
sw = RB["season"]["within"]["switch_minus_over"]["fg"]
cost = {c["item"]: c for c in SB["cost_table"]}
A = X["A_shotmaking_by_coverage"]["by_cov"]
res = {
    "model": {"hazard_logloss_skill_vs_base_rates": h2["H2 final (2-seed bag)"]["skill"], "bellman_corr": EV["bellman"]["corr"]},
    "closeouts": {"n": CV["n"], "value_per_ft_per100": full["slope"], "break_even_ft": full["break_even"],
                  "break_even_range_leave_one_game_out": rng["break_even"],
                  "per_sd_distance": X["B_closeout_speed"]["dEPV_joint"]["per_sd_distance"], "per_sd_approach_speed": CV["value_model"]["approach_speed_event"]["v_app"],
                  "hard_minus_slow_matched": CV["matched_approach"]["d_epv_diff"], "matched_pairs": CV["matched_approach"]["n_pairs"],
                  "shot_rate_slow_hard": [CV["matched_approach"]["slow_mix"]["shot"], CV["matched_approach"]["hard_mix"]["shot"]],
                  "drive_rate_slow_hard": [CV["matched_approach"]["slow_mix"]["drive"], CV["matched_approach"]["hard_mix"]["drive"]],
                  "break_even_slow_hard": [CV["break_even_by_approach_speed"]["slow approach"]["break_even"], CV["break_even_by_approach_speed"]["hard approach"]["break_even"]],
                  "shuffle_p_matched": RC["shuffle_matched"]["d_epv"]["p"], "split_half_both_agree_pct": RC["split_half"]["hard_minus_slow_epv"]["both_halves_pct"]},
    "switches": {"shot_quality_switch_over": [A["switch"]["sq100"][0], A["over"]["sq100"][0]],
                 "season_same_handler_fg_pp": [sw["est"] * 100, sw["lo"] * 100, sw["hi"] * 100, sw["handlers"]],
                 "season_same_handler_fg_own_mix_pp": RB["season"]["within"]["switch_minus_over"]["fg_minus_mix"]["est"] * 100,
                 "hunting_switch_minus_over_pp": full["hunting"], "hunting_weighted_pp": RB["ipw"]["later"],
                 "hunting_shuffle_p": RB["permutation"]["later"]["p"],
                 "epv_gain_by_3s_attack": SB["epv_path"]["paths"]["switch|attack"]["mean"][6],
                 "pick_to_shot_extra_seconds": SB["time_cost"]["late_shot_by_pick_clock"]["elapsed_diff"]},
    "multiple_testing": {"n_tests": RC["bh"]["n_tests"], "n_survive": RC["bh"]["n_survive"]},
    "cost_table": cost,
}
json.dump(res, open(f"{OUT}/results.json", "w"), indent=1)
rows = [("Closeout from 12+ ft instead of within 9 ft", cost["Closeout arriving 12+ ft vs within 9 ft"],
         f"Season, same shooter: tight vs open contest {SB['season_contest']['plus_minus_open'][0]:+.1f} FG pts"),
        ("Slow instead of hard closeout, same distance", cost["Slow vs hard closeout, same distance"],
         f"Shots {res['closeouts']['shot_rate_slow_hard'][0]:.0f}% → {res['closeouts']['shot_rate_slow_hard'][1]:.0f}%, drives "
         f"{res['closeouts']['drive_rate_slow_hard'][0]:.0f}% → {res['closeouts']['drive_rate_slow_hard'][1]:.0f}%; shuffle p = {res['closeouts']['shuffle_p_matched']:.3f}"),
        ("Each foot of distance past 9 ft", dict(value=full["slope"], lo=None, hi=None),
         f"Break-even {full['break_even']:.1f} ft ({rng['break_even'][0]:.1f}–{rng['break_even'][1]:.1f} ft leaving out any game)"),
        ("Switch instead of over (finish-aware)", cost["Switch vs over (finish-aware)"],
         f"Season, same handler: {sw['est']*100:+.1f} FG pts [{sw['lo']*100:.1f}, {sw['hi']*100:.1f}]"),
        ("Hunting instead of attacking a switch", cost["Hunt vs attack, after a switch"],
         f"Post-up or isolation after a switch: {full['hunting']:+.1f} pts vs over; shuffle p = {RB['permutation']['later']['p']:.4f}")]
ci = lambda c: f" [{c['lo']:+.1f}, {c['hi']:+.1f}]" if c.get("lo") is not None else ""
md = ["| Defensive choice | EPV to the offense per 100 [95% CI] | Supporting evidence |", "| --- | --- | --- |"]
md += [f"| {a} | **{c['value']:+.1f}**{ci(c)} | {e} |" for a, c, e in rows]
open(f"{OUT}/table1.md", "w", encoding="utf-8").write("\n".join(md) + "\n")
print(json.dumps({k: v for k, v in res.items() if k != "cost_table"}, indent=1)); print("\n".join(md))
