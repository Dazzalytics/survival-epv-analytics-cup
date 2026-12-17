"""README Figure 1 (single panel, no sub-panels): closeout value by defender distance at the catch,
all closeouts with the 9 ft break-even, plus fitted lines for slow and hard approaches (bottom and top third of
approach speed). Output: figures/readme_fig1_closeouts.png
"""
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import config as C
OUT, FIG = C.OUT_DIR, C.FIG_DIR; rng = np.random.default_rng(5)
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
OFF, DEF, SLOW, HARD = "#1d3f73", "#c23b33", "#b45309", "#15803d"
CO = pd.read_csv(f"{OUT}/closeout_velocity_rows.csv")
fig, ax = plt.subplots(figsize=(10, 5.6))
for lo, hi in [(4, 6), (6, 8), (8, 10), (10, 12), (12, 15), (15, 30)]:
    g = CO[(CO.dist >= lo) & (CO.dist < hi)]
    c = g.groupby("cid").d_epv.agg(["sum", "count"]); k = rng.integers(0, len(c), (2000, len(c)))
    bs = c["sum"].values[k].sum(1) / c["count"].values[k].sum(1); m, x = g.d_epv.mean(), g.dist.mean()
    ax.errorbar(x, m, yerr=[[m - np.percentile(bs, 2.5)], [np.percentile(bs, 97.5) - m]], fmt="o", c=OFF, capsize=3, ms=7, zorder=3)
    ax.annotate(f"n={len(g)}", (x, m), xytext=(7, -13), textcoords="offset points", fontsize=8, color="#5b6878")
WA = CO[(CO.dist >= 6) & (CO.dist <= 18)]; xs = np.linspace(6, 18, 2)
b = np.polyfit(WA.dist, WA.d_epv, 1); be = -b[1] / b[0]
W = WA.dropna(subset=["v_app"]).copy()
ax.plot(xs, np.polyval(b, xs), c=OFF, lw=2.5, label=f"all closeouts: +{b[0]*100:.1f} points per 100 per foot, break-even {be:.1f} ft")
W["t"] = pd.qcut(W.v_app, 3, labels=["slow", "medium", "hard"])
for nm, col in [("slow", SLOW), ("hard", HARD)]:
    g = W[W.t == nm]; q = np.polyfit(g.dist, g.d_epv, 1); bq = -q[1] / q[0]
    ax.plot(xs, np.polyval(q, xs), c=col, lw=1.6, ls="--",
            label=f"{'slow' if nm == 'slow' else 'hard'} approach ({g.v_app.min():.0f}–{g.v_app.max():.0f} ft/s): break-even {bq:.1f} ft")
    ax.plot([bq], [0], "o", mfc="white", mec=col, ms=8, mew=2, zorder=4)
ax.axhline(0, c="k", lw=.7); ax.axvline(be, c=OFF, ls=":", lw=1)
ax.annotate("offense gains", (18.3, 0.03), fontsize=9, color="#5b6878", ha="right")
ax.annotate("defense gains", (18.3, -0.05), fontsize=9, color="#5b6878", ha="right")
ax.set(xlabel="defender distance from the catcher when the ball arrives (ft)", ylabel="change in the offense's EPV across the closeout (points)",
       title="Closeout value by distance at the catch, 563 closeouts in 10 games (EPV scored on held-out games)")
ax.title.set_fontsize(11.5); ax.set_xlim(4.5, 18.6)
ax.legend(frameon=False, fontsize=9, loc="upper left")
plt.tight_layout(); plt.savefig(f"{FIG}/readme_fig1_closeouts.png", bbox_inches="tight", dpi=150); plt.close()
print("ok", round(be, 2))
