# Beyond the Look: How Defensive Schemes Shape Possession Value

**SkillCorner x PySport Analytics Cup 2.0**

## Question

Shot quality tells you how good a look was, regardless of who shoots. By design, it can't price the shots a defense takes away or how a defense changes finishing. That's what we set out to evaluate using a survival-EPV model.
[YouTube Presentation](https://www.youtube.com/watch?v=d_y8eWjEBs0)

## The model: Survival EPV

At every tracked frame (5 per second), with state $s_t$, Survival EPV estimates the chance's expected points and the next-second risk of each way it can end. The state $s_t$ holds 97 features known at time $t$: game context (clocks, score margin, how the chance started); the ball handler's position, speed and nearest defenders; rim protection; each teammate's passing lane and spacing; ball pressure; and what has happened so far in the chance (current action, last pick's coverage, passes). Shots count at expected, not actual, points, which removes outcome noise.

```math
\text{EPV}(s_t)=\mathbb{E}\left[v \mid s_t\right],\qquad
v=\begin{cases}
x\,k+(1-x)\,p_{\text{or}}\,V_{\text{put}} & \text{shot}\\
0 & \text{turnover}\\
V_{\text{FT}}\ \text{or}\ V(\text{next chance}) & \text{foul, offense keeps the ball}
\end{cases}
```

Here, $x$ is the shot make probability, whose value is SkillCorner's shot quality; $k$ is the shot's points, $p_{\text{or}}$ is the offensive-rebound probability, and $V_{\text{put}}$ is the value of a putback chance. A hazard model gives the next-second risks:

```math
h_e(s_t)=P(\text{event } e \text{ within } 1\text{ s}\mid s_t),\qquad e\in\{\text{shot},\ \text{turnover},\ \text{foul}\}
```

and the two must agree (held-out correlation 0.82):

```math
\text{EPV}(t)\approx h_{\text{shot}}\,V_{\text{shot}}(t)+h_{\text{foul}}\,V_{\text{foul}}+h_{\text{none}}\,\text{EPV}(t+1\,\text{s})
```

All models are gradient-boosted trees trained leaving one game out, so every model number comes from games the model never saw. Next-second log-loss is 39% below base rates. An action's value is the change in EPV it causes; for a closeout, $\Delta\text{EPV}=\text{EPV}(t_{\text{catch}}+2\,\text{s})-\text{EPV}(t_{\text{catch}}-0.4\,\text{s})$.

## 1. Closeouts: every foot past 9 counts, and so does the approach

![Figure 1. Closeout value by distance at the catch](docs/figure1_closeouts.png)

*Figure 1. Closeout value by defender distance at the catch: all closeouts, slow and hard approaches.*

Across 563 closeouts (Figure 1):
- Each foot of distance at the catch is worth **+4.1 points per 100 closeouts**.
- The **break-even is 9.0 ft**.
- Arriving from **12 ft or more** instead of within 9 ft costs the defense **30 points per 100 closeouts** \[24, 36\].

Speed is the second lever. Matching 128 hard and slow closeouts at the same distance, spot and shot clock:
- Hard approaches cut shots from 60% to 37% and raise drives from 13% to 29%.
- Drives are worth less than the shots they replace, so a hard closeout **lowers EPV by 0.08** \[0.03, 0.13\], worth about 2 feet of distance.
- A slow closeout breaks even only within 7.5 ft, against 9 ft for a hard one.

Using SkillCorner's shot-quality points instead of our model, each foot is worth +5.0 per 100 and hard closeouts still win.

**Coaching insight:** be within 9 feet when the ball arrives, and close out hard.

## 2. Switches: the same look, worse finishing

In the 10 games, a switch doesn't give up worse looks: shot quality after a switched pick matches going over (41.1% vs 41.9%). Finishing changes: shooters make 5.4 points below shot quality after a switch and 2.1 above it after over, a 7.5-point gap that survives adjusting for shooter skill.

Ten games can't settle this (the interval includes zero), so we compared each handler with himself against both coverages across the 293-game season (about 22,000 picks, Figure 2):
- he makes **6.6 percentage points fewer** of his shots against a switch \[−10.0, −3.5\];
- part of that is shot mix (against a switch, 17 points more of his shots are threes), but at his own two- and three-point mix he still makes **4.9 fewer** \[−8.2, −1.6\].

![Figure 2. Same handler, switch minus over](docs/figure2_switch_finishing.png)

*Figure 2. Same handler's shooting, switch minus over (season, 95% intervals).*

In the tracked games the drop sits in the handler's own shots inside the arc, not in who contests. Pricing this finishing effect moves a switch from about even (−1.7 EPV per 100 picks) to −5.9 \[−13.1, +1.2\].

**Coaching insight:** a switch doesn't give up worse looks, but it lowers how well the handler finishes.

## 3. The offense's counter: attack the switch, don't hunt it

After a switch, a post-up or isolation follows on **29% of picks, against 11% after over** (+16.3 points after weighting for defense, spot, clock and roles). The EPV path from the screen favours attacking:
- **Attacking within 3 s** gains +0.05 points by 3 s.
- **Hunting** takes 6.5 s to a decision and only holds value.
- **The window closes:** on a quarter of switches the defense undoes the mismatch, typically about 4 s after the screen.

**Coaching insight:** attack the switch in the first 3 seconds, before the defense recovers.

## Implications

Closeouts are where defenses win or lose the most points per play; coverage choices like switching are smaller per play but add up over a season. For coaches: get within 9 feet, close out hard, and know that a switch costs the handler at the rim. One command turns SkillCorner tracking into frame-level EPV; as a Python package, it could let analysts price any defensive action.

## Robustness

- **No single game drives a result:** leaving out any game keeps the break-even within 8.9–9.1 ft and the hunting gap within 17–21 points.
- **Not chance:** within-game label shuffles produce gaps as large as ours in only 0.7% (hard closeouts) and 0.05% (hunting).
- **Window doesn't matter:** closeout results hold from 1 s after the catch to the chance's end.
- **Multiple testing:** 20 of 32 claims survive a Benjamini–Hochberg correction, including every closeout result.
- **Caveat:** defenses choose their coverage, so matching and weighting reduce selection bias, not remove it; with ten tracked games, switch effects rest on the season data.

## Reproducibility

**Data:** Liga ACB 2025-26 from SkillCorner's [opendata-basketball](https://github.com/SkillCorner/opendata-basketball): 10 tracked games plus 293-game season aggregates; no outside data. Read into memory at a pinned commit, never saved to disk.

**Run** (Python 3.11+, about 4 GB of memory, in a clean environment):

```bash
git clone https://github.com/Dazzalytics/survival-epv-analytics-cup.git
cd survival-epv-analytics-cup
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run_all.py                # about 45 minutes on 2 CPU cores
python -m pytest -q tests        # data, leakage and README-number checks
```

`run_all.py` rebuilds every number and figure into `outputs/`, plus a page replaying eight key plays; a full rerun on GitHub reproduced every headline number. All figures and validation results: [`docs/outputs/`](docs/outputs/README.md).

All code is built on open-source libraries only. MIT licence.
