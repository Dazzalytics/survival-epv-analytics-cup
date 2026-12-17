# What Shot Quality Can't See: How Defenses Win Before and After the Look

*Analytics Cup 2.0. Liga ACB 2025-26: 10 tracked games plus 293-game season aggregates; no outside data.*

## The question

SkillCorner's shotQuality rates how good a look is for an average shooter. By design, it cannot say whether the shot happens or how well it is finished. We built a model that prices every moment of a possession and ask what defensive choices are worth beyond the look.

## The model: Survival EPV

For every tracked frame (5 per second) with state $s_t$, Survival EPV estimates the expected points of the chance and the risk of each way it can end in the next second. The value target removes outcome noise: a shot is worth its expected points, not whether it went in.

$$\text{EPV}(s_t)=\mathbb{E}\left[v \mid s_t\right],\qquad v=\begin{cases}x\,k+(1-x)\,p_{\text{or}}\,V_{\text{put}} & \text{shot}\\ 0 & \text{turnover}\\ V_{\text{FT}}\ \text{or}\ V(\text{next chance}) & \text{foul, offense keeps the ball}\end{cases}$$

Here $x$ is SkillCorner's make probability, $k$ the shot's points, $p_{\text{or}}$ the offensive-rebound probability from player positions at release, and $V_{\text{put}}$ the value of a putback chance. A hazard model gives the next-second risks:

$$h_e(s_t)=P(\text{event } e \text{ within } 1\text{ s}\mid s_t),\qquad e\in\{\text{shot},\ \text{turnover},\ \text{foul}\}$$

and the two must agree, which we check on held-out games (correlation 0.82):

$$\text{EPV}(t)\approx h_{\text{shot}}\,V_{\text{shot}}(t)+h_{\text{foul}}\,V_{\text{foul}}+h_{\text{none}}\,\text{EPV}(t+1\,\text{s})$$

All models are gradient-boosted trees on tracking and event state, trained leaving one game out, so every number comes from games the model never saw. Next-second log-loss is 39% below base rates. An action's value is the change in EPV it causes; for a closeout, $\Delta\text{EPV}=\text{EPV}(t_{\text{catch}}+2\,\text{s})-\text{EPV}(t_{\text{catch}}-0.4\,\text{s})$.

## 1. Closeouts: every foot past 9 counts, and so does the approach

![Figure 1. Closeout value by distance at the catch](docs/figure1_closeouts.png)

*Figure 1. Change in the offense's EPV by defender distance at the catch: all closeouts, and slow vs hard approaches.*

Across 563 closeouts (Figure 1):
- Each foot between the defender and the catcher when the ball arrives is worth **+4.1 points per 100 closeouts** to the offense.
- The **break-even is 9.0 ft**; it moves by less than 0.2 ft when any game is left out.

Speed is the second lever: in Figure 1 the slow line sits above the hard one. We matched 128 hard and slow closeouts within 1 ft of each other (the middle half sit between 10 and 13 ft), on the same spot and shot clock:
- Hard approaches cut shots from 60% to 37% and raise drives from 13% to 29%.
- Coaches know a hard closeout trades the shot for the drive. Our model prices the trade: drives are worth less than the shots they replace, so a hard closeout **lowers EPV by 0.08** \[0.03, 0.13\], about 2 feet of distance.
- A drifting defender has to be within about 7.5 ft to break even, against about 9 ft for one closing hard.

It does not depend on our model: re-scored with SkillCorner's shot-quality points, each foot is worth +5.0 per 100 and hard closeouts still win.

**Coaching insight:** be within 9 feet when the ball arrives, and close out hard.

## 2. Switches: the same look, worse finishing

In the 10 games, shot quality after a switch matches going over (41.1% vs 41.9%), but shooters convert 7.5 points further below it.

The 293-game season confirms it. For the same handler facing both coverages (about 22,000 picks):
- he makes **6.6 percentage points fewer** of his shots against a switch \[−10.0, −3.5\];
- he still makes 4.9 fewer at his own two-point and three-point shot mix.

In the tracked games the drop concentrates in the handler finishing inside the arc; a bigger contester explains little of it.

**Coaching insight:** switching does not give up worse looks; it lowers how well the handler finishes, which shot quality misses.

## 3. The offense's counter: attack the switch, don't hunt it

After a switch, a post-up or isolation follows on **29% of picks, against 11% after over**: +16.3 points \[9.0, 24.4\] after weighting for defense, spot, clock and roles, and p = 0.0005 in a label-shuffle test.

The EPV path from the screen shows what the extra time buys:
- **Attacking within 3 s** gains +0.05 points by 3 s.
- **Hunting** takes 6.5 s to a decision and only holds value; after over, hunting loses value.
- **Switches push the shot later:** 0.8 s more from the pick to the shot \[0.3, 1.3\].

**Coaching insight:** the switch makes the offense spend time. Spend it attacking, not hunting.

## What each choice is worth

*Table 1. EPV points to the offense per 100 events (positive favours the offense), with supporting evidence from outside the model.*

| Defensive choice | EPV per 100 \[95% CI\] | Evidence |
| --- | --- | --- |
| Closeout from 12+ ft instead of within 9 ft | **+29.7** \[23.8, 36.1\] | Season, same shooter: tight vs open contest −17.5 FG pts |
| Slow instead of hard closeout, same distance | **+8.0** \[3.3, 13.2\] | Shots 60% → 37%, drives 13% → 29%; shuffle p = 0.007 |
| Each foot of distance past 9 ft | **+4.1** \[3.4, 5.0\] | Break-even 9.0 ft whichever game is left out |
| Switch instead of over (finish-aware) | −5.9 \[−13.1, +1.2\] | Season, same handler: −6.6 FG pts \[−10.0, −3.5\] |
| Hunting instead of attacking a switch | −5.5 \[−22.8, +11.3\] | Hunting rises from 11% to 29% after a switch |

Closeouts are where the points are; coverage effects are small in 10 games but show at season scale.

## How robust it is

No headline depends on one game; the closeout and hunting results hold in every half-split. The hard-closeout gap holds at 1 s, 3 s or end-of-chance windows and grows when re-matched for defensive rotation. 20 of the 32 claims behind this story survive a Benjamini–Hochberg correction, including every closeout result.

## Limitations

Ten tracked games (1–2 per team); coverage is chosen, so matching and weighting reduce bias without removing it; the season files hold direct picks and the handler's own outcomes only; shotQuality's blind spots are ours too. We left out player credit because 10-game values do not replicate across the season.

## Reproduce

Python 3.11+ and about 4 GB of memory, in a clean environment:

```bash
git clone https://github.com/Dazzalytics/survival-epv-analytics-cup.git
cd survival-epv-analytics-cup
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run_all.py                # about 45 minutes on 2 CPU cores
python -m pytest -q tests        # data, leakage and README-number checks
```

Data stream from SkillCorner's [opendata-basketball](https://github.com/SkillCorner/opendata-basketball) repository into memory at a pinned commit; nothing is saved to disk. Results go to `outputs/`: `results.json` (every number above), Table 1, Figure 1, and a local page replaying eight key plays.

All code is our own, written for the Cup, on open-source libraries only. MIT licence.
