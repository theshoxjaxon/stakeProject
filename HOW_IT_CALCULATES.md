# How EdgeAI calculates a prediction

Written 27 December 2026. For the code-level details see `DOCUMENTATION.md`, section 4.

## In short

Each forecast is three probabilities: home win, draw, away win. They are mixed from four sources:

| Source | What it looks at | Share |
|---|---|---|
| Bookmakers' odds before the match | everything the market knows, injuries and line-up news included | 75% |
| Model C, shots | shots, shots on target, corners, goals, Elo points | 12.5% |
| Model A, team strength | who won, against whom | 6.25% |
| Model B, attack and defence | goals scored and conceded | 6.25% |

The pick marked "Model pick" is the most likely of the three. At 60% or more it is called a
**strong pick**.

**Be open about it:** most of the forecast now comes from the bookmakers. That is what made it better.

## Step by step

**1. Results come in.** Once a day (06:17 UTC, 11:17 in Tashkent) the job collects final scores,
marks every pick right or wrong, and recalculates the models from all stored matches.

**2. Model A, team strength (Elo).** Every team starts at 1500 points. After each match points
move from the loser to the winner:

    expected = 1 / (1 + 10^((away − (home + 50)) / 400))
    change   = 20 × (result − expected)        result: win 1, draw 0.5, loss 0

The 50 is home advantage. Losing as the favourite costs more than losing as the outsider.
The expected score is turned into expected goals (2.7 per match, shared between the teams),
and the Poisson formula turns those into the chance of every score from 0–0 to 5–5. Adding up
the scores gives home, draw and away. A final correction (temperature 1.147) makes them
slightly less extreme, because the raw numbers were a little too sure of themselves.

**3. Model B, attack and defence (Dixon-Coles).** This one uses the goals, not only who won.
It finds the attack and defence value of every team that best explains all past scores, plus
home advantage and a correction for low scores such as 0–0 and 1–1.

**4. Model C, shots.** Goals are few, so luck hides how well a team plays. Shots are many. For
goals, shots on target, shots and corners every team keeps an attack and a defence rating. After a
match each moves by 10% of the surprise (expected 5 shots on target, had 8: +0.3), and it keeps 85%
over the summer. The gaps between the two teams go through a formula fitted on 10,287 matches from
2015 to 2025. The data comes from the free files the job already downloads.

**5. Bookmakers' odds.** Odds of 2.00 mean about 50%. The three always add up to more than 100%: that
extra is the bookmaker's margin, and it is removed. The average of all bookmakers in the last
download is used. The app already downloaded these odds, so this costs no extra credits.

**6. The mix.**

    ours  = ((A + B) / 2 + C) / 2
    shown = 0.25 × ours + 0.75 × odds

If Model B or C does not know a team, the others are used without it. A match without odds gets no
prediction.

**7. Freeze.** Predictions stop changing at kickoff, so the record cannot be improved afterwards.
A team with fewer than 10 stored matches gets no prediction.

### Example

Home team 1600 points, away team 1500.

| | Home | Draw | Away |
|---|---|---|---|
| Expected goals, Model A | 1.90 | | 0.80 |
| Model A, before the correction | 62.8% | 21.8% | 15.3% |
| Model A, after it | 59.2% | 23.5% | 17.3% |
| Model B (made-up) | 55.0% | 24.0% | 21.0% |
| Model C (made-up) | 53.0% | 25.0% | 22.0% |
| Ours: A and B averaged, then with C | 55.1% | 24.4% | 20.6% |
| Odds without the margin (made-up) | 50.0% | 26.0% | 24.0% |
| **Shown in the app** | **51.3%** | **25.6%** | **23.1%** |

If the home team loses, it drops 14 points and the away team gains 14. If it wins, only 6 move.

## Points for your own picks

A correct pick earns 1000 ÷ its probability in percent. A 50% pick earns 20, a 25% pick earns 40.
A wrong pick earns 0. Picks close at kickoff.

## Why picks lose

A 60% pick is supposed to lose 4 times in 10. In the test on 1,332 real matches (July 2025 to
December 2026):

| Model's confidence | Matches | Right | It promised |
|---|---|---|---|
| under 45% | 463 | 40.8% | 40.7% |
| 45–60% | 531 | 49.9% | 51.8% |
| 60% and over (strong) | 338 | 74.0% | 69.9% |

So picks under 45% are close to a guess between three outcomes, and picks over 60% are the
dependable ones.

Of the 628 lost picks, 334 (about half) were draws. The model almost never picks a draw, because
a draw is rarely the single most likely result, although 1 match in 4 ends in one.

What our own models do not see: injuries, line-ups, suspensions, weather, motivation. The odds
include such news only up to the moment the job downloads them.

## What we learn from lost picks

**Automatically, every day.** Every result, lost picks included, moves the Elo points and is part
of the next attack and defence calculation. Nobody has to do anything.

**The formula itself** is changed only when a change wins on matches it was not built on. A few
lost picks cannot show that: 3 right out of 5 is what a 40% model and an 80% model can both
easily produce. So changes are tested on thousands of matches.

### Second upgrade of 27 December 2026: shots and odds

All percentages are right picks; "error" is explained below the next table.

| Version | 5,080 matches, 2020–2025 | 1,332 newest matches | Error on the newest |
|---|---|---|---|
| Before (A and B) | 52.4% | 51.1% | 0.9894 |
| A, B and C | 53.0% | 51.7% | 0.9867 (could be chance) |
| **A, B, C and 75% odds** | **53.7%** | **52.9%** | **0.9788** |
| Only the odds | 54.2% | 52.9% | 0.9787 |

Against the version before, on the newest matches: right picks +0.5 to +3.1 points, error −0.0178 to
−0.0035 (95% intervals), so better beyond chance. Three cautions:

- Our own models add nothing measurable on top of the odds. The 25% keeps the forecast partly ours.
- The newest matches were looked at several times while ideas were tested, so expect a little less.
- The test used average odds collected shortly before each match round. The app's forecast is made
  once a day from the odds of that morning.

Also tried: boosted trees (a machine-learning method) on the same data. Error 0.9895 against 0.9853
for the simple formula, so rejected.

**The ceiling.** If the final odds were the exact truth, always choosing the favourite would be right
about 53% of the time. No version will get every match 60–70% right. Only choosing matches can:
strong picks are about 1 match in 4 and were right 74% of the time.

### First upgrade of 27 December 2026

| Idea | Tested on | Result | Decision |
|---|---|---|---|
| Average Model A and Model B (before: only A) | 5,811 matches, 2019–2025 | probability error 0.9926 → 0.9894, better beyond chance (95% interval −0.0052 to −0.0011); right picks 52.1% → 52.5%, could be chance | **adopted** |
| The same average | 1,332 newer matches | error 0.9932 → 0.9894; right picks 52.0% → 51.1%. Both could be chance | same direction on error |
| Goal margin, season reset, lower start for promoted teams, new constants in Model A | tuned on 9,298 matches, checked on 1,332 newer ones | error 0.9932 → 0.9941; right picks 52.0% → 51.5% | rejected |

"Error" is log loss: lower is better. It punishes being confidently wrong.
In plain words: the percentages became a little more honest. The number of right picks stays
about the same, near 52%.

### What could help more

Fresher odds: the final odds before kickoff were right 53.2% of the time on the newest matches, against
52.9%. Updating odds again shortly before kickoff would use more Odds API credits, so it is not done.

## Check a new idea

    python -m src.backtest --leagues E0 SP1 D1 --workers 6 --name backtest_<date>

It replays the seasons week by week, uses only matches played before each week, and writes a
report to `reports/`. The report behind the 1,332 matches is
`reports/backtest_2026-12-27_blend.md`. The 2019–2025 check was a one-off with monthly
recalculation on older seasons from football-data.co.uk.

`python -m src.shots_model` refits Model C and scores it on newer matches.

To take the odds out set `ODDS_WEIGHT=0` on the `cron` service. To go back to Model A alone set
`MODEL_PATH=elo` on `api` and `cron`.
