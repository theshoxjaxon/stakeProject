# How EdgeAI calculates a prediction

Written 27 December 2026. For the code-level details see `DOCUMENTATION.md`, section 4.

## In short

Two independent models each give three probabilities: home win, draw, away win. The app shows
their average. The pick marked "Model pick" is simply the most likely of the three.

## Step by step

**1. Results come in.** Once a day (06:17 UTC, 11:17 in Tashkent) the job collects final scores,
marks every pick right or wrong, and recalculates both models from all stored matches.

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

**4. The average.** Each probability shown is (A + B) / 2. If Model B cannot be calculated, or
does not know a team, Model A is used alone.

**5. Freeze.** Predictions stop changing at kickoff, so the record cannot be improved afterwards.
A team with fewer than 10 stored matches gets no prediction.

### Example

Home team 1600 points, away team 1500.

| | Home | Draw | Away |
|---|---|---|---|
| Expected goals, Model A | 1.90 | | 0.80 |
| Model A, before the correction | 62.8% | 21.8% | 15.3% |
| Model A, after it | 59.2% | 23.5% | 17.3% |
| Model B (made-up numbers for this example) | 55.0% | 24.0% | 21.0% |
| **Shown in the app** | **57.1%** | **23.8%** | **19.1%** |

If the home team loses, it drops 14 points and the away team gains 14. If it wins, only 6 move.

## Points for your own picks

A correct pick earns 1000 ÷ its probability in percent. A 50% pick earns 20, a 25% pick earns 40.
A wrong pick earns 0. Picks close at kickoff.

## Why picks lose

A 60% pick is supposed to lose 4 times in 10. In the test on 1,332 real matches (July 2025 to
December 2026):

| Model's confidence | Matches | Right | It promised |
|---|---|---|---|
| under 45% | 482 | 36.5% | 40.6% |
| 45–60% | 549 | 50.6% | 51.6% |
| over 60% | 301 | 75.1% | 67.8% |

So picks under 45% are close to a guess between three outcomes, and picks over 60% are the
dependable ones.

Of the 652 lost picks, 334 (about half) were draws. The model almost never picks a draw, because
a draw is rarely the single most likely result, although 1 match in 4 ends in one.

What the models do not see: injuries, line-ups, suspensions, weather, motivation.

## What we learn from lost picks

**Automatically, every day.** Every result, lost picks included, moves the Elo points and is part
of the next attack and defence calculation. Nobody has to do anything.

**The formula itself** is changed only when a change wins on matches it was not built on. A few
lost picks cannot show that: 3 right out of 5 is what a 40% model and an 80% model can both
easily produce. So changes are tested on thousands of matches.

### Upgrade of 27 December 2026

| Idea | Tested on | Result | Decision |
|---|---|---|---|
| Average Model A and Model B (before: only A) | 5,811 matches, 2019–2025 | probability error 0.9926 → 0.9894, better beyond chance (95% interval −0.0052 to −0.0011); right picks 52.1% → 52.5%, could be chance | **adopted** |
| The same average | 1,332 newer matches | error 0.9932 → 0.9894; right picks 52.0% → 51.1%. Both could be chance | same direction on error |
| Goal margin, season reset, lower start for promoted teams, new constants in Model A | tuned on 9,298 matches, checked on 1,332 newer ones | error 0.9932 → 0.9941; right picks 52.0% → 51.5% | rejected |

"Error" is log loss: lower is better. It punishes being confidently wrong.
In plain words: the percentages became a little more honest. The number of right picks stays
about the same, near 52%.

### What could help more

Bookmakers' closing odds were right 53–54% of the time in the same tests, better than both
models. Mixing odds into the forecast would likely help more than any other change. It is a product
decision, not made here: the prediction would then partly repeat the bookmaker. The odds the app
sees are also older than the closing odds tested, so the gain would be smaller.

## Check a new idea

    python -m src.backtest --leagues E0 SP1 D1 --workers 6 --name backtest_<date>

It replays the seasons week by week, uses only matches played before each week, and writes a
report to `reports/`. The report behind the 1,332 matches is
`reports/backtest_2026-12-27_blend.md`. The 2019–2025 check was a one-off with monthly
recalculation on older seasons from football-data.co.uk.

To go back to the old formula set `MODEL_PATH=elo` on the `api` and `cron` services.
