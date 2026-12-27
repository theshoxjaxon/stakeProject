# Walk-forward backtest, 2026-12-27

- Leagues: E0, SP1, D1; evaluation from 2025-07-01 to 2026-12-07; training data from 2324 onwards (every match before the window).
- Refit schedule: **weekly**, 51 windows; total runtime 1.2 min (6 worker(s)); fit time per window median 5.9s, max 19.7s.
- Dixon-Coles fits that converged: 51 of 51. A failed fit leaves the engine unfitted, so those windows' (b)/(b+) forecasts are the Elo fallback, exactly as main.py would produce.
- rho across converged fits: -0.075 to -0.051; on the ±0.19 optimiser bound in 0 of 51.
- MIN_TEAM_MATCHES = 10: **134 of 1466 matches excluded** (9.1%) because a team had fewer completed matches in the training data. Tables below use the remaining 1332; every model and baseline is scored on exactly those matches.
- The form/H2H/rest multipliers changed the Dixon-Coles forecast in 99% of matches (0% would mean they silently did nothing).
- Which path the API serves: `MODEL_PATH` (default `blend`, (a+b)) in `main.py` and `/predict`; `elo` serves (a), `dc` the fitted Dixon-Coles engine; `FEATURES_ENABLED` (default false) switches the multipliers of (b+). `MODEL_TEMPERATURE` rescales (a).
- The market is a benchmark only; it is never an input to any model.

## Verdict

The Elo→Poisson path (a) beats the base rates (RPS 0.2032 vs 0.2293, a gap of 0.0261, 95% interval 0.0184 to 0.0336); Plain Dixon-Coles (b) beats the base rates (RPS 0.2030 vs 0.2293, a gap of 0.0263, 95% interval 0.0196 to 0.0328); Dixon-Coles with features (b+) beats the base rates (RPS 0.2037 vs 0.2293, a gap of 0.0256, 95% interval 0.0182 to 0.0329); The blend (a+b) beats the base rates (RPS 0.2019 vs 0.2293, a gap of 0.0274, 95% interval 0.0208 to 0.0338). The best of them is the blend (a+b) at RPS 0.2019; the market scores 0.1980, so it trails the market by 0.0038 RPS (95% interval 0.0012 to 0.0069). The API serves the blend (a+b) by default (MODEL_PATH=blend). On this evidence the best path is the blend (a+b), although it is not statistically separable from the Elo→Poisson path (a), plain Dixon-Coles (b). Caveats: the Dixon-Coles fit failed to converge in 0 of 51 weekly windows (forecasts there fall back to Elo), and rho sat on its ±0.19 bound in 0 of 51 converged fits, so its draw adjustment is not stable.

## All leagues

| Model | N | RPS | Log loss | Brier | Top-pick accuracy | Draw-pick rate |
|---|---|---|---|---|---|---|
| (a) Elo → xG → Poisson (predict.py) | 1332 | 0.2032 | 0.9950 | 0.5922 | 52.0% | 0.0% |
| (b) Dixon-Coles, fitted (poisson_model.py) | 1332 | 0.2030 | 0.9923 | 0.5906 | 50.7% | 0.5% |
| (b+) Dixon-Coles + form/H2H/rest, as main.py runs it | 1332 | 0.2037 | 0.9944 | 0.5919 | 50.2% | 0.7% |
| (a+b) average of (a) with its temperature and (b): served | 1332 | 0.2019 | 0.9894 | 0.5886 | 51.1% | 0.0% |
| (c) base rates (training H/D/A) | 1332 | 0.2293 | 1.0693 | 0.6466 | 44.7% | 0.0% |
| (d) market, de-margined closing odds | 1332 | 0.1980 | 0.9763 | 0.5805 | 53.2% | 0.2% |

Lower is better for RPS, log loss and Brier. Base rates are the floor any model must beat.

### Paired RPS differences (negative = first is better; 95% bootstrap interval)

| Comparison | Mean difference | 95% interval |
|---|---|---|
| elo_poisson vs base_rates | -0.0261 | -0.0336 to -0.0184 |
| dixon_coles vs base_rates | -0.0263 | -0.0328 to -0.0196 |
| dixon_coles_features vs base_rates | -0.0256 | -0.0329 to -0.0182 |
| blend vs base_rates | -0.0274 | -0.0338 to -0.0208 |
| blend vs market | +0.0038 | +0.0012 to +0.0069 |
| blend vs elo_poisson | -0.0014 | -0.0032 to +0.0006 |
| blend vs dixon_coles | -0.0012 | -0.0025 to +0.0002 |
| blend vs dixon_coles_features | -0.0019 | -0.0034 to -0.0002 |

## E0 (soccer_epl)

| Model | N | RPS | Log loss | Brier | Top-pick accuracy | Draw-pick rate |
|---|---|---|---|---|---|---|
| (a) Elo → xG → Poisson (predict.py) | 481 | 0.2081 | 1.0314 | 0.6208 | 48.0% | 0.0% |
| (b) Dixon-Coles, fitted (poisson_model.py) | 481 | 0.2067 | 1.0252 | 0.6151 | 46.4% | 0.0% |
| (b+) Dixon-Coles + form/H2H/rest, as main.py runs it | 481 | 0.2074 | 1.0267 | 0.6169 | 47.2% | 0.0% |
| (a+b) average of (a) with its temperature and (b): served | 481 | 0.2057 | 1.0223 | 0.6137 | 47.8% | 0.0% |
| (c) base rates (training H/D/A) | 481 | 0.2271 | 1.0865 | 0.6581 | 41.6% | 0.0% |
| (d) market, de-margined closing odds | 481 | 0.2042 | 1.0176 | 0.6115 | 48.6% | 0.0% |

## SP1 (soccer_spain_la_liga)

| Model | N | RPS | Log loss | Brier | Top-pick accuracy | Draw-pick rate |
|---|---|---|---|---|---|---|
| (a) Elo → xG → Poisson (predict.py) | 476 | 0.2029 | 0.9805 | 0.5780 | 53.6% | 0.0% |
| (b) Dixon-Coles, fitted (poisson_model.py) | 476 | 0.2029 | 0.9761 | 0.5778 | 51.9% | 0.8% |
| (b+) Dixon-Coles + form/H2H/rest, as main.py runs it | 476 | 0.2039 | 0.9783 | 0.5789 | 50.6% | 1.5% |
| (a+b) average of (a) with its temperature and (b): served | 476 | 0.2017 | 0.9744 | 0.5756 | 52.7% | 0.0% |
| (c) base rates (training H/D/A) | 476 | 0.2297 | 1.0561 | 0.6375 | 47.5% | 0.0% |
| (d) market, de-margined closing odds | 476 | 0.1951 | 0.9510 | 0.5613 | 55.3% | 0.4% |

## D1 (soccer_germany_bundesliga)

| Model | N | RPS | Log loss | Brier | Top-pick accuracy | Draw-pick rate |
|---|---|---|---|---|---|---|
| (a) Elo → xG → Poisson (predict.py) | 375 | 0.1973 | 0.9668 | 0.5736 | 55.2% | 0.0% |
| (b) Dixon-Coles, fitted (poisson_model.py) | 375 | 0.1984 | 0.9709 | 0.5755 | 54.7% | 0.5% |
| (b+) Dixon-Coles + form/H2H/rest, as main.py runs it | 375 | 0.1988 | 0.9733 | 0.5763 | 53.3% | 0.5% |
| (a+b) average of (a) with its temperature and (b): served | 375 | 0.1972 | 0.9663 | 0.5730 | 53.1% | 0.0% |
| (c) base rates (training H/D/A) | 375 | 0.2317 | 1.0641 | 0.6433 | 45.1% | 0.0% |
| (d) market, de-margined closing odds | 375 | 0.1938 | 0.9553 | 0.5652 | 56.5% | 0.0% |

## Calibration, (a+b) average of (a) with its temperature and (b): served

Each match contributes its three probabilities; "actual" is how often that outcome happened.

| Predicted bin | N | Mean predicted | Actual frequency |
|---|---|---|---|
| 0.0-0.1 | 81 | 0.077 | 0.074 |
| 0.1-0.2 | 461 | 0.160 | 0.139 |
| 0.2-0.3 | 1739 | 0.254 | 0.260 |
| 0.3-0.4 | 602 | 0.349 | 0.336 |
| 0.4-0.5 | 490 | 0.449 | 0.420 |
| 0.5-0.6 | 322 | 0.546 | 0.547 |
| 0.6-0.7 | 207 | 0.645 | 0.725 |
| 0.7-0.8 | 83 | 0.741 | 0.819 |
| 0.8-0.9 | 11 | 0.826 | 0.727 |

## Only windows where the Dixon-Coles fit converged

1332 of the 1332 matches above sit in windows whose Dixon-Coles fit converged. In the other 0 matches the (b)/(b+) forecasts are the Elo fallback, which makes them look like path (a). This table is the cleaner comparison of the fitted model itself.

| Model | N | RPS | Log loss | Brier | Top-pick accuracy | Draw-pick rate |
|---|---|---|---|---|---|---|
| (a) Elo → xG → Poisson (predict.py) | 1332 | 0.2032 | 0.9950 | 0.5922 | 52.0% | 0.0% |
| (b) Dixon-Coles, fitted (poisson_model.py) | 1332 | 0.2030 | 0.9923 | 0.5906 | 50.7% | 0.5% |
| (b+) Dixon-Coles + form/H2H/rest, as main.py runs it | 1332 | 0.2037 | 0.9944 | 0.5919 | 50.2% | 0.7% |
| (a+b) average of (a) with its temperature and (b): served | 1332 | 0.2019 | 0.9894 | 0.5886 | 51.1% | 0.0% |
| (c) base rates (training H/D/A) | 1332 | 0.2293 | 1.0693 | 0.6466 | 44.7% | 0.0% |
| (d) market, de-margined closing odds | 1332 | 0.1980 | 0.9763 | 0.5805 | 53.2% | 0.2% |

## Temperature calibration of path (a), fitted before 2026-07-01

p ∝ p^(1/T), renormalised, one parameter. T is fitted by minimising log loss on the 1009 matches before 2026-07-01 (walk-forward forecasts, so out-of-sample) and scored on the 323 matches from that date on, which played no part in the fit.

**Fitted T = 1.147** (T > 1 flattens an overconfident model).

| Held-out (a) | N | RPS | Log loss | Brier | Top-pick accuracy |
|---|---|---|---|---|---|
| T = 1 (as is) | 323 | 0.2051 | 0.9943 | 0.5929 | 50.8% |
| T = 1.147 | 323 | 0.2046 | 0.9931 | 0.5920 | 50.8% |

**Decision:** held-out log loss improves (0.9943 → 0.9931); serve with MODEL_TEMPERATURE=1.147.

### Calibration of (a) on the held-out matches

| Predicted bin | N | Predicted (T = 1) | Actual | Predicted (fitted T) | Actual |
|---|---|---|---|---|---|
| 0.0-0.1 | 35 / 20 | 0.070 | 0.029 | 0.072 | 0.050 |
| 0.1-0.2 | 142 / 108 | 0.160 | 0.169 | 0.158 | 0.130 |
| 0.2-0.3 | 394 / 437 | 0.246 | 0.284 | 0.251 | 0.277 |
| 0.3-0.4 | 97 / 112 | 0.343 | 0.289 | 0.345 | 0.277 |
| 0.4-0.5 | 115 / 131 | 0.449 | 0.391 | 0.447 | 0.412 |
| 0.5-0.6 | 87 / 86 | 0.547 | 0.483 | 0.544 | 0.558 |
| 0.6-0.7 | 58 / 54 | 0.648 | 0.672 | 0.647 | 0.685 |
| 0.7-0.8 | 32 / 19 | 0.736 | 0.781 | 0.743 | 0.842 |
| 0.8-0.9 | 9 / 2 | 0.827 | 0.778 | 0.813 | 0.500 |

### Final serving configuration against the rest, held-out matches only

| Model | N | RPS | Log loss | Brier | Top-pick accuracy |
|---|---|---|---|---|---|
| (a) Elo → Poisson, T = 1 | 323 | 0.2051 | 0.9943 | 0.5929 | 50.8% |
| **(a) + T = 1.147 (serving)** | 323 | 0.2046 | 0.9931 | 0.5920 | 50.8% |
| (b) Dixon-Coles, fitted (poisson_model.py) | 323 | 0.2025 | 0.9850 | 0.5865 | 50.8% |
| (b+) Dixon-Coles + form/H2H/rest, as main.py runs it | 323 | 0.2034 | 0.9875 | 0.5881 | 50.2% |
| (a+b) average of (a) with its temperature and (b): served | 323 | 0.2026 | 0.9860 | 0.5870 | 51.1% |
| (c) base rates (training H/D/A) | 323 | 0.2329 | 1.0746 | 0.6507 | 42.7% |
| (d) market, de-margined closing odds | 323 | 0.2016 | 0.9791 | 0.5826 | 51.7% |

## Reference: without the MIN_TEAM_MATCHES rule

| Model | N | RPS | Log loss | Brier | Top-pick accuracy | Draw-pick rate |
|---|---|---|---|---|---|---|
| (a) Elo → xG → Poisson (predict.py) | 1466 | 0.2026 | 0.9966 | 0.5934 | 51.7% | 0.0% |
| (b) Dixon-Coles, fitted (poisson_model.py) | 1466 | 0.2058 | 1.0578 | 0.6002 | 49.9% | 0.9% |
| (b+) Dixon-Coles + form/H2H/rest, as main.py runs it | 1466 | 0.2065 | 1.0601 | 0.6013 | 49.4% | 1.0% |
| (a+b) average of (a) with its temperature and (b): served | 1466 | 0.2023 | 0.9948 | 0.5924 | 50.5% | 0.2% |
| (c) base rates (training H/D/A) | 1466 | 0.2282 | 1.0698 | 0.6468 | 44.8% | 0.0% |
| (d) market, de-margined closing odds | 1466 | 0.1978 | 0.9784 | 0.5823 | 52.9% | 0.1% |
