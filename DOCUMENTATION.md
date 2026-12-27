# Quantitative Football Betting Engine — Full Documentation

> **Status:** working end-to-end as of 2026-07-10 · Python 3.11 · SQLite · The Odds API v4
> **Disclaimer:** educational/research software. Betting involves risk; nothing here is financial advice.

---

## Table of contents

1. [What this project does](#1-what-this-project-does)
2. [Quick start — the exact commands](#2-quick-start--the-exact-commands)
3. [Architecture](#3-architecture)
4. [How a prediction is made](#4-how-a-prediction-is-made)
5. [Tournament auto-detection (World Cup / UCL / Euros)](#5-tournament-auto-detection)
6. [The AI advisor (Gemini)](#6-the-ai-advisor-gemini)
7. [Web API (FastAPI)](#7-web-api-fastapi)
8. [Helper scripts](#8-helper-scripts)
9. [Configuration reference](#9-configuration-reference)
10. [Database schema](#10-database-schema)
11. [Testing & CI](#11-testing--ci)
12. [Honest assessment — how to actually improve prediction accuracy](#12-honest-assessment--how-to-actually-improve-prediction-accuracy)
13. [Code health — what was broken and what remains](#13-code-health--what-was-broken-and-what-remains)
14. [Security incident log](#14-security-incident-log)

---

## 1. What this project does

The engine estimates **1X2 probabilities** (home / draw / away) for upcoming football
matches, compares them with bookmaker odds, and flags **value bets** with a
**fractional-Kelly stake** suggestion.

The chain in one sentence:

> Fetch odds & results from The Odds API → fit a **Dixon-Coles** goal model on
> completed matches → adjust expected goals with **form / H2H / rest / xG / injury**
> multipliers → de-margin the bookmaker line → report sides where the model's
> probability beats the fair implied probability by more than `EDGE_THRESHOLD` →
> optionally let a **Gemini AI advisor** confirm or veto the pick → store every
> prediction for later settlement and ROI tracking.

---

## 2. Quick start — the exact commands

### One-time setup

```bash
cd ~/Desktop/stakeProject

# Create the virtualenv (uv manages the Python 3.11 toolchain)
uv venv --python 3.11 venv

# Install dependencies
uv pip install --python venv/bin/python -r requirements.txt

# Configure secrets — copy the template and fill in your keys
cp .env.example .env        # then edit .env
```

`.env` needs at minimum:

```
ODDS_API_KEY=<your key from https://the-odds-api.com/>
GEMINI_API_KEY=<optional — omit to run pure-quant>
PREDICTION_HORIZON_DAYS=7
```

### Run the full pipeline (the main command)

```bash
venv/bin/python main.py
```

This is the single command that executes the code fully: it syncs odds
(leagues **plus any tournament currently in season**), pulls the scores of
finished matches and settles their predictions (see "Daily loop" below), fits
the model, prints the prediction/value table to the console, and saves
predictions to the DB.

From an empty database the order is: `alembic upgrade head` → `main.py`. On an
empty `matches` table `main.py` first backfills the last 3 days of results
(The Odds API's scores endpoint looks back at most 3 days; there is no bulk
historical loader yet), so the first fit is small.

**Odds API credits** (500/month on the free plan): odds cost 2 credits per sport
(`uk,eu` regions × the `h2h` market); scores cost 2 per sport (`daysFrom` is set);
`/sports` is free. The first run on an empty DB with 5 competitions in season is
about 20 credits. A re-run within 60 minutes costs 0 for odds (credit protector).
The settle step fetches scores **only for sports that have an unsettled
prediction whose match should be over by now**, so a day with nothing to settle
costs 0.

### Everything else

```bash
venv/bin/python -m uvicorn src.api:app --reload   # REST API on :8000 (frontend backend)
venv/bin/python view_predictions.py               # dashboard of saved predictions
venv/bin/python -m src.settle_cycle               # fetch last-3-days scores, then settle (cron this daily)
venv/bin/python -m src.settle_bets                # settle only, from scores already stored (no API calls)
venv/bin/python -m src.backtest --eval-from 2025-07-01  # walk-forward backtest -> reports/backtest_<date>.md (needs the football-data CSVs)
venv/bin/python -m src.football_data load --dry-run   # historical results + closing odds (football-data.co.uk, 0 credits); drop --dry-run to write
venv/bin/python -m src.team_history                # team-name drift: Odds API names with no alias row and < MIN_TEAM_MATCHES matches (main.py logs the same)
venv/bin/python -m src.accountant                 # ROI / win-rate report
venv/bin/python update_results.py                 # legacy result updater (Bet rows)
venv/bin/python -m pytest                         # test suite
```

**Team-name drift.** Every `main.py` run logs a WARNING (league and name) for each Odds API team
name that has no row in `src/data/team_aliases.csv` and fewer than `MIN_TEAM_MATCHES` completed
matches, and repeats the count in its final output. Such a team's fixtures are hidden until an alias
row is added and the history reloaded. `python -m src.team_history` prints the same report.

Daily loop: run `main.py` once a day (it fetches odds, then runs the same settle
step as `python -m src.settle_cycle`, then refits and predicts), or run
`python -m src.settle_cycle` on its own from cron when you only want settlement
(exit code 1 if the score fetch failed — stored results are still settled).
`-m src.accountant` then reports ROI. Predictions whose kickoff is more than
`SCORES_DAYS_FROM` (3) days old with no stored score cannot be settled from The
Odds API any more; the cycle logs how many, rather than skipping them silently.

---

### Backtest

`python -m src.backtest` refits on only the matches before each week (7-day windows, or `--refit monthly`),
predicts that week and scores it with RPS, log loss and Brier (`src/scoring.py`) against four things on the
same matches: the Elo→Poisson path (`predict.py`), the fitted Dixon-Coles engine (plain and with the
form/H2H/rest multipliers, which is what `main.py` stores and the API serves), the training base rates, and
the de-margined market closing odds (a benchmark; the shots model and the odds mix are not scored here). It reads the football-data CSV cache, uses
an in-memory SQLite database per window and never touches the real database. The report
(`reports/backtest_<date>.md`) also gives per-league tables, calibration, paired bootstrap intervals and how
many matches `MIN_TEAM_MATCHES` excluded. `--maxiter N` raises SLSQP's iteration cap for a diagnostic run.

### Historical data (football-data.co.uk)

`python -m src.football_data load` downloads (and caches in `data/football_data/`, git-ignored)
the EPL / La Liga / Bundesliga CSVs for seasons 2023/24–2026/27 and upserts the matches with
final scores plus market-average closing 1X2 odds (bookmaker `football-data:AvgC`). It costs no
Odds API credits. Team names are translated through `src/data/team_aliases.csv`; a name missing
from it stops the load and is listed (`--allow-unmapped` skips just those rows and reports them).
Re-running updates in place (deterministic `fd_…` ids), and a fixture the Odds API already stored
is updated, not duplicated. `--dry-run` runs everything and rolls back. Kickoff times in the CSVs
are UK local time and are stored as UTC.

---

## 3. Architecture

```
stakeProject/
├── main.py                  # CLI pipeline orchestrator (start here)
├── src/
│   ├── config.py            # ALL tunables, loaded from .env — single source of config
│   ├── logger.py            # console + rotating file log, silences noisy HTTP libs
│   ├── models.py            # SQLAlchemy ORM — single source of schema truth
│   ├── database.py          # engine factory (pre-ping, 5-min recycle), SessionLocal, get_session(), init_db() = alembic-head check
│   │
│   ├── fetch_data.py        # The Odds API: odds + scores sync, credit-protector cache
│   ├── tournaments.py       # NEW: in-season tournament detection (/v4/sports, cached)
│   ├── backfill.py          # seed matches + rebuild Elo from recent scores
│   │
│   ├── poisson_model.py     # Dixon-Coles GoalEngine (MLE fit, 6×6 score matrix)
│   ├── elo.py               # standalone in-memory Elo engine (used by backfill)
│   ├── elo_model.py         # DB-backed Elo helpers + Elo→xG cold-start bridge
│   ├── feature_engineering.py  # form / H2H / rest / midweek λ multipliers
│   ├── advanced_features.py     # xG regression-to-mean + injury penalty multipliers
│   ├── fetch_advanced.py        # FBref xG scraper (soccerdata) — opt-in, slow
│   │
│   ├── value_detector.py    # margin removal + fractional Kelly staking
│   ├── ai_advisor.py        # optional Gemini risk-manager verdict on value picks
│   │
│   ├── prediction_saver.py  # legacy save/settle helpers (Bet-table flow)
│   ├── settle_bets.py       # settle Prediction rows against final scores
│   ├── settle_cycle.py      # fetch last-3-days scores (only where needed), then settle
│   ├── outcomes.py          # canonical 1X2 codes H/D/A (+ reader for legacy home/draw/away)
│   ├── numeric.py           # py_float(): numpy scalars must not reach DB writes
│   ├── accountant.py        # win-rate / P&L report
│   ├── match_queries.py     # shared future-match SELECTs + bet-history sorting
│   ├── predict.py           # alternate pure-Elo value scan (research path)
│   ├── report.py            # BTTS / projected-score text reports
│   └── api.py               # FastAPI app for the React trading-terminal frontend
├── alembic/                 # migrations (schema history)
├── tests/                   # pytest suite (16 tests)
├── scripts/                 # dev seeding helpers
├── data/betting.db          # SQLite (gitignored)
└── DOCUMENTATION.md         # this file
```

**Data flow:**

```
The Odds API ──odds──▶ matches + odds tables ──▶ GoalEngine.fit_from_matches()
      │                                                      │
      └──scores──▶ completed matches ──▶ Elo backfill        ▼
                                              predict_match(home, away)
FBref (optional) ──xG──▶ match_advanced ──▶ λ multipliers ──▶ 6×6 score matrix
                                                              │
bookmaker line ──▶ remove_margin() ──▶ fair probs ──▶ edge ──▶ Kelly stake
                                                              │
                                            Gemini advisor (confirm / veto)
                                                              │
                                                              ▼
                                            predictions table + console table
```

---

## 4. How a prediction is made

**Which model is served.** `MODEL_PATH` (`src/predictor.py`, used by `main.py` and `/predict`)
picks it. The default, `blend`, averages the other two; `main.py` then averages that with the shots
model (`src/shots_model.py`, from the football-data files the daily job downloads) and gives the
bookmakers' pre-match odds `ODDS_WEIGHT` (0.75) of the result. `/predict` uses neither shots nor odds.
`HOW_IT_CALCULATES.md` explains it without code and lists the tests behind it. `elo` is path (a): Elo ratings →
expected goals → independent Poisson (`src/predict.py`), rescaled by one fitted temperature
(`MODEL_TEMPERATURE`, 1.147). `dc` is the Dixon-Coles engine below. When Dixon-Coles is not
fitted or does not know a team, `blend` serves `elo`. The API fits it in the background after
a start, so `/predict` answers from `elo` for the first seconds. The Elo ratings are rebuilt from **all** completed matches (oldest
first, ties by id) at the start of every `main.py` run, after every settle cycle and on
`POST /model/refit`, so they are a pure function of the stored results: rebuilding twice
gives identical ratings.

### 4.1 Dixon-Coles goal model (`src/poisson_model.py`) — the `dc` half

The core is the Dixon-Coles (1997) extension of the independent-Poisson model:

- Each team gets an **attack** and **defence** parameter, estimated jointly by
  **maximum likelihood** (SLSQP with a sum-to-zero attack constraint, iteration cap
  2000; the default of 100 stopped 8 of 51 weekly refits short).
- A global **home advantage** term is added to the home side's log-λ.
- The **ρ (rho)** parameter corrects the well-known Poisson bias on low-scoring
  results (0-0, 1-0, 0-1, 1-1) — Poisson underestimates draws. It is bounded to ±0.19
  inside the optimiser, so the stored ρ is the optimised one.

Expected goals for a fixture:

```
λ_home = exp(attack_home_team + defence_away_team + home_advantage)
λ_away = exp(attack_away_team + defence_home_team)
```

The 6×6 **score matrix** `P(home=i, away=j)` for i,j ∈ 0..5 is built from the
two Poissons with the Dixon-Coles τ adjustment, then normalised. From the
matrix: P(home win) = lower triangle, P(draw) = trace, P(away win) = upper
triangle, plus Over 2.5 and BTTS.

**Cold start:** when a team was not in the fitted data, the engine falls back
to **Elo → expected goals** (`src/elo_model.py`). When *neither* team has any
rating history at all, `main.py` refuses to recommend a bet on that match and
labels it *"edge ignored — no team history (cold start)"* — an edge computed
from an uninformative prior is noise, not value.

### 4.2 Feature multipliers (`src/feature_engineering.py`)

When enabled, small multiplicative nudges are applied to λ before building
the matrix (each typically ±a few %; combined result clamped to [0.75, 1.25]):

| Feature | Signal | Default weight |
|---|---|---|
| **Form** | points-per-game over last `FORM_WINDOW` vs ~1.5 baseline | `FORM_WEIGHT=0.08` |
| **H2H** | win balance in last 5 meetings (geometric-mean normalised) | `H2H_WEIGHT=0.06` |
| **Rest** | last match < `REST_SHORT_DAYS` days ago | ×`0.97` |
| **Midweek** | Tue–Thu UTC kickoff (congestion proxy) | ×`0.99` |
| **xG regression** | scoring above/below xG over `XG_WINDOW` games regresses to mean | `XG_WEIGHT` |
| **Injuries** | compounding penalty per key player out/suspended | `INJURY_WEIGHT^n` |

xG and injuries only activate when `match_advanced` / `player_injuries` tables
have data (xG requires the opt-in FBref sync).

### 4.3 Value detection & staking (`src/value_detector.py`)

1. **Margin removal** — bookmaker 1X2 implied probabilities sum to >1
   (the overround). We subtract a constant `c` from each implied probability
   such that `Σ max(pᵢ − c, 0) = 1` (additive de-margining, solved by binary
   search) — this yields the **fair** implied probabilities.
2. **Edge** — `edge_side = model_prob − fair_prob`. A side is a value
   candidate when `edge > EDGE_THRESHOLD` (default 5%).
3. **Stake** — fractional Kelly (`KELLY_FRACTION=0.25` of full Kelly),
   computed from the **model's own probability** and the *actual market odds*
   you would bet at: `f = kelly_fraction × (b·p − q)/b` with `b = odds − 1`.

### 4.4 Persistence

Every displayed match gets exactly **one live `Prediction` row** (the
unsettled row for that match is updated in place on re-runs, so re-running
`main.py` never duplicates). **Predictions are frozen at kickoff:** `main.py` neither
inserts nor updates a prediction once the match's kickoff has passed, even if a long
run crosses it (`_has_kicked_off`). `predictions.updated_at` is the time of the last write to
the row, so a change after `kickoff` is auditable (rows that predate the `d4e8f1a2b3c5`
migration carry their `created_at`). `src/settle_bets.py` later compares the
recommendation with the final score and writes win/loss + profit.

**Outcome codes.** `predictions.recommended_selection`, `predictions.actual_outcome`
and `bets.selection` are stored as `H` / `D` / `A` (`src/outcomes.py`). Older
writers used `home` / `draw` / `away`; the API reads both, every writer now emits
`H`/`D`/`A`, and the `a7c3d9e1b2f4` Alembic data migration rewrites existing rows
(run `alembic upgrade head`).

---

## 5. Tournament auto-detection

**The feature:** when a major tournament is in season — **FIFA World Cup,
UEFA Euro, Champions League, Europa League, Copa América** — its matches
automatically join the odds sync, predictions, and API output. During July
2026, for example, the console shows FIFA World Cup fixtures alongside (empty
off-season) domestic leagues with zero configuration.

**How it works** (`src/tournaments.py`):

1. The Odds API's `GET /v4/sports` endpoint lists every competition with an
   `active` flag reflecting real season state. This endpoint is **free** — it
   does not consume request quota.
2. The result is cached in `data/sports_cache.json` for
   `SPORTS_CACHE_TTL_HOURS` (default 12 h).
3. `resolve_sport_keys()` = `DEFAULT_SPORTS` ∪ (candidate tournaments marked
   active). This resolved list drives `run_update_cycle()`,
   `fetch_historical_scores()` and `run_backfill()` — one code path, no
   special-casing per tournament.
4. The frontend can render competition tabs via `GET /tournaments/active`.

Configuration:

```
TOURNAMENT_AUTO_DETECT=true          # master switch
TOURNAMENT_SPORT_KEYS=soccer_fifa_world_cup,soccer_uefa_european_championship,soccer_uefa_champs_league,soccer_uefa_europa_league,soccer_conmebol_copa_america
SPORTS_CACHE_TTL_HOURS=12
```

Add any Odds-API soccer key to the candidate list (e.g.
`soccer_conmebol_copa_libertadores`) and it will light up automatically when
in season.

> **Accuracy caveat:** tournament matches involve national teams the club
> model has never seen. Until international results are backfilled, those
> matches show honest probabilities from an uninformative prior and are
> excluded from bet recommendations (see §4.1 cold start).

---

## 6. The AI advisor (Gemini)

`src/ai_advisor.py` sends the model probabilities, derived markets (BTTS,
away-win combos from the score matrix) and the bookmaker line to Gemini
(`GEMINI_MODEL`, default `gemini-3.1-pro-preview`) acting as a
*risk manager*. It answers with strict JSON: `Bet`/`Skip`, a reasoning
sentence, and a side.

Design rules (enforced in `main.py`):

- The advisor is only consulted for **quant value candidates** — it can
  **veto** a pick or switch the side, but can never invent a bet the model
  didn't find. This caps API cost at (number of value candidates) calls.
- **Fail-open:** if the Gemini API errors (quota, network), the quant pick
  stands, annotated *"AI unavailable — quant only"*.
- **Circuit breaker:** two consecutive API failures disable the advisor for
  the rest of the run.
- No `GEMINI_API_KEY` (or `AI_ADVISOR_ENABLED=false`) → clean pure-quant mode.

---

## 7. Web API (FastAPI)

Start: `ENVIRONMENT=development venv/bin/python -m uvicorn src.api:app --reload` →
docs at `http://127.0.0.1:8000/docs`. The docs (`/docs`, `/redoc`,
`/openapi.json`) are served **only** when `ENVIRONMENT` is `development`, `dev`,
`local` or `test`; unset, `prod`, or any other value hides them.

| Method | Path | Purpose |
|---|---|---|
| GET | `/healthz` | liveness probe (process is up; checks nothing else) |
| GET | `/readyz` | readiness probe (DB + Redis reachable; 503 otherwise) |
| GET | `/tournaments/active` | in-season tournaments (for frontend tabs) |
| GET | `/upcoming?horizon_days=7` | future fixtures incl. `sport_key`; each row says whether its league is `locked` for you |
| GET | `/history?sort_dir=desc&settled_only=true&limit=100&offset=0` | predictions, paginated, newest kickoff first; `limit` 1–500, `offset` ≥ 0; `next_offset` in the response |
| POST | `/predict` `{home_team, away_team, kickoff?}` | on-demand Dixon-Coles prediction, full score matrix (pro plan) |
| POST | `/model/refit` | re-fit the engine without restarting (platform operator only) |
| GET | `/v1/predictions/today`, `/v1/predictions/{id}` | the next 24h of predictions / one prediction (402 if its league is locked for you) |
| GET | `/v1/auth/me` | profile + `plan`, `ends_at`, `entitlements`, `free_league`, `free_league_changeable_at`, `needs_league_choice`, `available_leagues` (`{key, display_name}`) |
| PUT | `/v1/me/free-league` `{league}` | choose the league of a "one league" plan (no plan is sold this way now) |
| GET | `/v1/matches/{id}/info` | squads, scorers and each side's last five matches (ESPN's public feed, cached in Redis; `null` when it has nothing; 402 on a locked match) |
| GET | `/v1/me/referral` | the caller's invite link (`null` without a paid monthly plan or Max), friends who joined and who paid. On a friend's first purchase both get 7 days (`src/billing/referrals.py`) |
| GET | `/v1/billing/plans` | public catalog: entitlements + prices (integer tiyin and a display string) |
| GET | `/v1/billing/subscription` | your org's current plan, when it ends, and its history |
| POST | `/v1/admin/billing/grant` `{org_id, plan, days, reason}` | give an org a plan by hand (platform operator only) |
| GET | `/v1/admin/debug/client-ip` | what the rate limiters key on for this request (platform operator only; delete once verified) |

`/history` has no `sort_by`: it is always ordered by kickoff, then id, so pages
never repeat or skip rows. Sending `sort_by` returns **422** (ordering by profit
or result would leak a hidden order). Every plan gets the score, the actual
result (`H`/`D`/`A`), the model's predicted outcome, its probability and
`prediction_correct`; `was_win` and `profit` (max's `settlement` block) are
betting fields, only served when `BETTING_FIELDS_ENABLED` is on.
`/health` was removed — use `/healthz`.

### Telegram login

`POST /v1/auth/telegram {init_data}` signs a Telegram Mini App user in with the
`initData` string Telegram gives the page. It is verified with HMAC-SHA256, keyed from
`TELEGRAM_BOT_TOKEN` (`HMAC("WebAppData", token)`), compared in constant time; unset
token → **503** `telegram_auth_not_configured`. A payload is accepted for **1 hour** after
`auth_date` (**401** `telegram_auth_expired`) and up to 5 minutes ahead of the server
clock; anything else wrong is **401** `invalid_telegram_data`. There is no single-use
record, so resending a payload inside the hour is fine: the app exchanges it once for a
token pair and then uses `/refresh`.

The first login creates a user with **no e-mail and no password**, a personal free
organization, and an `identities` row; only the Telegram id, first name and language code
are stored. Later logins find the same user. Such an account cannot use `/login`.
Rate limit: the login ceiling per IP, and the login limit per *verified* Telegram id
(counted only after the signature passes, so forged payloads cannot spend someone's
allowance).

### Plans, entitlements and locked leagues

Plans are `free`, `pro` and `max` (`max` was `premium`). **What a plan includes is the
`ENTITLEMENTS` table in `src/config.py`**; code gates on its keys (`leagues`,
`requests_per_day`, `delay_hours`, `deep_stats`, `betting_fields`, `ai_preview`,
`api_keys`, `early_hours`), never on a plan name. `early_hours` is stored and returned by
`/me` but **not enforced yet** (and `ai_preview` has no data yet), so neither is in the
public catalog.

| | free | pro | max |
|---|---|---|---|
| leagues | a sample: 4 matches per 48 hours | EPL, La Liga, Bundesliga | all |
| requests / day | 100 | 10 000 | 100 000 |
| deep stats (`model_version`, `settlement`) | – | – | yes |
| betting fields (behind `BETTING_FIELDS_ENABLED`) | – | yes | yes |
| create API keys | – | – | yes |
| price (UZS) | 0 | 67 000 / week, 200 000 / month | 150 000 / week, 500 000 / month |

**An org's plan is computed, never stored**: the highest plan among its `subscriptions`
rows with `starts_at <= now < ends_at`, else free (there is no expiry job; the old
`organizations.plan` columns are deprecated and read by nothing). Every way of getting
a plan goes through `grant_subscription` (`src/billing/plans.py`):

- the same plan **stacks** (a second week starts when the first ends);
- a **downgrade never shortens** access (buying pro during max starts pro after max);
- **pro → max** with pro time left ends the pro rows and turns their unused value into
  whole extra max days (rounded down; priced from the orders involved, or the catalog's
  monthly price for manual grants) in a separate `upgrade_credit` row — monthly pro with
  20 of 30 days left buys max for 30 days + 8;
- stacking a higher plan pushes already-queued lower-plan rows back, so paid time is kept.

Money is an integer in the currency's minor unit (UZS: tiyin, 1 UZS = 100 tiyin); an
order copies the price at creation, so a catalog change never alters it. The `orders` and
`payments` tables are ready for checkout and webhooks, which do not exist yet; until they
do, an operator grants plans with `POST /v1/admin/billing/grant` (the admin's id and the
reason are stored on the subscription and logged).

**Who sees what.** `ENTITLEMENTS[plan]["leagues"]` in `src/config.py` decides:

- free is `"sample"`: the first `FREE_MATCHES` (4) EPL / La Liga / Bundesliga matches of each
  fixed 48-hour window (`src/billing/sample.py`), the same for everyone. A window opens when
  it starts; past samples stay open with their results. Signed-out visitors get only the
  finished ones. The apps' texts say "4": change them together.
- pro is a tuple of league keys, max is `"all"`.

Any other match is a **locked row**: teams, kickoff and league only. Every prediction field,
the score, the result and `prediction_correct` are `null`, `locked` is `true` and
`required_plan` names the cheapest plan that opens it. `/v1/matches/history` leaves locked rows
out; a user's own pick keeps its result. A direct `GET /v1/predictions/{id}` of a locked row is
**402**, and so is `POST /predict` for a club outside the plan's leagues. The aggregate
`/v1/matches/stats` stays public. (`"one"`, a league the user picks, still works as an
entitlement but no plan uses it.)

**List endpoints** (`/v1/predictions/today`, `/history`, `/upcoming`) return
`{items, needs_league_choice, next_offset}`; `next_offset` is `null` on the last page.
The free tier's old 24-hour probability delay is gone (`delay_hours` is 0 everywhere; the
mechanism remains as an entitlement).

**Unusable predictions.** A prediction whose probabilities are NaN/inf (a diverged fit)
is never stored: `main.py` logs it, skips the match and removes the stale unsettled row it
finds. If such a row exists anyway, every tier gets `probabilities`, `predicted_outcome`,
`predicted_probability` and `prediction_correct` as `null` and
`unavailable_reason: "invalid_probabilities"` (`null` for a normal row); the real score and
`result` are still served.

**Betting fields are off at launch.** With `BETTING_FIELDS_ENABLED` unset/`false`
no plan receives `fair_probabilities`, `edge_percent`, `recommended_selection`,
`kelly_stake_percent` or (max's `settlement`) `was_win` / `profit` (the model math is unchanged; they are simply not served).
Set it to `true` to give pro and max those fields again; free never gets them.

The GoalEngine is fitted **once at startup** (lifespan hook) and shared across
requests; `/model/refit` refreshes it after new data lands (it fits a fresh engine and
swaps it in only on success: a failed refit returns **503** "Model refit failed" and the
previous model keeps serving; no data to fit on is still **422**). If the startup fit
fails for any reason the server still boots: the error is logged, `/predict`
returns 503 "model not ready", and everything that serves stored predictions
(`/upcoming`, `/history`, `/v1/predictions/*`) keeps working. CORS allows only the
origins listed in `DASHBOARD_ORIGINS` (comma-separated, exact `scheme://host[:port]`, at
most 3, never `*`); a bad list — or none, outside development — stops the API at start.

### Deploying on Railway

The step-by-step checklist (services, variables, backups, verification) is `DEPLOY.md`;
the image is the root `Dockerfile`, shared by the API and the daily cron service
(`python scripts/daily_job.py`: `main.py`, then `python -m src.settle_cycle`, then a
`pg_dump` backup to S3-compatible storage, skipped with a warning when `BACKUP_S3_*` is
unset). API and cron use Railway's **private** database URL.

API start command (Railway injects `$PORT`):

```
uvicorn src.api:app --host 0.0.0.0 --port $PORT --no-proxy-headers
```

Run `alembic upgrade head` as the pre-deploy step; the app does not migrate (and no
code path calls `create_all`). Set `ENVIRONMENT=production` explicitly (it is also the
default), `JWT_SECRET`, `DASHBOARD_ORIGINS`, `REDIS_URL`, `TELEGRAM_BOT_TOKEN` and
`PLATFORM_ADMIN_ORG_ID`.

**Why `--no-proxy-headers`.** Behind a proxy, `request.client` is the proxy's
address, so the login/register limiters would share ONE bucket for every user.
uvicorn's `--proxy-headers --forwarded-allow-ips='*'` is not the fix: with `*` it
takes the **leftmost** `X-Forwarded-For` entry, which the client controls, so
anyone could rotate it to dodge the limits. Instead `client_ip()` reads
`X-Forwarded-For` itself and takes the entry `TRUSTED_PROXY_HOPS` from the
**right** (each trusted proxy appends the address it saw). With
`--no-proxy-headers`, uvicorn also stops rewriting the request scheme from
`X-Forwarded-Proto`. Nothing in this API builds an absolute URL from the request
today; anything that ever does (an OAuth `redirect_uri`, an emailed link) must use
a configured public URL, never `request.url`.

**On Railway set `CLIENT_IP_HEADER=X-Real-IP`.** Its internal proxy address changes per
request and `X-Forwarded-For` did not give a stable caller (checked 2026-12-25: failed
logins were never limited). The header is read instead of `X-Forwarded-For`.

**Elsewhere, verify `TRUSTED_PROXY_HOPS` after the first deploy** (default `1`). As the platform operator, send a spoofed header:

```
curl -s -H "Authorization: Bearer $OPERATOR_ACCESS_TOKEN" \
     -H "X-Forwarded-For: 1.2.3.4" \
     https://<your-api-domain>/v1/admin/debug/client-ip
```

Read `client_ip` in the response:

- **Your real public address:** correct, keep the value.
- **An address that is not yours and would be the same for any caller** (a
  platform or CDN edge): one more proxy appends after yours. Raise
  `TRUSTED_PROXY_HOPS` by one and call again.
- **`1.2.3.4`, the value you spoofed:** nothing was appended after it, so the
  platform does not record the caller in `X-Forwarded-For`. Stop: there is no
  trustworthy entry to read, and the limiters need a different source of the
  client address.

`x_forwarded_for_hops` is how many entries arrived. Once the value is verified,
delete the `GET /debug/client-ip` route from `src/api/routers/admin.py` (the file stays: it also holds `POST /billing/grant`).

---

## 8. Helper scripts

| Command | What it does |
|---|---|
| `venv/bin/python view_predictions.py` | dashboard: recent predictions, bet status, 1/7/30-day P&L |
| `venv/bin/python -m src.settle_cycle` | fetches the last days' scores (only for sports with a pending prediction), then settles — the daily cron command |
| `venv/bin/python -m src.settle_bets` | settles unsettled predictions against stored scores (no API calls; skips no-bet rows) |
| `venv/bin/python -m src.accountant` | totals: settled bets, win rate, profit |
| `venv/bin/python update_results.py` | legacy settler for the `bets` table flow |
| `venv/bin/python scripts/seed_dev.py` | seed a dev database |

---

## 9. Configuration reference

All settings live in `.env` (see `.env.example`). Key groups:

| Variable | Default | Meaning |
|---|---|---|
| `ODDS_API_KEY` | — | **required** for live fetches |
| `GEMINI_API_KEY` | — | optional; enables AI advisor |
| `TELEGRAM_BOT_TOKEN` | — | the Mini App bot's token; signs `initData` for `POST /v1/auth/telegram` (unset: that endpoint is 503) |
| `AI_ADVISOR_ENABLED` | `true` | master switch for the advisor |
| `GEMINI_MODEL` | `gemini-3.1-pro-preview` | advisor model id |
| `DEFAULT_SPORTS` | EPL, La Liga, Bundesliga | always-on competitions |
| `TOURNAMENT_AUTO_DETECT` | `true` | add in-season tournaments automatically |
| `TOURNAMENT_SPORT_KEYS` | WC, Euro, UCL, UEL, Copa América | candidate tournaments |
| `SPORTS_CACHE_TTL_HOURS` | `12` | /sports detection cache |
| `PREDICTION_HORIZON_DAYS` | unset | only show kickoffs within N days |
| `EDGE_THRESHOLD` | `0.05` | min edge to flag value |
| `MIN_TEAM_MATCHES` | `10` | completed matches a team needs before a forecast is published; `main.py` stores none (and removes a stale unsettled one) for a fixture with a team below it, and logs the teams; the backtest excludes the same matches |
| `BETTING_FIELDS_ENABLED` | `false` | serve fair odds / edge % / recommended selection / kelly % to pro and max |
| `KELLY_FRACTION` | `0.25` | fraction of full Kelly |
| `SHOW_ONLY_VALUE_BETS` | `false` | compact value-only console view |
| `MODEL_PATH` | `blend` | served model: `blend` (both, plus shots and odds in the daily job), `elo` (Elo → Poisson) or `dc` (Dixon-Coles) |
| `ODDS_WEIGHT` | `0.75` | share of bookmaker odds in the stored `blend` predictions; `0` = our own models only |
| `MODEL_TEMPERATURE` | `1.147` | elo path: p ∝ p^(1/T); fitted pre-2026-07-01, improved held-out log loss; 1.0 = off |
| `FEATURES_ENABLED` | `false` | form/H2H/rest/xG/injury multipliers (dc path only; scored worse in the backtest) |
| `FORM_WINDOW` / `FORM_WEIGHT` / `H2H_WEIGHT` | 10 / 0.08 / 0.06 | feature strengths |
| `REST_SHORT_DAYS` / `REST_FATIGUE_FACTOR` | 3 / 0.97 | fatigue rule |
| `MIDWEEK_FATIGUE_FACTOR` | 0.99 | Tue–Thu congestion proxy |
| `XG_SYNC_ENABLED` | `false` | opt-in FBref xG scrape (slow) |
| `XG_WEIGHT` / `XG_WINDOW` / `INJURY_WEIGHT` | 1.05 / 5 / 0.95 | advanced multipliers |
| `SCORES_DAYS_FROM` | `3` | scores look-back (API max 3) |
| `ENVIRONMENT` | `production` | `/docs`, `/redoc`, `/openapi.json` are served only for `development`, `dev`, `local`, `test`; anything else (including unset) hides them |
| `TRUSTED_PROXY_HOPS` | `1` | proxies that append to `X-Forwarded-For`; the client is that many entries from the right. `0` ignores the header. Verify on deploy (see §7) |
| `REDIS_SOCKET_TIMEOUT` / `REDIS_CONNECT_TIMEOUT` | 2 / 2 (seconds) | a hung Redis raises instead of blocking a worker |
| `LOG_LEVEL` / `LOG_DIR` / `LOG_FILE` | INFO / data/logs / betting_engine.log | logging |
| `DATABASE_URL` | `sqlite:///data/betting.db` | SQLite only |

**Odds-fetch credit protector:** odds per sport are cached in the DB for
60 minutes — re-running `main.py` within the hour costs zero API credits.

---

## 10. Database schema

ORM models in `src/models.py`; Alembic migrations in `alembic/versions/`.

| Table | Purpose |
|---|---|
| `matches` | fixtures & results; `sport_key` ties a match to its competition |
| `odds` | one row per (match, bookmaker), updated in place with latest 1X2 line |
| `teams` | team registry + legacy `current_elo` |
| `team_ratings` | Elo + fitted attack/defence strengths |
| `predictions` | one live row per match (`created_at`, `updated_at`): model probs, market snapshot, fair probs, edges, recommendation, stake, settlement outcome |
| `bets` | optional actual-bet tracking (legacy flow via `prediction_saver`) |
| `match_advanced` | per-match xG (FBref) |
| `team_stats` | rolling aggregates cache |
| `player_injuries` | manual injury/suspension registry feeding the injury penalty |

| `organizations`, `users`, `api_keys`, `refresh_tokens` | tenants and their logins; `users.email` and `password_hash` are NULL for a Telegram-only user |
| `identities` | external logins: `(provider, provider_subject)` → user (Telegram id, first name, language) |
| `plan_prices`, `orders`, `payments`, `subscriptions` | billing: the plan an org is on is computed from `subscriptions` |

Fresh install: `venv/bin/python -m alembic upgrade head`. Alembic is the only thing that
creates or changes the schema: `init_db()` (called by `main.py`, `settle_cycle` and the
fetch scripts) only **checks** that the database is at the alembic head and raises
`SchemaNotAtHead` with the current and expected revision otherwise.

---

## 11. Testing & CI

```bash
venv/bin/python -m pytest          # 16 tests, all passing
venv/bin/python -m flake8 --max-line-length=120 src/ main.py
```

Covered: Dixon-Coles matrix properties & τ adjustment, home advantage,
cold-start fallback, Elo updates, margin removal & Kelly, future-match
selection, form/H2H features. GitHub Actions runs migrations + black +
flake8 + pytest.

**Gap (be aware):** there are no tests for `fetch_data` parsing, the
tournament detector, `main.py` orchestration, or the API endpoints. These are
the highest-value next tests to write.

---

## 12. Honest assessment — how to actually improve prediction accuracy

My frank opinion, ordered by expected impact:

### 12.1 The #1 problem is data, not the model *(critical)*

The database currently holds **7 completed matches** while the Dixon-Coles
fit estimates ~118 parameters for 58 teams. That is mathematically hopeless —
the MLE is fitting noise, and in practice most predictions route through the
Elo fallback, which itself has almost no history to learn from. **No model
tweak matters until this is fixed.** The Odds API scores endpoint only looks
back 3 days, so it can never build a season of history.

**Fix (a weekend of work, transformative):** import full historical results —
[football-data.co.uk](https://www.football-data.co.uk/) ships free CSVs with
10+ seasons of every major league *including closing odds* (which also gives
you a backtesting dataset for free). One import script + team-name mapping
table. For national teams, Kaggle's international-results dataset covers
every fixture since 1872. Target ≥2 seasons (~1,500 matches for 3 leagues)
before trusting any fit.

### 12.2 You cannot know your accuracy without backtesting *(critical)*

There is no way today to answer "is the model any good?" Build a walk-forward
backtest: for each past matchweek, fit on everything before it, predict it,
record (a) **Brier score / log-loss** vs. the bookmaker's de-margined
probabilities as the benchmark, and (b) **simulated Kelly P&L at closing
odds**. If the model doesn't beat the de-margined market benchmark, the edge
threshold is just measuring bookmaker margin, not skill. This is the honest
scoreboard every other improvement gets judged against.

### 12.3 Time-decay the fit *(easy win)*

Dixon-Coles' own paper weights matches by `exp(−ξ·days_ago)`. Right now a
match from two years ago counts as much as last week's. Add the ξ weight to
the log-likelihood (~5 lines) and tune ξ on the backtest (typical ξ ≈
0.0018–0.0065/day). Teams change; the model should forget.

### 12.4 Blend with the market instead of fighting it *(done: `ODDS_WEIGHT`)*

The closing line is the strongest publicly available predictor. Shrink model
probabilities toward the de-margined market: `p = α·p_model + (1−α)·p_market`
with α tuned by backtest (usually 0.2–0.4 for a young model). This slashes
false "value" flags caused by model error — most of your current +14% "edges"
are the model being wrong, not the market.

### 12.5 Promote xG from a nudge to the signal *(medium effort)*

Goals are ~0.3-goals-per-match noise around xG. Fitting attack/defence on
**xG instead of goals** (once the FBref sync has data) roughly doubles the
effective information per match. Today xG is only a ±5% multiplier; used as
the fit target it's a different class of model.

### 12.6 Calibrate national-team ratings before the next tournament

The cold-start guard now (correctly) refuses to bet on World Cup matches.
To actually predict them: import international history (§12.1), maintain a
separate Elo (or use public Elo ratings as priors), and fit a
tournament-specific home-advantage term (hosts vs. neutral venues behave
differently).

### 12.7 Kill the remaining leakage risks in features

`compute_team_form` filters on `status='completed'` — make sure score updates
land *before* predictions in every code path (they do in `main.py`'s current
order, but nothing enforces it). When backtesting, always pass
`before=kickoff` (the plumbing exists and is correct — keep it that way).

### 12.8 Diversify markets only after 1X2 is calibrated

BTTS/over-under code paths exist, but selling more markets from a mis-calibrated
matrix multiplies losses. Order of operations: data → backtest → calibration
→ then extra markets.

**What I would *not* spend time on yet:** deep learning, player-level models,
more bookmakers, live betting. The marginal value is tiny compared with
§12.1–12.4, and each adds large complexity.

---

## 13. Code health — what was broken and what remains

### 13.1 Fixed in this pass (2026-07-10)

**Crash bugs (the pipeline could not run end-to-end before):**

| # | Bug | Fix |
|---|---|---|
| 1 | `main.py` read `result["odds_added"]` — key doesn't exist → **KeyError** on every run | use real summary keys |
| 2 | `update_results.py` / `view_predictions.py` imported non-existent `src.database.get_session` → **ImportError** | added `get_session()` context manager |
| 3 | `settle_bets.py` referenced `market_odds` before assignment on **every losing bet** → NameError | compute odds before the branch; skip no-bet predictions |
| 4 | `ai_advisor.py` **raised at import time** without `GEMINI_API_KEY`, killing pure-quant runs | lazy client init + `advisor_enabled()` |
| 5 | `fetch_advanced.py` used `session.merge` with autoincrement PK → **IntegrityError** on every re-sync | proper select-then-update upsert |
| 6 | `prediction_saver.get_todays_predictions` used `date.replace(day=day+1)` → **ValueError** on month-end | `timedelta(days=1)` |
| 7 | `tests/test_poisson.py` targeted the pre-rewrite API → ImportError | rewritten for Dixon-Coles |
| 8 | No venv existed; `requirements.txt` missing `scipy` and `google-genai` | env rebuilt with uv; requirements fixed |

**Correctness / robustness:**

- Kelly stake was computed from *raw* implied + *fair* edge — systematically
  over-staking by the margin share; now staked from the model probability.
- `remove_margin` binary search had a wrong upper bound for skewed books.
- Re-running `main.py` created duplicate `Prediction` rows forever; now one
  live row per match, updated in place.
- Odds sync ran inside an open read session (SQLite lock hazard); reordered.
- AI advisor was called for **every** match (cost/quota) and dumped raw JSON
  into the console; now value-candidates-only + fail-open + circuit breaker.
- Cold-start matches produced fake +15–25% "edges" and would have recommended
  bets; now suppressed with an explicit note.
- Elo was written to `team_ratings` but read from `teams.current_elo` (two
  disconnected stores); reads now prefer `team_ratings` with legacy fallback.
- FBref xG scrape (slow, ban-prone, 5–12 s sleeps) ran on **every** pipeline
  start; now opt-in via `XG_SYNC_ENABLED`.
- `httpx`/`google_genai` INFO spam silenced; stray junk files removed
  (`main.py.backup`, `update_results.py.save`, a mis-named module copy,
  `sqlite:/:memory:` artifact, `error.log`).

### 13.2 Known remaining issues (ranked)

1. **Datetime storage is mixed naive/aware UTC.** SQLite stores whatever
   string SQLAlchemy binds; comparisons work today because UTC prefixes sort
   correctly, but it's fragile. Normalize to naive UTC at every write
   boundary and add a regression test.
2. **Two settlement flows.** `predictions` (settle_bets) vs `bets`
   (prediction_saver/update_results) — plus mixed side encodings
   (`H/D/A` vs `home/draw/away`). Pick the `predictions` flow, standardize on
   `H/D/A`, delete the rest.
3. **`src/elo.py` vs `src/elo_model.py`** duplicate Elo math with different
   home-advantage handling. Merge into one module.
4. ~~**Alembic vs `init_db()` drift.**~~ Fixed: `init_db` no longer creates tables;
   it checks the alembic head (run `alembic upgrade head` first).
5. **Thin test coverage** on I/O paths (fetchers, tournament detector, API).
6. **`predict.py` / `report.py`** research paths partially overlap the main
   pipeline; fine as scratchpads, but don't let them diverge further.
7. **`GEMINI_MODEL` default** points at a preview model that will eventually
   disappear; pin a stable model when one fits the budget.

---

## 14. Security incident log

**2026-07-10 — API keys exposed in public git history.** `.env` (with live
`ODDS_API_KEY` and `GEMINI_API_KEY`) was tracked from the first commits and
pushed to the public GitHub repo. Response: file untracked and pushed
(`fad8a88`), `.gitignore` verified. **Both keys must be treated as
compromised and rotated** at the-odds-api.com and Google AI Studio — history
still contains them (rewriting history was declined in favour of rotation;
that is fine *once rotation actually happens*). Never commit `.env`; use
`.env.example` as the template.

---

*Documentation generated 2026-07-10. Keep this file updated as the single
source of truth alongside code changes; the README stays a short landing page.*
