# Deployment checklist: Railway

**Live since 2026-12-25:** Railway project `edgeai`, API at
`https://api-production-f19d49f5.up.railway.app`, services `api`, `cron`, `Postgres` (18, so `PG_MAJOR=18`), `Redis`.
Deployed from this folder with `railway up --service api` / `railway up --service cron` (no GitHub link).
Postgres has no public address, so section 4 is not done from a laptop: the cron job's first step
(`python -m src.football_data load --refresh`) loads and refreshes the history every day.
Still open: `TELEGRAM_BOT_TOKEN`, `PLATFORM_ADMIN_ORG_ID`, the backup bucket and key rotation (section 0, item 6).

The UI (the separate `UI` repo, one Dockerfile, `APP=web` or `APP=bot`) runs as two more services: `web` at
`https://web-production-5ea3dcd6.up.railway.app` and `bot` at `https://bot-production-0caa7f4a.up.railway.app`. Deploy
from that folder with `railway up -p <project id> -e production -s web` (or `-s bot`). `VITE_*` variables are baked in
at build time, so redeploy after changing one. `DASHBOARD_ORIGINS` holds both addresses and `http://localhost:5183`
(three is the maximum).

Payments: set `ADMIN_TELEGRAM_ID` (send `/id` to the bot), `PAYMENT_CARD`, `PAYMENT_CLICK_URL` and `MINI_APP_URL` on
`api`. The bot's webhook is set once, and again after a new bot token or API address:
`railway run --service api venv/bin/python scripts/telegram_webhook.py <api url>`.

Website sign-in: create a second bot in @BotFather, set `LOGIN_BOT_TOKEN` on `api`, then run once
`railway run --service api venv/bin/python scripts/telegram_login_bot.py <api url> [avatar.jpg]`. Until then
`POST /v1/auth/telegram/start` answers 503. E-mail sign-up is off unless `EMAIL_SIGNUP=true`.

Owner panel: send `/admin` to the bot from the `ADMIN_TELEGRAM_ID` account. It asks for `ADMIN_PHONE` and
`ADMIN_PASSWORD` (variables on `api`); every other account gets the ordinary welcome, and a 404 from `/v1/panel`.

What was run locally before that: the Docker image builds; the API starts in it and answers
`/healthz` and `/readyz`, hides `/docs`, refuses to boot without `DASHBOARD_ORIGINS`, and sends the
CORS header; `alembic upgrade head`, the `init_db` head check and `scripts/backup_db.py` (real
`pg_dump` 16, upload to a dead endpoint on purpose) run in it against a scratch Postgres.
Every value marked *verify* is something the code cannot tell us; check it on the first deploy.

Layout, one Railway project, four services:

| Service | What | Notes |
|---|---|---|
| `api` | `Dockerfile`, uvicorn | public domain; the only thing the UI talks to |
| `cron` | same `Dockerfile`, `python scripts/daily_job.py` | no public domain; runs once a day and exits |
| `Postgres` | Railway Postgres | one database for both |
| `Redis` | Railway Redis | API only: rate limits, plan cache, daily quota |

---

## 0. Read first

1. **Use the PRIVATE database URL in `api` and `cron`.** Reference the Postgres service's
   `DATABASE_URL` (host `postgres.railway.internal`): `${{Postgres.DATABASE_URL}}`. Do **not** use
   `DATABASE_PUBLIC_URL` (the TCP proxy): it is billed as egress, it is exposed to the internet, and it
   adds a hop to every query. The public URL is for one-off jobs from your laptop (section 4) and nothing else.
   Same for Redis: `${{Redis.REDIS_URL}}`. A bare `postgresql://` URL is fine; the code selects psycopg2.
2. **There is no `railway.toml`.** Railway deprecated config-as-code: new services cannot opt in, and
   existing files stop being read on 2027-01-01 ([IaC reference](https://docs.railway.com/infrastructure-as-code/reference)).
   The replacement (`.railway/railway.ts`) has no documented cron-schedule field, so the per-service
   settings below are entered in the dashboard. The commands are short on purpose: the logic lives in
   committed scripts (`scripts/daily_job.py`, `scripts/backup_db.py`), not in dashboard fields.
3. **Cron must never auto-restart.** Set the `cron` service's restart policy to **Never**. The default
   (on failure) would re-run a failed daily job up to ten times, re-fetching odds each time.
4. **CI is red and has been.** `.github/workflows/ci.yml` runs `alembic upgrade head` on SQLite, and the
   multitenant migration runs `CREATE EXTENSION citext`, which SQLite cannot do. Give the test job a
   `services: postgres:` block with `DATABASE_URL` pointing at it. Until then, do not enable Railway's
   "wait for CI"/auto-deploy on a plain push; deploy manually. (GitHub Actions no longer runs the pipeline.)
5. **Odds API credits.** `TOURNAMENT_AUTO_DETECT` is on by default, so Champions League / Europa League odds
   are fetched (2 credits per sport per run). `MIN_TEAM_MATCHES` hides a fixture unless both clubs have history,
   so only games between clubs of the five leagues football-data covers appear. Budget: 3 leagues x 2 = 6
   credits/day for odds plus 2 per sport for scores, roughly 180-360 of the 500 free credits a month. Serie A
   and Ligue 1 are ready but off: with them (`DEFAULT_SPORTS` on `cron`, after `football_data load`) it is
   roughly 300-700 a month, more than the free plan may allow.
6. **Rotate before you deploy.** `ODDS_API_KEY` and `GEMINI_API_KEY` are in public git history
   (DOCUMENTATION.md section 14). Use new keys; generate a new `JWT_SECRET`. The Telegram bot token is a
   new secret: never commit it.
7. **Promoted teams.** All three fixtures where the model differs from the market by more than 15 points
   involve a promoted club (14-16 matches of history). Not a deploy blocker; backtest before raising
   `MIN_TEAM_MATCHES`.
8. **Postgres major version.** `pg_dump` must be at least the server's major. The image installs 16; if your
   Railway Postgres is another major, set `PG_MAJOR` as a variable on both app services (*verify* Railway
   passes service variables to the build as build args) and redeploy.

---

## 1. Environment variables

R = required, O = optional (default is safe). Secrets are set in Railway, never in git.

### `api`

| Variable | | Value | Why / source |
|---|---|---|---|
| `DATABASE_URL` | R | `${{Postgres.DATABASE_URL}}` (private) | `src/config.py`; backend must be `postgresql` |
| `REDIS_URL` | R | `${{Redis.REDIS_URL}}` (private) | Without it login, register, Telegram login and refit fail closed (503) |
| `JWT_SECRET` | R, secret | `openssl rand -hex 32` | `src/core/security.py`: the app refuses to start without it |
| `DASHBOARD_ORIGINS` | R | comma-separated exact origins, at most 3, e.g. `https://app.example.com` | CORS. Unset in production = the app refuses to start; `*`, paths, trailing slashes and a 4th origin are refused at start |
| `TELEGRAM_BOT_TOKEN` | R for the Mini App | from @BotFather, secret | Signs the Mini App's `initData`; unset: `POST /v1/auth/telegram` answers 503 |
| `LOGIN_BOT_TOKEN` | R for website sign-in | from @BotFather, secret, a different bot | Sends the 6-digit codes; unset: nobody can sign in on the website |
| `ENVIRONMENT` | R | `production` | Anything but dev/local/test hides `/docs`, `/redoc`, `/openapi.json` |
| `PLATFORM_ADMIN_ORG_ID` | R after step 6 | UUID of your own org | Unset: `/model/refit`, `/v1/admin/debug/client-ip` and `/v1/admin/billing/grant` fail closed |
| `MODEL_PATH` | O | `blend` | Served model (default); `elo` goes back to the old formula |
| `MODEL_TEMPERATURE` | O | `1.147` | Fitted (default) |
| `BETTING_FIELDS_ENABLED` | O | `false` | Launch setting: no fair odds / edge / pick / kelly for any plan (default) |
| `FEATURES_ENABLED` | O | `false` | Only matters for `MODEL_PATH=dc` (default) |
| `CLIENT_IP_HEADER` | R | `X-Real-IP` | Required on Railway: without it the login and sign-up limits do not work |
| `TRUSTED_PROXY_HOPS` | O | `1` | **Verify in section 6** before trusting the rate limiters |
| `MIN_TEAM_MATCHES` | O | `10` | |
| `LOGIN_RATE_LIMIT`, `LOGIN_IP_RATE_LIMIT`, `REGISTER_RATE_LIMIT`, `REFIT_RATE_LIMIT` (+ `_WINDOW_SECONDS`) | O | 5 / 20 / 3 / 1 | `.env.example`; Telegram login shares the login limit (per verified Telegram id) |
| `REDIS_SOCKET_TIMEOUT`, `REDIS_CONNECT_TIMEOUT` | O | `2` | A hung Redis raises instead of blocking a worker |

Not needed by the API: `ODDS_API_KEY`, `GEMINI_API_KEY`, `BACKUP_*`, `SMOKE_*`.

### `cron`

| Variable | | Value | Why |
|---|---|---|---|
| `DATABASE_URL` | R | `${{Postgres.DATABASE_URL}}` (private) | Same database as the API |
| `ODDS_API_KEY` | R, secret | the rotated key | Odds + scores |
| `TOURNAMENT_AUTO_DETECT` | O | `false` | Section 0, item 5 |
| `AI_ADVISOR_ENABLED` | O | `false` | The advisor only touches the hidden betting fields |
| `GEMINI_API_KEY` | O, secret | leave unset | Only read when the advisor is enabled |
| `MODEL_PATH`, `MODEL_TEMPERATURE`, `FEATURES_ENABLED`, `MIN_TEAM_MATCHES` | O | same as the API | The pipeline writes the stored predictions, so these must match |
| `PREDICTION_HORIZON_DAYS` | O | `7` | `main.py` only predicts fixtures within N days |
| `BACKUP_S3_BUCKET`, `BACKUP_S3_ACCESS_KEY_ID`, `BACKUP_S3_SECRET_ACCESS_KEY` | O, secret | your bucket | **All three or the backup is skipped** (a WARNING in the log, exit 0) |
| `BACKUP_S3_ENDPOINT_URL`, `BACKUP_S3_REGION`, `BACKUP_S3_PREFIX` | O | e.g. R2/B2/Tigris endpoint; prefix defaults to `backups/` | Omit the endpoint for AWS S3 |

Not needed by the cron job: `JWT_SECRET`, `REDIS_URL`, `DASHBOARD_ORIGINS`, `TELEGRAM_BOT_TOKEN` (`main`,
`settle_cycle` and `scripts/backup_db.py` import and run without them).

### Smoke test (run from your laptop, not stored anywhere)

`SMOKE_EMAIL`, `SMOKE_PASSWORD`: an existing owner of a throwaway org. The script never registers. Give that org
a **max** subscription first (`POST /v1/admin/billing/grant`) to exercise the API-key lifecycle; on a free org the
script expects 402 for key creation and skips it.

---

## 2. Service settings (dashboard)

Both app services: **Source** = this repo, branch `main`; **Builder** = Dockerfile (the root `Dockerfile` is
detected). No build command, no root directory.

| Setting | `api` | `cron` |
|---|---|---|
| Start command | `uvicorn src.api:app --host 0.0.0.0 --port $PORT --no-proxy-headers` | `python scripts/daily_job.py` |
| Pre-deploy command (release step) | `alembic upgrade head` | none |
| Healthcheck path | `/healthz` | none |
| Cron schedule (UTC) | none | `17 6 * * *` (off the hour; runs must be at least 5 minutes apart) |
| Restart policy | On failure | **Never** |
| Public networking | generate a domain | none |
| Region | same as Postgres and Redis | same |

- `/healthz` is liveness only. `/readyz` checks Postgres and Redis, so a downstream outage would restart a
  healthy process if it were the healthcheck.
- Never `--proxy-headers` or `--forwarded-allow-ips='*'` (DOCUMENTATION.md, "Deploying on Railway"). One worker is enough for the Elo path.
- The schema is only ever changed by `alembic upgrade head` (the pre-deploy step). Nothing calls `create_all`:
  `init_db()` in `main.py` / `settle_cycle` only checks the database is at the alembic head and stops with
  `SchemaNotAtHead` otherwise, so deploy the `api` (which migrates) before the first cron run.
- The cron job runs the football-data history refresh, `main.py`, then `python -m src.settle_cycle`, then the backup. A failing step does not stop the
  next one; the run exits 1 if any failed, so Railway shows it failed. Railway skips a scheduled run if the
  previous one is still going.
- `requirements.txt` also installs `xgboost`, `soccerdata`, `scikit-learn` and test tools, which the API does not
  need; the image is bigger than it has to be. Splitting the file is optional.

---

## 3. Backups

`scripts/backup_db.py` runs as the cron job's last step: `pg_dump --format=custom` (no password on the command
line) uploaded to `s3://$BACKUP_S3_BUCKET/<prefix>/stakeproject-<UTC timestamp>.dump`. It needs the three required
variables above, or it logs `backup SKIPPED: ... not set` and moves on. There is no retention logic: set a lifecycle
rule on the bucket (e.g. delete after 30 days).

Restore into a **scratch** database first, never straight over production:

```bash
pg_restore --no-owner --clean --if-exists -d "$SCRATCH_URL" stakeproject-<timestamp>.dump
```

A backup you have never restored is a hope. Do the restore drill once after the first nightly run.

---

## 4. Load the football-data history (once)

A one-off bulk write inside one transaction, from your laptop. Use the Postgres service's **public** URL
(`DATABASE_PUBLIC_URL`; Railway's TCP proxy), shell only, never in a file, and not the private one (unreachable from
outside Railway):

```bash
export DATABASE_URL='<DATABASE_PUBLIC_URL>'
venv/bin/python -m alembic upgrade head                          # if the api has not deployed yet
venv/bin/python -m alembic current                               # expect k1a7c3d5b9f8 (head)
venv/bin/python -m src.football_data load --dry-run              # rolls back; expect "skipped (unmapped) 0"
venv/bin/python -m src.football_data load                        # E0, SP1, D1, I1, F1, seasons 2324-2627
unset DATABASE_URL
```

Local run for reference: 3,598 rows inserted, 0 updated, 0 merged into Odds API fixtures, 0 unmapped, 3,598
closing-odds rows. The CSVs come from `data/football_data/` (git-ignored); missing ones are downloaded from
football-data.co.uk (no credits). The load is idempotent; rerun with `--refresh` after each matchday.

---

## 5. Order of steps

1. Rotate `ODDS_API_KEY` and `GEMINI_API_KEY`; generate `JWT_SECRET`; create the Telegram bot with @BotFather and
   keep its token.
2. Merge the branch to `main` (it is not pushed yet) so Railway builds the Dockerfile from it.
3. **Railway project:** add `Postgres` and `Redis`. *Verify* Redis accepts `EXPIRE key 1 NX` (needs Redis 7
   semantics) and note its memory limit.
4. **`api` service:** variables from section 1, settings from section 2, generate the public domain. First deploy
   runs `alembic upgrade head` as the pre-deploy step (*verify* the first migration chain's
   `CREATE EXTENSION IF NOT EXISTS citext` succeeds with Railway's default role).
5. **Load history** (section 4). Expect about 1,280 EPL, 1,292 La Liga and 1,026 Bundesliga completed matches.
6. **Operator account.** `POST /v1/auth/register {"org_name","email","password"}`, then `GET /v1/auth/me` for the
   `org_id`; put it in `PLATFORM_ADMIN_ORG_ID`; redeploy. Register a second, throwaway org for the smoke test
   (register is limited to 3 per hour per IP).
7. **`cron` service:** variables, settings and **restart policy Never**; trigger one run from the dashboard ("Run now")
   before relying on the schedule. Check the log: pipeline ok, settle ok, `backup ok: backups/...` (or the SKIPPED
   warning), and the credits used (Odds API dashboard).
8. **Telegram:** point the bot's Mini App at the UI's URL, and add that origin to `DASHBOARD_ORIGINS`.
9. **Verify** (section 6). Then delete `/v1/admin/debug/client-ip` (`src/api/routers/admin.py`).

---

## 6. Post-deploy verification

Replace `$API` with the `api` service's public URL.

```bash
# 1. Alive (no dependencies)
curl -s $API/healthz                       # {"status":"ok"}

# 2. Ready (database and Redis)
curl -s $API/readyz                        # 200 when both are up; 503 with a per-dependency status body otherwise

# 3. Docs are hidden in production
curl -s -o /dev/null -w '%{http_code}\n' $API/docs        # 404

# 4. CORS: an allowed origin is echoed, anything else gets no header
curl -s -i -X OPTIONS $API/v1/predictions/today -H 'Origin: https://app.example.com' \
     -H 'Access-Control-Request-Method: GET' | grep -i access-control-allow-origin
curl -s -i -X OPTIONS $API/v1/predictions/today -H 'Origin: https://evil.example' \
     -H 'Access-Control-Request-Method: GET' | grep -ci access-control-allow-origin   # 0

# 5. TRUSTED_PROXY_HOPS: log in as the operator, then spoof the header
TOKEN=$(curl -s -X POST $API/v1/auth/login -H 'content-type: application/json' \
        -d '{"email":"<operator email>","password":"<password>"}' | python3 -c 'import sys,json;print(json.load(sys.stdin)["access_token"])')
curl -s -H "Authorization: Bearer $TOKEN" -H "X-Forwarded-For: 1.2.3.4" $API/v1/admin/debug/client-ip
```

Read `client_ip` in step 5: your real public address means keep `TRUSTED_PROXY_HOPS=1`; the same non-yours
address for every caller means raise it by one; `1.2.3.4` means Railway's edge does not append the caller, so stop
and find another source for the client address. **Re-verify after every change to networking** (a new domain, a CDN
or proxy in front, a Railway networking change): the rate limiters key on this address.

```bash
# 6. Smoke test (needs a prediction kicking off within 24h, so run the pipeline first)
SMOKE_EMAIL=<throwaway owner> SMOKE_PASSWORD=<password> \
  venv/bin/python scripts/smoke.py --base-url $API --origin https://app.example.com
# exit 0 = all checks passed, 1 = a check failed, 2 = credentials not set

# 7. Telegram login is wired (no bot token => 503 telegram_auth_not_configured; a forged payload => 401)
curl -s -X POST $API/v1/auth/telegram -H 'content-type: application/json' -d '{"init_data":"auth_date=1&hash=0"}'
```

Real Telegram login can only be tried from the bot's Mini App. Also check once: `GET /v1/predictions/today` as a
free, pro and max user returns no betting fields (`BETTING_FIELDS_ENABLED=false`), and that a pipeline re-run does
not change any prediction whose kickoff has passed: for an **unsettled** row `predictions.updated_at` must not be
later than `kickoff`.

---

## 7. Operating it

- Drift: every pipeline run logs `Team-name drift` WARNINGs; `python -m src.team_history` prints the report on demand.
  Fix by adding rows to `src/data/team_aliases.csv`, then rerun the football-data load.
- Refit: `POST /model/refit` rebuilds the Elo ratings (platform admin only, one call per 10 minutes).
- Manual plans: until checkout exists, grant a plan with `POST /v1/admin/billing/grant`
  `{"org_id","plan":"pro"|"max","days","reason"}` (platform operator only; the admin and reason are stored).
- Rollback: redeploy the previous build; migrations are reversible (`alembic downgrade -1`) against the public URL
  from your laptop. Two caveats: `g7c3e9d1f5b4` (Telegram) cannot be downgraded while any Telegram-only user exists
  (their e-mail and password are NULL); `f6b2d8c0e4a3` (billing) drops the billing tables, so the subscriptions are lost.
- Model changes: re-run `python -m src.backtest` before touching `MODEL_PATH`, `MODEL_TEMPERATURE` or `MIN_TEAM_MATCHES`.
