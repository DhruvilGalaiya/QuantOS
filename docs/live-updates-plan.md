# QuantOS: on-time price updates through the day (plan)

Goal: the public site shows fresh Indian prices every ~2 hours while NSE is open, a full update after the
close, and US prices twice a day, on time and for free. Status: **A, B and C live (11 Dec). Left: confirm the first on-time trading day, Fri 11 Dec (A5 in-hours run). D optional.** Tick steps off here.

## Why this design (decided 10 Dec 2026)

- GitHub's own scheduler starts runs late (1-2 h is normal for this repo, once 8 h) and sometimes skips them.
  A run started by request ("Run workflow" / the API) starts within seconds.
- So: **GitHub Actions still does all the work** (fetch, models, build, deploy, as today), and a free
  **Cloudflare Worker** with a timer starts the runs on time. The schedule lives in code in this repo.
- Free: public-repo Actions minutes are unlimited; Cloudflare Workers free plan (100k requests a day, timer
  triggers included); Upstox and Yahoo as today.
- Safety net: two GitHub cron runs stay. If Cloudflare or the token ever fails, the data still updates once
  a day (late), exactly like now.
- During market hours **only prices** update (ticker strip, home page pill, Today header). Regimes, GARCH, risk
  and the brief stay on the last full close: models on a half-finished day would mislead.

## The schedule (Mon-Fri)

India (IST; NSE holidays are skipped by the job itself):

| When  | Run          | What |
|-------|--------------|------|
| 09:16 | india-prices | opening prices |
| 11:15 | india-prices | prices |
| 13:15 | india-prices | prices |
| 15:15 | india-prices | prices + option-chain snapshot (volatility surfaces; replaces the 14:45 run) |
| 15:50 | india-close  | full update: day's candles, regime models, analytics, brief |
| 18:00 | backup       | only if the 15:50 run did not succeed |
| 07:00 next day | catch-up (GitHub cron, also the US backup) | fills anything still missing |

Backup at 18:00, not midnight: Upstox serves *today's* candle only until midnight. A run after midnight finds
nothing until Upstox publishes it overnight (this is why data was once stuck on 8 Dec). 18:00 works; 07:00 is the
second net.

US (New York time, so it follows US daylight saving automatically):

| New York | IST (Nov-Mar / Mar-Nov) | Run       | What |
|----------|-------------------------|-----------|------|
| 10:30    | 21:00 / 20:00           | us-prices | prices one hour after the open |
| 16:15    | 02:45 / 01:45           | us-close  | closing prices and US analytics |
| backup   | 07:00 IST               | catch-up  | GitHub cron, runs every day anyway |

More often later = edit one table in the Worker (Section D).

---

## Section A: price updates inside GitHub Actions (code; testable with "Run workflow")

- [x] A1. `prices` job: Upstox LTP (`fetch_live_quotes`, already in `data/daily.py`) for NIFTY 50, NIFTY BANK, SENSEX,
      India VIX and the sector indices -> `data/live/india.json` with the time. Exits quietly outside a
      trading session.
- [x] A2. US prices mode: refresh closes only (no fundamentals); today's partial bar is replaced at the close run.
- [x] A3. Site: ticker strip, home pill and Today header use the live price when it is newer than the last close;
      the label reads "Live at 11:15 IST" in market hours and "Close of Wed 09 Dec" after. Models untouched.
- [x] A4. Workflow: a `mode` input (india-prices, india-close, us-prices, us-close, catch-up), the mode in the run
      name (so a backup can tell whether the close run succeeded), and **no redeploy when nothing changed**.
- [~] A5. (pushed 11 Dec; india-prices skipped correctly off-hours with no redeploy; us-prices OK, 114 files, deployed. Left: one india-prices run in NSE hours.) Tests, local check, one manual run of each mode on GitHub, screenshots. Push only after approval.

## Section B: on-time trigger (Cloudflare Worker, free)

- [x] B1. **Owner:** create a free Cloudflare account (dash.cloudflare.com). Claude does not create accounts.
- [x] B2. **Owner:** GitHub -> Settings -> Developer settings -> Fine-grained token: only the QuantOS repo,
      permission "Actions: Read and write", longest expiry offered. Never paste it in chat.
- [x] B3. Claude: `scheduler/` Worker (TypeScript, in this repo): timer every 5 min; looks up the table above in
      IST / New York time; starts the matching run via the GitHub API; for backups first checks whether the
      main run succeeded.
- [x] B4. (Worker live 11 Dec 01:34 IST; test dispatch reached GitHub in ~2 s) Owner runs `! npx wrangler login`, then `! npx wrangler secret put GH_TOKEN` (pastes the token there);
      Claude deploys the Worker.
- [x] B5. (pushed 11 Dec; first on-time day = Fri 11 Dec) Trim GitHub crons to the safety net (18:30 IST and 07:00 IST), watch one full trading day, fix timings.

## Section C: monitoring and upkeep

- [x] C1. (built 11 Dec: "Today's updates" table on /status, reads scheduler/schedule.json) Data status page (/status): last price update per market, on time or late, any missed run.
- [x] C2. (owner set 11 Dec) Failure emails: runs started with the owner's token count as the owner's, so GitHub emails failures;
      check Settings -> Notifications -> Actions is on.
- [x] C3. Token renewal: note the expiry date here and in CLAUDE.md; if it lapses, only on-time runs stop
      (the safety-net crons keep the site updating).
- [x] C4. CLAUDE.md: short "Price updates" section (schedule, Worker, how to change times).

## Section D: later, optional (tracked in docs/todo.md)

- Hourly or every 15 minutes: edit the Worker's table (each update needs ~8 min to reach the site, so 15 min
  is the practical floor with rebuilds).
- Real-time prices: a second free Worker serving live index prices straight to the page, no rebuilds.

Token expiry date: **11 December 2027** (GitHub fine-grained token "QuantOS scheduler"; renew before then and run `npx wrangler@4 secret put GH_TOKEN` in scheduler/)
