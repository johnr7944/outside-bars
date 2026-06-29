# HANDOFF — context for continuing in Claude Code

This is a small, safe-by-default algorithmic trading scaffold built over a chat
session. This doc captures the *decisions and state* that won't be obvious from
the code alone. Read this first, then `README.md` and `DEPLOY.md`.

## What it is
Finviz screens a universe → an outside-bar price pattern triggers entries →
ATR risk sizing → orders routed to Interactive Brokers. Everything defaults to
DRY_RUN / paper, with a kill-switch. Nothing trades real money unless explicitly
unlocked.

## Architecture (file → role)
- `config.py` — all settings + credentials (from env vars) + the live-order gate.
- `data.py` — Alpaca historical bars (lazy) + synthetic generator for offline dev.
- `signals.py` — pure functions price→signal. `outside_bar` is the active strategy.
- `risk.py` — ATR position sizing, long & short, equity/exposure caps.
- `broker.py` — Alpaca execution adapter (DRY_RUN default).
- `ibkr.py` — Interactive Brokers adapter via `ib_async` (DRY_RUN default). **Active broker.**
- `factory.py` — picks broker from `BROKER` env (`ibkr` | `alpaca`).
- `sources.py` — Finviz (Elite export / free scraper) + Zacks (CSV / api / mock).
- `screen.py` — combine Finviz screen + optional Zacks filter → candidate universe.
- `guard.py` — kill-switch (max daily loss, max open positions).
- `live.py` — orchestration: `run_screen_once` / `run_screen_loop`.
- `run.py` — CLI entry: `--backtest | --once | --loop`.
- `backtest.py` — vectorized backtester with costs (CAGR / Sharpe / drawdown).

## Decisions made (and why)
1. **Broker = IBKR.** Adapter talks to a running TWS / IB Gateway via `ib_async`.
   Paper vs live = the connection PORT (7497/4002 paper, 7496/4001 live). Alpaca
   adapter kept as an alternative.
2. **Finviz = Elite.** User has Elite; use the official CSV export with their own
   auth token (`FINVIZ_MODE=elite`, `FINVIZ_AUTH` env). No scraping.
3. **Zacks = OFF.** User only has a website subscription (not a data API), which
   doesn't grant programmatic access — so we will NOT scrape it. Code keeps a
   pluggable CSV (human-in-the-loop) and `api` (licensed feed) path for later.
   Currently `ZACKS_ENABLED=false`.
4. **Strategy = outside bars, long & short.** Long on bullish outside bar (stop at
   bar low), short on bearish (stop at bar high); opposite bar flips the position;
   stop-break goes flat. `signals.py::outside_bar`. `allow_short=False` → long-only.
5. **Finviz can't detect outside bars** — it has no such filter. Finviz only picks
   the universe; the pattern is computed in our code. Finviz filters should target
   liquidity / price floor / shortable / cap, NOT the pattern.
6. **Deploy target = DigitalOcean**, two containers (IB Gateway + algo) on a
   private network, gateway API port never exposed. See `DEPLOY.md`.
7. **Safety model:** secrets only in env / `.env` (git-ignored); orders DRY_RUN
   unless `ALLOW_LIVE_ORDERS=true`; kill-switch every cycle.

## What's verified
- Offline pipeline runs end to end in DRY_RUN: Finviz(mock)→outside-bar gate→IBKR.
- `outside_bar` long/short flips unit-tested on hand-built bars.
- Short path routes correctly (market SELL + protective BUY stop above entry).
- Kill-switch trips on a 3% drawdown.
- Backtest runs (numbers are on SYNTHETIC data → plumbing only, not real edge).

## Open next steps (pick up here)
1. **Finviz filter set** — replace placeholder filters (`cap_midover`,
   `fa_netmargin_pos`, `sh_avgvol_o500`) with a real long/short universe:
   avg volume, price floor, **shortable**, market cap. Get exact `f=` codes from
   the Finviz screener URL.
2. **Backtest on REAL history** — wire `AlpacaData`/IBKR bars (or a vendor) in
   place of `synthetic_bars` and evaluate outside bars on actual data. This is the
   only thing that tells you if the strategy has an edge.
3. **Tune the pattern** — `confirm_breakout`, SMA `trend` filter, exit style
   (structural stop vs ATR trail vs time stop).
4. **(Optional) dual screen** — a separate Finviz "short" universe so longs and
   shorts come from different screens, not one long-biased list.
5. **Paper trade** — run on the IBKR paper port for a long stretch before
   touching `ALLOW_LIVE_ORDERS` / the live port.

## Security TODO for the user
- **Rotate the Finviz Elite token** (it was pasted in chat) and put the new one in
  `.env` only.
- Never commit `.env` (already in `.gitignore`).
- Provide IBKR login via env for IB Gateway; keep `READ_ONLY_API=yes` until ready.

## Quick start in Claude Code
```bash
pip install -r requirements.txt          # pandas/numpy needed; rest are lazy
cp .env.example .env                      # fill in your own values
python -m algotrader.run --backtest       # offline plumbing check
python -m algotrader.run --once           # one DRY_RUN screen cycle
```

## Important honesty note (carry this forward)
This codebase can build, backtest, and paper-trade. It cannot tell you whether the
strategy is a good investment, and it should not place real orders until you have
validated it on real data and watched it paper-trade. Those decisions are the
user's, not the assistant's.
