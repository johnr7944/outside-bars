# algotrader — a safe-by-default algo trading scaffold

A small, modular Python framework for **designing, backtesting, and (carefully)
running** an algorithmic trading strategy against the Alpaca API. Built to be
read and modified — the "edge" is yours to write in `signals.py`.

## Why it's structured this way

Five separable concerns, each in its own file, so you can change one without
breaking the others:

| File | Job |
|------|-----|
| `config.py`   | Settings + credentials (from env vars) + the **live-order safety gate** |
| `data.py`     | Alpaca historical bars (lazy import) + offline synthetic generator |
| `signals.py`  | Pure functions: price DataFrame → signal in {0,1}. **Your edge goes here.** || `risk.py`     | ATR-based position sizing with equity & exposure caps |
| `broker.py`   | The only file that talks to the broker; DRY_RUN by default |
| `backtest.py` | Vectorized evaluation with costs (CAGR / Sharpe / max drawdown) |
| `live.py`     | The orchestration loop: fetch → signal → size → route |

### Integrations (IBKR · Finviz · Zacks)

| File | Role | Notes |
|------|------|-------|
| `ibkr.py`    | **Execution** via TWS / IB Gateway (`ib_async`) | Paper vs live = which **port** you connect to. Same DRY_RUN gate. |
| `sources.py` | **Finviz** screen+fundamentals, **Zacks** rank | Finviz: Elite CSV export (preferred) or `finvizfinance` (free, scrapes). Zacks: you inject a licensed `fetch_fn`. |
| `screen.py`  | Combine sources → ranked candidate universe | Finviz screen → keep Zacks Rank ≤ 2 → sort best-first |
| `factory.py` | Pick broker (`alpaca` or `ibkr`) from config | |

The same signal function runs in both the backtest and live — positions act on
the **prior** bar to avoid look-ahead. That symmetry is the whole point.

## Quick start (offline, no keys, no network)

```bash
pip install pandas numpy
python run_backtest.py        # backtests every signal on synthetic data
python -m algotrader.live     # Finviz->Zacks->IBKR pipeline, DRY_RUN (mock data, no orders)
```

## Strategy: outside bars (current)

The live pipeline combines two decisions:
- **Universe (what to watch):** the Finviz Elite screen.
- **Entry trigger (when to trade):** `ENTRY_SIGNAL=outside_bar`, **long & short**.

Rules (`signals.py::outside_bar`):
- **Long** on a bullish outside bar (HH+LL, closes up). Stop = bar's low.
- **Short** on a bearish outside bar (HH+LL, closes down). Stop = bar's high.
- **Exit / flip:** close beyond the stop → flat; an opposite outside bar flips
  the position the other way (it's a fresh signal).
- Optional SMA `trend` filter (longs above / shorts below); optional
  `confirm_breakout` (wait for a close beyond the bar extreme).
- `allow_short=False` reverts to long-only.

Sizing is direction-aware: shorts are negative share targets with the protective
stop placed *above* entry; IBKR attaches the stop on the correct side when a
position is opened. Note: the Finviz screen is currently one (long-biased)
universe — shorting names from it is mechanically fine but thesis-wise loose; a
separate "short" screen can be added later if you want distinct long/short books.

Set `ENTRY_SIGNAL=""` to trade every screened name long. Backtest with
`python -m algotrader.run --backtest`. (Synthetic data only proves plumbing —
backtest on real history before trusting any number.)

## Wiring the three integrations

### IBKR (execution)
1. Install TWS or IB Gateway; enable the API (Configure → API → Settings).
2. `pip install ib_async`
3. Point at the **paper** port and connect:
   ```bash
   export BROKER=ibkr
   export IBKR_PORT=7497      # 7497 paper TWS / 4002 paper Gateway (live: 7496 / 4001)
   ```
   Paper vs live is decided by this port — the adapter reports which it sees.

### Finviz (screening)
- **Elite (preferred):** you have a Finviz Elite subscription.
  ```bash
  export FINVIZ_MODE=elite
  export FINVIZ_AUTH=your_elite_token   # used only against finviz.com, never logged
  ```
- **Free:** community scraper (`pip install finvizfinance`). Against Finviz ToS
  and rate-limited — your call.
  ```bash
  export FINVIZ_MODE=free
  ```

### Zacks (rank)  — licensed data, you supply the feed
Zacks Rank is proprietary. A **zacks.com website subscription does not grant
programmatic/API access** — automating a logged-in session is against their ToS,
so this project won't scrape it. Three supported modes via `ZACKS_SOURCE`:

- **`csv`** (default, works today): you — a licensed subscriber — record the
  ranks you read into `data/zacks_ranks.csv` (`ticker,rank,as_of`). The system
  reads the file (auto-reloads on change). A human does the looking; the bot just
  consumes a local list. Check your subscriber terms for personal-use limits.
- **`api`**: if you license an actual Zacks data feed (direct or via a vendor),
  inject its `fetch_fn` in `live.py` — one line.
- **`mock`**: deterministic fake ranks for offline dev (clearly not real).

## Going to paper trading

1. Make a free Alpaca account and grab **paper** API keys.
2. `pip install alpaca-py`
3. Export your keys (never put them in code):
   ```bash
   export ALPACA_API_KEY=...        # paper key
   export ALPACA_API_SECRET=...
   export ALPACA_BASE_URL=https://paper-api.alpaca.markets   # default
   ```
4. Wire real data in `live.py` by passing `AlpacaData(cfg)` as `data_source`.
   Orders still simulate until you flip the gate below.

## The live-money gate (read this twice)

Real orders require **all** of these, on purpose:
- `ALLOW_LIVE_ORDERS=true` in the environment, **and**
- valid API key + secret present, **and**
- you understand `broker.py` will then route market orders for real.

```bash
# Only after you've watched it paper-trade and accept the risk:
export ALLOW_LIVE_ORDERS=true
```

Until then every order prints as `[DRY_RUN] ...` and nothing leaves your machine.

## Honest limitations

- The backtester evaluates signals; it is **not** a fill/microstructure
  simulator (no slippage model beyond a flat cost, no partial fills, no
  borrow/shorting frictions).
- Synthetic data is a random walk — good for testing plumbing, useless for
  judging an edge. Backtest on real history before trusting any number.
- Past backtest stats do not predict future returns. This is a tool, not advice.

## Next design decisions for us

- Pick the real edge (what inforation does your signal exploit?) and the universe.
- Add a kill-switch / max-daily-loss guard in `live.py`.
- Decide order type (market vs limit) and how to handle partial fills.
- Add persistence so the loop survives restarts knowing its open positions.
