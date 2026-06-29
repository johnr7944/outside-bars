"""Configuration. Secrets ALWAYS come from environment variables — never hardcode keys."""
from __future__ import annotations
import os
from dataclasses import dataclass, field


@dataclass
class Config:
    # --- Credentials (read from env; empty in code on purpose) ---
    api_key: str = field(default_factory=lambda: os.getenv("ALPACA_API_KEY", ""))
    api_secret: str = field(default_factory=lambda: os.getenv("ALPACA_API_SECRET", ""))

    # --- Endpoint: paper is the DEFAULT. Live requires deliberate override. ---
    base_url: str = field(default_factory=lambda: os.getenv(
        "ALPACA_BASE_URL", "https://paper-api.alpaca.markets"))

    # --- Universe & timing ---
    symbols: tuple[str, ...] = ("SPY", "QQQ")
    timeframe: str = "1Day"          # bar size for signals
    history_bars: int = 250          # lookback fetched each cycle

    # --- Risk knobs (see risk.py) ---
    risk_per_trade: float = 0.005    # 0.5% of equity risked per position
    max_position_pct: float = 0.25   # cap any single name at 25% of equity
    atr_stop_mult: float = 2.0       # stop distance = N * ATR
    max_gross_exposure: float = 1.0  # 1.0 = no leverage

    # --- Broker selection: "alpaca" or "ibkr" ------------------------------
    broker: str = field(default_factory=lambda: os.getenv("BROKER", "ibkr"))

    # --- IBKR (TWS / IB Gateway) connection --------------------------------
    # Ports: 7497 = paper TWS, 7496 = live TWS, 4002 = paper Gateway, 4001 = live Gateway
    ibkr_host: str = field(default_factory=lambda: os.getenv("IBKR_HOST", "127.0.0.1"))
    ibkr_port: int = field(default_factory=lambda: int(os.getenv("IBKR_PORT", "7497")))
    ibkr_client_id: int = field(default_factory=lambda: int(os.getenv("IBKR_CLIENT_ID", "1")))

    # --- Data sources ------------------------------------------------------
    # finviz_mode: "elite" (CSV export w/ FINVIZ_AUTH token) | "free" (finvizfinance) | "off"
    finviz_mode: str = field(default_factory=lambda: os.getenv("FINVIZ_MODE", "free"))
    finviz_auth: str = field(default_factory=lambda: os.getenv("FINVIZ_AUTH", ""))
    # Finviz screener filters (Elite/finvizfinance filter codes). These define the
    # tradable UNIVERSE only (liquidity / price floor / shortable / cap) — the
    # outside-bar entry is computed in signals.py, not by Finviz.
    #   cap_midover      : market cap +Mid (over $2B)   — reliable short borrow
    #   sh_avgvol_o1000  : avg volume over 1M shares/day — fills without slippage
    #   sh_opt_short     : shortable                     — required for the short book
    #   sh_price_o10     : price over $10                — avoids penny noise / short limits
    #   geo_usa          : US-listed                     — avoids ADR/borrow quirks
    finviz_filters: tuple[str, ...] = (
        "cap_midover", "sh_avgvol_o1000", "sh_opt_short", "sh_price_o10", "geo_usa")
    # Sort order for the export (Finviz `o=` code). "-marketcap" = largest first,
    # so finviz_top_n takes the N biggest names (not an alphabetical slice).
    finviz_order: str = field(default_factory=lambda: os.getenv("FINVIZ_ORDER", "-marketcap"))
    finviz_top_n: int = 250          # cap the screened universe (top N by the sort above)

    zacks_enabled: bool = field(default_factory=lambda: os.getenv("ZACKS_ENABLED", "false").lower() == "true")
    zacks_max_rank: int = 2          # keep Zacks Rank 1 (Strong Buy) and 2 (Buy)
    # zacks_source: "csv" (human-in-the-loop file) | "api" (licensed feed) | "mock"
    zacks_source: str = field(default_factory=lambda: os.getenv("ZACKS_SOURCE", "csv"))
    zacks_csv: str = field(default_factory=lambda: os.getenv("ZACKS_CSV", "data/zacks_ranks.csv"))

    # --- Entry trigger over the screened universe -------------------------
    # A screened name is only bought when this signal fires on its latest bar.
    # "" disables gating (buy everything that passes the screen).
    entry_signal: str = field(default_factory=lambda: os.getenv("ENTRY_SIGNAL", "outside_bar"))

    # --- Kill-switch / circuit breakers (checked every cycle) --------------
    max_daily_loss_pct: float = 0.03     # halt new buys if equity down >3% intraday
    max_open_positions: int = 10         # cap number of simultaneous names
    poll_seconds: int = 900              # screen cadence (900s = 15 min)

    # --- SAFETY GATE -------------------------------------------------------
    # Orders are simulated unless BOTH are true. Flip these only when you
    # have watched it paper-trade and you accept real financial risk.
    allow_live_orders: bool = field(
        default_factory=lambda: os.getenv("ALLOW_LIVE_ORDERS", "false").lower() == "true")

    def is_paper(self) -> bool:
        if self.broker == "ibkr":
            return self.ibkr_port in (7497, 4002)   # paper TWS / paper Gateway
        return "paper" in self.base_url

    def can_send_real_orders(self) -> bool:
        # Belt and suspenders. Real orders require the explicit flag in all cases.
        if not self.allow_live_orders:
            return False
        if self.broker == "ibkr":
            return True   # IBKR auths via the running TWS/Gateway session, not keys
        return bool(self.api_key) and bool(self.api_secret)
