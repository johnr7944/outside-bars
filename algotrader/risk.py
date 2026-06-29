"""Risk & sizing. Converts a signal in {0,1} into a target dollar/share position
using volatility-based sizing so each trade risks a fixed fraction of equity."""
from __future__ import annotations
from dataclasses import dataclass
from .config import Config


@dataclass
class Target:
    symbol: str
    target_shares: int
    stop_price: float | None
    reason: str


def size_position(cfg: Config, symbol: str, signal: float, price: float,
                  atr_value: float, equity: float) -> Target:
    """ATR risk sizing for long OR short.
      shares = (equity * risk_per_trade) / (atr_mult * ATR), capped by max_position_pct.
      signal > 0 -> long (positive shares, stop below price)
      signal < 0 -> short (negative shares, stop above price)
      signal == 0 -> flat."""
    if signal == 0 or price <= 0 or atr_value <= 0 or equity <= 0:
        return Target(symbol, 0, None, "flat")

    direction = 1 if signal > 0 else -1
    risk_dollars = equity * cfg.risk_per_trade
    stop_distance = cfg.atr_stop_mult * atr_value
    raw_shares = risk_dollars / stop_distance

    max_shares_by_pct = (equity * cfg.max_position_pct) / price
    shares = int(max(0, min(raw_shares, max_shares_by_pct)))

    target_shares = direction * shares
    stop = round(price - direction * stop_distance, 2)   # long: below; short: above
    side = "long" if direction > 0 else "short"
    reason = f"{side} risk={risk_dollars:.0f} stopdist={stop_distance:.2f} -> {target_shares} sh"
    return Target(symbol, target_shares, stop, reason)
