"""Execution adapter. The ONLY place that talks to the broker.

Safety model:
  * Default mode is DRY_RUN -> orders are logged, never sent.
  * Real orders require cfg.can_send_real_orders() AND a paper/live endpoint.
  * Even then, this module never reads or stores your credentials beyond the
    client object; keys live in env vars only.
"""
from __future__ import annotations
import logging
from dataclasses import dataclass
from .config import Config
from .risk import Target

log = logging.getLogger("broker")


@dataclass
class Position:
    symbol: str
    qty: int
    avg_price: float


class BrokerAdapter:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self._client = None
        self.dry_run = not cfg.can_send_real_orders()
        if self.dry_run:
            mode = "DRY_RUN (no orders will be sent)"
        else:
            mode = "PAPER" if cfg.is_paper() else "*** LIVE MONEY ***"
        log.warning("Broker initialised in %s mode", mode)

    # -- lazy client -----------------------------------------------------------
    def _ensure_client(self):
        if self._client is None:
            from alpaca.trading.client import TradingClient
            self._client = TradingClient(
                self.cfg.api_key, self.cfg.api_secret, paper=self.cfg.is_paper())
        return self._client

    # -- account / positions ---------------------------------------------------
    def get_equity(self) -> float:
        if self.dry_run:
            return 100_000.0  # assumed paper equity for simulation
        acct = self._ensure_client().get_account()
        return float(acct.equity)

    def get_positions(self) -> dict[str, Position]:
        if self.dry_run:
            return {}
        out = {}
        for p in self._ensure_client().get_all_positions():
            out[p.symbol] = Position(p.symbol, int(float(p.qty)), float(p.avg_entry_price))
        return out

    # -- order routing ---------------------------------------------------------
    def reconcile(self, target: Target, current_qty: int):
        """Compute the delta order needed to reach target, then route it."""
        delta = target.target_shares - current_qty
        if delta == 0:
            log.info("%s already at target %d", target.symbol, target.target_shares)
            return
        side = "buy" if delta > 0 else "sell"
        self._submit(target.symbol, abs(delta), side, target.stop_price, target.reason)

    def _submit(self, symbol: str, qty: int, side: str, stop: float | None, reason: str):
        if self.dry_run:
            log.info("[DRY_RUN] %s %d %s (stop=%s) — %s",
                     side.upper(), qty, symbol, stop, reason)
            return
        from alpaca.trading.requests import MarketOrderRequest
        from alpaca.trading.enums import OrderSide, TimeInForce
        req = MarketOrderRequest(
            symbol=symbol, qty=qty,
            side=OrderSide.BUY if side == "buy" else OrderSide.SELL,
            time_in_force=TimeInForce.DAY,
        )
        order = self._ensure_client().submit_order(req)
        log.warning("SENT %s %d %s id=%s", side.upper(), qty, symbol, order.id)
