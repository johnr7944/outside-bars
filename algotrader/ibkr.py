"""Interactive Brokers execution adapter (TWS / IB Gateway via ib_async).

Mirrors broker.BrokerAdapter's interface and the SAME safety model:
  * DRY_RUN by default — orders are logged, never placed.
  * Real orders require cfg.can_send_real_orders() (i.e. ALLOW_LIVE_ORDERS=true).
  * Paper vs live is decided by which TWS/Gateway PORT you connect to, so the
    adapter reports the mode it detects and refuses to pretend.

Requires a running TWS or IB Gateway with the API enabled. ib_async is imported
lazily so the rest of the project works without it installed.
"""
from __future__ import annotations
import logging
from .config import Config
from .risk import Target
from .broker import Position   # reuse the dataclass

log = logging.getLogger("ibkr")


class IBKRBroker:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self._ib = None
        self.dry_run = not cfg.can_send_real_orders()
        mode = ("DRY_RUN (no orders will be sent)" if self.dry_run
                else ("PAPER" if cfg.is_paper() else "*** LIVE MONEY ***"))
        log.warning("IBKR broker initialised in %s mode (port %s)", mode, cfg.ibkr_port)

    def _connect(self):
        if self._ib is None:
            from ib_async import IB
            self._ib = IB()
            self._ib.connect(self.cfg.ibkr_host, self.cfg.ibkr_port,
                             clientId=self.cfg.ibkr_client_id, timeout=10)
            log.info("Connected to IBKR at %s:%s", self.cfg.ibkr_host, self.cfg.ibkr_port)
        return self._ib

    def _contract(self, symbol: str):
        from ib_async import Stock
        ib = self._connect()
        c = Stock(symbol, "SMART", "USD")
        ib.qualifyContracts(c)
        return c

    # -- account / positions ---------------------------------------------------
    def get_equity(self) -> float:
        if self.dry_run:
            return 100_000.0
        ib = self._connect()
        for row in ib.accountSummary():
            if row.tag == "NetLiquidation":
                return float(row.value)
        return 0.0

    def get_positions(self) -> dict[str, Position]:
        if self.dry_run:
            return {}
        ib = self._connect()
        out = {}
        for p in ib.positions():
            sym = p.contract.symbol
            out[sym] = Position(sym, int(p.position), float(p.avgCost))
        return out

    # -- order routing ---------------------------------------------------------
    def reconcile(self, target: Target, current_qty: int):
        delta = target.target_shares - current_qty
        if delta == 0:
            log.info("%s already at target %d", target.symbol, target.target_shares)
            return
        side = "BUY" if delta > 0 else "SELL"
        self._submit_market(target.symbol, abs(delta), side, target.reason)

        # Attach a protective stop only when OPENING a fresh position (flat -> non-flat),
        # on the opposite side: long -> SELL stop below, short -> BUY stop above.
        opening = current_qty == 0 and target.target_shares != 0
        if opening and target.stop_price:
            stop_side = "SELL" if target.target_shares > 0 else "BUY"
            self._submit_stop(target.symbol, abs(target.target_shares),
                              stop_side, target.stop_price)

    def _submit_market(self, symbol: str, qty: int, side: str, reason: str):
        if self.dry_run:
            log.info("[DRY_RUN] %s %d %s — %s", side, qty, symbol, reason)
            return
        from ib_async import MarketOrder
        ib = self._connect()
        contract = self._contract(symbol)
        trade = ib.placeOrder(contract, MarketOrder(side, qty))
        log.warning("SENT %s %d %s -> order %s", side, qty, symbol, trade.order.orderId)

    def _submit_stop(self, symbol: str, qty: int, side: str, stop: float):
        if self.dry_run:
            log.info("[DRY_RUN]   + protective STOP %s %d %s @ %.2f", side, qty, symbol, stop)
            return
        from ib_async import StopOrder
        ib = self._connect()
        contract = self._contract(symbol)
        ib.placeOrder(contract, StopOrder(side, qty, stop))
        log.warning("  + protective STOP %s %d %s @ %.2f", side, qty, symbol, stop)

    def disconnect(self):
        if self._ib is not None:
            self._ib.disconnect()
            self._ib = None
