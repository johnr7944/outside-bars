"""Live orchestration loop. Run one cycle per bar: fetch -> signal -> size -> route.

DEFAULTS TO DRY_RUN. Read the README before going anywhere near real money.
"""
from __future__ import annotations
import logging
import time
from .config import Config
from .signals import SIGNALS, atr
from .risk import size_position
from .factory import get_broker

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("live")


def run_once(cfg: Config, signal_name: str = "donchian_breakout", data_source=None):
    broker = get_broker(cfg)
    equity = broker.get_equity()
    positions = broker.get_positions()
    signal_fn = SIGNALS[signal_name]

    # Offline-friendly: if no data source wired, use synthetic bars.
    if data_source is None:
        from .data import synthetic_bars
        get_bars = lambda s: synthetic_bars(s, cfg.history_bars)
    else:
        get_bars = lambda s: data_source.get_bars(s)

    for sym in cfg.symbols:
        bars = get_bars(sym)
        sig = signal_fn(bars).iloc[-1]
        price = float(bars["close"].iloc[-1])
        atr_v = float(atr(bars).iloc[-1])
        target = size_position(cfg, sym, sig, price, atr_v, equity)
        current = positions.get(sym)
        current_qty = current.qty if current else 0
        log.info("%s signal=%.0f price=%.2f -> %s", sym, sig, price, target.reason)
        broker.reconcile(target, current_qty)


def run_screen_once(cfg: Config, finviz=None, zacks=None, broker=None,
                    price_fn=None, guard=None):
    """Fundamental pipeline: Finviz screen -> Zacks filter -> size -> route via broker.

    Offline-safe: with no args it uses mock sources + synthetic prices + the
    configured broker in DRY_RUN, so it sends nothing.
    """
    from .factory import get_broker
    from .screen import build_candidates
    from .risk import size_position
    from .signals import atr

    # Wire defaults (all offline-safe / dry-run)
    if finviz is None:
        from .sources import MockFinviz
        finviz = MockFinviz(cfg)
    if zacks is None and cfg.zacks_enabled:
        from .sources import MockZacks
        zacks = MockZacks(cfg)
    broker = broker or get_broker(cfg)
    if price_fn is None:
        from .data import synthetic_bars
        price_fn = lambda s: synthetic_bars(s, cfg.history_bars)

    equity = broker.get_equity()
    positions = broker.get_positions()

    # Circuit breaker: if tripped, we still allow EXITS but no new buys.
    buys_allowed = True
    if guard is not None:
        buys_allowed = guard.check(equity, len(positions))

    candidates = build_candidates(cfg, finviz, zacks)
    log.info("Candidates after screen: %s",
             list(candidates["Ticker"]) if not candidates.empty else "[]")

    selected = set(candidates["Ticker"])
    entry_fn = SIGNALS.get(cfg.entry_signal) if cfg.entry_signal else None
    if buys_allowed:
        for _, row in candidates.iterrows():
            sym = row["Ticker"]
            bars = price_fn(sym)
            price = float(bars["close"].iloc[-1])
            atr_v = float(atr(bars).iloc[-1])

            # Signal in {-1,0,1}; no gate -> treat as long.
            sig = 1.0
            if entry_fn is not None:
                sig = float(entry_fn(bars).iloc[-1])

            cur = positions.get(sym)
            cur_qty = cur.qty if cur else 0

            if sig == 0:
                if cur_qty != 0:
                    from .risk import Target
                    log.info("%s %s flat -> close", sym, cfg.entry_signal)
                    broker.reconcile(Target(sym, 0, None, "exit: signal flat"), cur_qty)
                else:
                    log.info("%s in screen, no %s signal -> skip", sym, cfg.entry_signal)
                continue

            target = size_position(cfg, sym, sig, price, atr_v, equity)
            log.info("%s rank=%s price=%.2f signal=%+.0f -> %s",
                     sym, row.get("zacks_rank"), price, sig, target.reason)
            broker.reconcile(target, cur_qty)
    else:
        log.warning("New buys halted by kill-switch; managing exits only")

    # Exit anything we hold that fell out of the screen (always allowed)
    for sym, pos in positions.items():
        if sym not in selected and pos.qty != 0:
            from .risk import Target
            log.info("%s dropped from screen -> flatten", sym)
            broker.reconcile(Target(sym, 0, None, "exit: off-screen"), pos.qty)


def run_screen_loop(cfg: Config):
    """Production loop for a server: build sources once, guard once, poll forever."""
    from .factory import get_broker
    from .guard import KillSwitch
    from .sources import FinvizSource, ZacksSource, MockFinviz, MockZacks

    broker = get_broker(cfg)
    guard = KillSwitch(cfg, start_equity=broker.get_equity())

    # Real sources if configured, else mocks (offline/dev)
    finviz = FinvizSource(cfg) if cfg.finviz_mode != "off" else MockFinviz(cfg)
    zacks = None
    if cfg.zacks_enabled:
        if cfg.zacks_source == "csv":
            from .sources import CsvZacksSource
            zacks = CsvZacksSource(cfg)            # human-in-the-loop file
        elif cfg.zacks_source == "api":
            # Plug your LICENSED Zacks feed here:
            #   from .sources import ZacksSource
            #   zacks = ZacksSource(cfg, fetch_fn=my_licensed_client.get_rank)
            raise NotImplementedError(
                "ZACKS_SOURCE=api: wire your licensed Zacks fetch_fn in live.py")
        else:
            zacks = MockZacks(cfg)

    log.info("Screen loop starting (every %ss). Ctrl-C to stop.", cfg.poll_seconds)
    while True:
        try:
            run_screen_once(cfg, finviz=finviz, zacks=zacks, broker=broker, guard=guard)
        except Exception:
            log.exception("cycle failed; continuing")
        time.sleep(cfg.poll_seconds)


def run_loop(cfg: Config, signal_name: str = "donchian_breakout",
             poll_seconds: int = 60):
    log.info("Starting loop. Ctrl-C to stop.")
    while True:
        try:
            run_once(cfg, signal_name)
        except Exception:
            log.exception("cycle failed; continuing")
        time.sleep(poll_seconds)


if __name__ == "__main__":
    # Safe by default: DRY_RUN, mock sources, synthetic prices.
    run_screen_once(Config())
