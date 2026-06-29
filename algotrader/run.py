"""CLI entrypoint. Examples:
    python -m algotrader.run --backtest
    python -m algotrader.run --once        # one screen cycle (DRY_RUN unless gated)
    python -m algotrader.run --loop        # production loop (what the container runs)
"""
from __future__ import annotations
import argparse
import logging
from .config import Config

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def main():
    ap = argparse.ArgumentParser(prog="algotrader")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--backtest", action="store_true", help="run offline backtests")
    g.add_argument("--once", action="store_true", help="one screen cycle then exit")
    g.add_argument("--loop", action="store_true", help="run the production loop")
    args = ap.parse_args()

    cfg = Config()
    log = logging.getLogger("run")
    log.info("broker=%s paper=%s live_orders_allowed=%s finviz=%s zacks=%s",
             cfg.broker, cfg.is_paper(), cfg.can_send_real_orders(),
             cfg.finviz_mode, cfg.zacks_enabled)

    if args.backtest:
        from .data import synthetic_bars
        from .signals import SIGNALS
        from .backtest import backtest, summarize
        for sym in cfg.symbols:
            bars = synthetic_bars(sym, 600, seed=42)
            print(f"\n=== {sym} ===")
            for name, fn in SIGNALS.items():
                print(summarize(name, backtest(bars, fn(bars))))
    elif args.once:
        from .live import run_screen_once
        run_screen_once(cfg)
    elif args.loop:
        from .live import run_screen_loop
        run_screen_loop(cfg)


if __name__ == "__main__":
    main()
