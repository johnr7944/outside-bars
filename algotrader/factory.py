"""Pick the execution adapter from config. Both share the same interface:
get_equity(), get_positions(), reconcile(target, current_qty)."""
from __future__ import annotations
from .config import Config


def get_broker(cfg: Config):
    if cfg.broker == "ibkr":
        from .ibkr import IBKRBroker
        return IBKRBroker(cfg)
    if cfg.broker == "alpaca":
        from .broker import BrokerAdapter
        return BrokerAdapter(cfg)
    raise ValueError(f"unknown broker: {cfg.broker}")
