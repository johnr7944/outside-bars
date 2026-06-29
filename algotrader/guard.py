"""Circuit breakers. Cheap insurance against a bad day or a logic bug running
unattended on a server. Checked at the top of every cycle BEFORE any new buys."""
from __future__ import annotations
import logging
from .config import Config

log = logging.getLogger("guard")


class KillSwitch:
    def __init__(self, cfg: Config, start_equity: float):
        self.cfg = cfg
        self.start_equity = start_equity      # equity at process start (intraday ref)
        self.tripped = False
        self.reason = ""

    def check(self, equity: float, open_positions: int) -> bool:
        """Return True if trading is still allowed; False if halted."""
        if self.tripped:
            return False

        if self.start_equity > 0:
            drawdown = (equity - self.start_equity) / self.start_equity
            if drawdown <= -self.cfg.max_daily_loss_pct:
                self._trip(f"daily loss {drawdown:.1%} <= -{self.cfg.max_daily_loss_pct:.1%}")
                return False

        if open_positions > self.cfg.max_open_positions:
            self._trip(f"open positions {open_positions} > {self.cfg.max_open_positions}")
            return False

        return True

    def _trip(self, why: str):
        self.tripped = True
        self.reason = why
        log.error("KILL-SWITCH TRIPPED: %s — no new buys this session", why)
