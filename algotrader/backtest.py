"""Minimal vectorized backtester with transaction costs and basic stats.

This is for *evaluating a signal*, not microstructure-accurate fills. It assumes
you trade the next bar's open after a signal forms (no look-ahead).
"""
from __future__ import annotations
import numpy as np
import pandas as pd


def backtest(df: pd.DataFrame, signal: pd.Series, cost_bps: float = 1.0,
             ann: int = 252) -> dict:
    """signal in {0,1} (or [-1,1]); positions enter next bar to avoid look-ahead."""
    px = df["close"].astype(float)
    pos = signal.shift(1).fillna(0).clip(-1, 1)          # act on prior bar's signal
    ret = px.pct_change().fillna(0)
    turnover = pos.diff().abs().fillna(0)
    costs = turnover * (cost_bps / 10_000.0)
    strat = pos * ret - costs

    equity = (1 + strat).cumprod()
    n = len(strat)
    cagr = equity.iloc[-1] ** (ann / max(n, 1)) - 1 if n else 0.0
    vol = strat.std() * np.sqrt(ann)
    sharpe = (strat.mean() * ann) / vol if vol > 0 else 0.0
    dd = (equity / equity.cummax() - 1).min()
    trades = int(turnover[turnover > 0].count())
    exposure = float((pos != 0).mean())

    return {
        "cagr": round(float(cagr), 4),
        "sharpe": round(float(sharpe), 2),
        "max_drawdown": round(float(dd), 4),
        "trades": trades,
        "exposure": round(exposure, 3),
        "final_equity": round(float(equity.iloc[-1]), 4),
        "equity_curve": equity,
    }


def summarize(name: str, stats: dict) -> str:
    return (f"{name:>18} | CAGR {stats['cagr']:+.1%} | Sharpe {stats['sharpe']:>4} "
            f"| MaxDD {stats['max_drawdown']:+.1%} | trades {stats['trades']:>3} "
            f"| exposure {stats['exposure']:.0%}")
