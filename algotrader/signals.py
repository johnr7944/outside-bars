"""Signals: pure functions that map a price DataFrame -> a target signal in {-1,0,1}.

Keep these stateless and side-effect free. That's what lets the SAME function
run identically in the backtester and in live trading (no look-ahead, no surprises).
Add your own edge here; the engine doesn't care which one you pick.
"""
from __future__ import annotations
import numpy as np
import pandas as pd


# ---- indicator helpers -------------------------------------------------------

def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    h, l, c = df["high"], df["low"], df["close"]
    prev_c = c.shift(1)
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    return tr.ewm(span=n, adjust=False).mean()


def sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n).mean()


# ---- signals -----------------------------------------------------------------

def ma_crossover(df: pd.DataFrame, fast: int = 20, slow: int = 100) -> pd.Series:
    """Long when fast SMA > slow SMA, flat otherwise. Classic trend follow."""
    c = df["close"]
    sig = (sma(c, fast) > sma(c, slow)).astype(int)
    return sig.fillna(0)


def donchian_breakout(df: pd.DataFrame, entry: int = 20, exit_: int = 10,
                      trend: int = 100) -> pd.Series:
    """Breakout: go long on a new `entry`-day high while above the long trend SMA;
    exit on an `exit_`-day low. A stateful long-only breakout, computed vectorized."""
    c = df["close"]
    upper = c.rolling(entry).max().shift(1)
    lower = c.rolling(exit_).min().shift(1)
    trend_ok = c > sma(c, trend)
    pos = np.zeros(len(c))
    holding = False
    cv, uv, lv, tv = c.values, upper.values, lower.values, trend_ok.values
    for i in range(len(c)):
        if not holding and tv[i] and cv[i] > (uv[i] if not np.isnan(uv[i]) else np.inf):
            holding = True
        elif holding and (cv[i] < (lv[i] if not np.isnan(lv[i]) else -np.inf) or not tv[i]):
            holding = False
        pos[i] = 1.0 if holding else 0.0
    return pd.Series(pos, index=c.index)


# ---- outside-bar pattern -----------------------------------------------------

def _outside_flags(df: pd.DataFrame):
    """Classify each bar. Outside = higher high AND lower low than prior bar.
    Bias from the close: bullish if it closes up, bearish if it closes down."""
    hh = df["high"] > df["high"].shift(1)
    ll = df["low"] < df["low"].shift(1)
    outside = hh & ll
    up = df["close"] >= df["open"]
    bull = outside & up
    bear = outside & ~up
    return outside.fillna(False), bull.fillna(False), bear.fillna(False)


def outside_bar(df: pd.DataFrame, trend: int = 0, allow_short: bool = True,
                confirm_breakout: bool = False) -> pd.Series:
    """Long/short outside-bar strategy as a held position series in {-1, 0, 1}.

    Long  entry: bullish outside bar (HH+LL, closes up). Stop = bar's low.
    Short entry: bearish outside bar (HH+LL, closes down). Stop = bar's high.
    Exit : close beyond the stop, OR an opposite-direction outside bar prints
           (which also flips the position — a fresh signal the other way).
    Filters: optional SMA `trend` (longs only above it, shorts only below);
             optional `confirm_breakout` (wait for a close beyond the bar extreme).
    Set allow_short=False for a long-only variant.
    """
    import numpy as _np
    _, bull, bear = _outside_flags(df)
    c = df["close"].values
    bar_low = df["low"].values
    bar_high = df["high"].values
    bull_v, bear_v = bull.values, bear.values
    n = len(df)

    if trend > 0:
        above = (df["close"] > sma(df["close"], trend)).fillna(False).values
        long_ok, short_ok = above, ~above
    else:
        long_ok = _np.ones(n, dtype=bool)
        short_ok = _np.ones(n, dtype=bool)

    pos = [0.0] * n
    state = 0                 # -1 short, 0 flat, +1 long
    stop = float("nan")
    pend = 0                  # pending direction for confirm_breakout
    pend_level = float("nan")
    pend_stop = float("nan")

    for i in range(n):
        # 1) stop-out an open position to flat
        if state == 1 and c[i] < stop:
            state, stop = 0, float("nan")
        elif state == -1 and c[i] > stop:
            state, stop = 0, float("nan")

        long_sig = bull_v[i] and long_ok[i]
        short_sig = allow_short and bear_v[i] and short_ok[i]

        # 2) entries / flips
        if confirm_breakout:
            if long_sig:
                pend, pend_level, pend_stop = 1, bar_high[i], bar_low[i]
            elif short_sig:
                pend, pend_level, pend_stop = -1, bar_low[i], bar_high[i]
            if pend == 1 and c[i] > pend_level:
                state, stop, pend = 1, pend_stop, 0
            elif pend == -1 and c[i] < pend_level:
                state, stop, pend = -1, pend_stop, 0
        else:
            if long_sig:
                state, stop = 1, bar_low[i]
            elif short_sig:
                state, stop = -1, bar_high[i]

        pos[i] = float(state)

    return pd.Series(pos, index=df.index)


# Registry so config / CLI can pick a signal by name.
SIGNALS = {
    "ma_crossover": ma_crossover,
    "donchian_breakout": donchian_breakout,
    "outside_bar": outside_bar,
}
