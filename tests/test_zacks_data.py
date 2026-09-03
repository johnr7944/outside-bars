"""Unit tests for the yfinance loader + point-in-time store. No network: a fake
Ticker object supplies DataFrames shaped exactly like yfinance's real output."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from algotrader.zacks_data import (
    append_to_store,
    frame_to_snapshots,
    load_universe,
    snapshot_from_yf,
    snapshots_to_frame,
)
from algotrader.zacks_proxy import score_universe


# --------------------------------------------------------------------------- #
# Fakes shaped like real yfinance output (see probes: rows 0q/+1q/0y/+1y).     #
# --------------------------------------------------------------------------- #
def trend_df(fy1, fq1):
    cols = ["current", "7daysAgo", "30daysAgo", "60daysAgo", "90daysAgo"]
    data = {"0q": fq1, "+1q": fq1, "0y": fy1, "+1y": fy1}
    return pd.DataFrame.from_dict(data, orient="index", columns=cols).rename_axis("period")


def rev_df(up7, up30, dn30, dn7):
    cols = ["upLast7days", "upLast30days", "downLast30days", "downLast7Days"]
    row = [up7, up30, dn30, dn7]
    data = {"0q": row, "+1q": row, "0y": row, "+1y": row}
    return pd.DataFrame.from_dict(data, orient="index", columns=cols).rename_axis("period")


def hist_df(surprise_percents):
    # index ascending by quarter (oldest first), like yfinance.
    idx = pd.to_datetime(["2025-09-30", "2025-12-31", "2026-03-31", "2026-06-30"][: len(surprise_percents)])
    return pd.DataFrame({"surprisePercent": surprise_percents}, index=idx)


class FakeTicker:
    def __init__(self, trend=None, rev=None, hist=None, raise_on=()):
        self._trend, self._rev, self._hist, self._raise = trend, rev, hist, set(raise_on)

    def _get(self, name, val):
        if name in self._raise:
            raise RuntimeError(f"boom {name}")
        return val

    @property
    def eps_trend(self):
        return self._get("eps_trend", self._trend)

    @property
    def eps_revisions(self):
        return self._get("eps_revisions", self._rev)

    @property
    def earnings_history(self):
        return self._get("earnings_history", self._hist)


# --------------------------------------------------------------------------- #
# Field mapping                                                                #
# --------------------------------------------------------------------------- #
def test_full_mapping():
    tk = FakeTicker(
        trend=trend_df(fy1=(8.80, 8.76, 8.75, 8.70, 8.60), fq1=(1.97, 2.01, 2.00, 1.99, 1.98)),
        rev=rev_df(up7=3, up30=5, dn30=2, dn7=0),
        hist=hist_df([0.03, 0.05, 0.02, 0.07]),  # oldest..newest
    )
    s = snapshot_from_yf("aapl", tk=tk)
    assert s.ticker == "AAPL"
    assert s.eps_fy1 == pytest.approx(8.80)
    assert s.eps_fy1_30d == pytest.approx(8.75)
    assert s.eps_fy1_90d == pytest.approx(8.60)
    assert s.eps_fq1 == pytest.approx(1.97)
    assert s.eps_fq1_60d == pytest.approx(1.99)
    assert (s.up_7d, s.up_30d, s.down_30d, s.down_7d) == (3, 5, 2, 0)
    assert isinstance(s.up_30d, int)
    # surprises: most recent first, so the last row (0.07) leads.
    assert s.surprises[0] == pytest.approx(0.07)
    assert s.surprises[-1] == pytest.approx(0.03)
    assert s.most_accurate_fy1 is None  # not available free


def test_surprises_capped_at_four_and_reversed():
    tk = FakeTicker(hist=hist_df([0.01, 0.02, 0.03, 0.04]))
    s = snapshot_from_yf("X", tk=tk)
    assert s.surprises == pytest.approx([0.04, 0.03, 0.02, 0.01])


def test_case_insensitive_columns():
    rev = rev_df(1, 2, 3, 4)
    rev.columns = ["uplast7days", "UPLAST30DAYS", "downlast30days", "downlast7days"]  # mangled case
    s = snapshot_from_yf("X", tk=FakeTicker(rev=rev))
    assert (s.up_7d, s.up_30d, s.down_30d, s.down_7d) == (1, 2, 3, 4)


def test_missing_sections_are_none_not_crash():
    s = snapshot_from_yf("X", tk=FakeTicker())  # all None
    assert s.ticker == "X"
    assert s.eps_fy1 is None and s.up_30d is None and s.surprises is None


def test_attribute_errors_are_swallowed():
    tk = FakeTicker(
        trend=trend_df((8.8, 8.7, 8.6, 8.5, 8.4), (2.0, 2.0, 2.0, 2.0, 2.0)),
        raise_on=("eps_revisions", "earnings_history"),
    )
    s = snapshot_from_yf("X", tk=tk)
    assert s.eps_fy1 == pytest.approx(8.8)   # trend still mapped
    assert s.up_30d is None                  # failed section neutralized
    assert s.surprises is None


def test_nan_cells_become_none():
    tr = trend_df((8.8, np.nan, 8.6, 8.5, 8.4), (2.0, 2.0, np.nan, 2.0, 2.0))
    s = snapshot_from_yf("X", tk=FakeTicker(trend=tr))
    assert s.eps_fy1_7d is None
    assert s.eps_fq1_30d is None


# --------------------------------------------------------------------------- #
# Universe load + integration into the scorer                                  #
# --------------------------------------------------------------------------- #
def test_load_universe_and_score():
    fakes = {
        "GOOD": FakeTicker(trend=trend_df((5.0, 4.6, 4.5, 4.4, 4.3), (1.3, 1.2, 1.2, 1.1, 1.1)),
                           rev=rev_df(6, 9, 1, 1), hist=hist_df([0.02, 0.04, 0.05, 0.06])),
        "MEH": FakeTicker(trend=trend_df((3.0, 3.0, 3.0, 3.0, 3.0), (1.0, 1.0, 1.0, 1.0, 1.0)),
                          rev=rev_df(3, 3, 3, 3)),
        "BAD": FakeTicker(trend=trend_df((2.0, 2.3, 2.4, 2.5, 2.6), (0.5, 0.6, 0.7, 0.8, 0.9)),
                          rev=rev_df(0, 1, 9, 2), hist=hist_df([-0.04, -0.06, -0.05, -0.09])),
    }
    snaps = load_universe(["GOOD", "MEH", "BAD"], ticker_factory=lambda t: fakes[t])
    assert len(snaps) == 3
    tbl = score_universe(snaps)
    assert tbl.loc["GOOD", "score"] > tbl.loc["MEH", "score"] > tbl.loc["BAD", "score"]
    assert tbl.loc["GOOD", "rank"] <= tbl.loc["BAD", "rank"]


# --------------------------------------------------------------------------- #
# Point-in-time store                                                          #
# --------------------------------------------------------------------------- #
def test_frame_roundtrip_preserves_values():
    tk = FakeTicker(
        trend=trend_df((8.80, 8.76, 8.75, 8.70, 8.60), (1.97, 2.01, 2.00, 1.99, 1.98)),
        rev=rev_df(3, 5, 2, 0), hist=hist_df([0.03, 0.05, 0.02, 0.07]),
    )
    s = snapshot_from_yf("AAPL", tk=tk)
    frame = snapshots_to_frame([s], as_of="2026-08-04")
    assert frame.loc[0, "as_of"] == "2026-08-04"
    back = frame_to_snapshots(frame)[0]
    assert back.ticker == "AAPL"
    assert back.eps_fy1 == pytest.approx(8.80)
    assert (back.up_30d, back.down_30d) == (5, 2)
    assert back.surprises == pytest.approx([0.07, 0.02, 0.05, 0.03])


def test_store_append_dedups_on_date_ticker(tmp_path):
    path = str(tmp_path / "store.csv")
    s = snapshot_from_yf("AAPL", tk=FakeTicker(trend=trend_df((8.8, 8.7, 8.6, 8.5, 8.4), (2, 2, 2, 2, 2))))
    # Day 1
    append_to_store(snapshots_to_frame([s], as_of="2026-08-04"), path)
    # Same day re-run (overwrite), plus a new day.
    store = append_to_store(snapshots_to_frame([s], as_of="2026-08-04"), path)
    store = append_to_store(snapshots_to_frame([s], as_of="2026-08-05"), path)
    assert len(store) == 2  # one row per (as_of, ticker), no dupes
    assert set(store["as_of"]) == {"2026-08-04", "2026-08-05"}
