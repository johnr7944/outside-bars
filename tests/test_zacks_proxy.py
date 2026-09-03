"""Unit tests for the Zacks-Rank proxy scorer.

Run from the repo root (outside_bars_extracted/algotrader):
    python -m pytest tests/ -q
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from algotrader.zacks_proxy import (
    EstimateSnapshot,
    ReconstructedZacksSource,
    Weights,
    assign_ranks,
    raw_agreement,
    raw_magnitude,
    raw_surprise,
    raw_upside,
    score_universe,
)
import pandas as pd


# --------------------------------------------------------------------------- #
# Helpers                                                                      #
# --------------------------------------------------------------------------- #
def snap_with_magnitude(ticker: str, m: float) -> EstimateSnapshot:
    """A snapshot whose ONLY signal is an FY1 consensus drift of exactly `m`."""
    return EstimateSnapshot(ticker=ticker, eps_fy1_60d=1.0, eps_fy1=1.0 + m)


# --------------------------------------------------------------------------- #
# Per-factor sign / behavior                                                   #
# --------------------------------------------------------------------------- #
def test_agreement_sign_from_counts():
    up = EstimateSnapshot("UP", up_30d=8, down_30d=1)
    dn = EstimateSnapshot("DN", up_30d=1, down_30d=8)
    assert raw_agreement(up) > 0
    assert raw_agreement(dn) < 0
    # Perfectly one-sided saturates toward +/-1.
    assert raw_agreement(EstimateSnapshot("ALLUP", up_30d=10, down_30d=0)) == pytest.approx(1.0)


def test_agreement_recency_tilt():
    # Same 30d balance, but 7d flips negative -> blended score drops vs no-7d case.
    base = EstimateSnapshot("B", up_30d=6, down_30d=4)
    with7 = EstimateSnapshot("B7", up_30d=6, down_30d=4, up_7d=1, down_7d=5)
    assert raw_agreement(with7) < raw_agreement(base)


def test_agreement_fallback_to_drift_when_no_counts():
    up = EstimateSnapshot("U", eps_fy1_30d=2.0, eps_fy1=2.2)   # rising consensus
    dn = EstimateSnapshot("D", eps_fy1_30d=2.0, eps_fy1=1.8)   # falling consensus
    assert raw_agreement(up) == 1.0
    assert raw_agreement(dn) == -1.0


def test_agreement_missing_returns_nan():
    assert math.isnan(raw_agreement(EstimateSnapshot("X")))


def test_magnitude_sign_and_scale():
    assert raw_magnitude(snap_with_magnitude("A", 0.10)) == pytest.approx(0.10)
    assert raw_magnitude(snap_with_magnitude("B", -0.10)) == pytest.approx(-0.10)


def test_magnitude_handles_negative_estimates():
    # A loss shrinking toward zero (-2.0 -> -1.0) is an IMPROVEMENT: positive.
    s = EstimateSnapshot("LOSS", eps_fy1_60d=-2.0, eps_fy1=-1.0)
    assert raw_magnitude(s) == pytest.approx(0.5)  # (-1 - -2)/|−2| = +0.5
    # A loss deepening (-2.0 -> -3.0) is deterioration: negative.
    s2 = EstimateSnapshot("WORSE", eps_fy1_60d=-2.0, eps_fy1=-3.0)
    assert raw_magnitude(s2) == pytest.approx(-0.5)


def test_magnitude_blends_fy1_and_fq1():
    s = EstimateSnapshot("BL", eps_fy1_60d=1.0, eps_fy1=1.10,  # FY1 drift +0.10, w=0.6
                          eps_fq1_30d=1.0, eps_fq1=1.20)       # FQ1 drift +0.20, w=0.4
    assert raw_magnitude(s) == pytest.approx(0.6 * 0.10 + 0.4 * 0.20)


def test_zero_denominator_is_missing_not_infinite():
    assert math.isnan(raw_magnitude(EstimateSnapshot("Z", eps_fy1_60d=0.0, eps_fy1=1.0)))


def test_upside_sign():
    hi = EstimateSnapshot("HI", eps_fy1=2.0, most_accurate_fy1=2.2)  # most-accurate above consensus
    lo = EstimateSnapshot("LO", eps_fy1=2.0, most_accurate_fy1=1.8)
    assert raw_upside(hi) > 0
    assert raw_upside(lo) < 0


def test_surprise_recency_weighting():
    # Most recent first; recent positive should dominate an older negative.
    recent_good = raw_surprise(EstimateSnapshot("RG", surprises=[0.10, -0.10, -0.10]))
    recent_bad = raw_surprise(EstimateSnapshot("RB", surprises=[-0.10, 0.10, 0.10]))
    assert recent_good > 0
    assert recent_bad < 0
    assert math.isnan(raw_surprise(EstimateSnapshot("NONE")))


def test_surprise_caps_near_zero_estimate_blowups():
    # An 830% "surprise" (near-zero estimate denominator) must not dominate; it is
    # clipped to the cap, so a single huge value can't exceed +/-1.0.
    capped = raw_surprise(EstimateSnapshot("BLOW", surprises=[8.33]))
    assert capped == pytest.approx(1.0)
    # A realistic 6% surprise is untouched.
    assert raw_surprise(EstimateSnapshot("OK", surprises=[0.06])) == pytest.approx(0.06)


# --------------------------------------------------------------------------- #
# Cross-sectional scoring / ranking                                            #
# --------------------------------------------------------------------------- #
def test_score_orders_by_revision_strength():
    # A clean gradient: strongest upward revision should score highest and get the
    # best (lowest) rank; strongest deterioration the worst.
    ms = [0.30, 0.20, 0.12, 0.06, 0.02, 0.0, -0.02, -0.06, -0.12, -0.20, -0.30]
    snaps = [snap_with_magnitude(f"T{i:02d}", m) for i, m in enumerate(ms)]
    tbl = score_universe(snaps)
    # score must be monotonic in the underlying magnitude.
    ordered = tbl.sort_values("magnitude", ascending=False)
    assert list(ordered["score"]) == sorted(ordered["score"], reverse=True)
    # Best name has the top rank available on this size; worst is strictly worse.
    best = tbl.loc["T00"]   # m = +0.30
    worst = tbl.loc["T10"]  # m = -0.30
    assert best["rank"] <= 2
    # Rank 5 (bottom 5%) is unreachable on an 11-name universe (lowest pct ~0.09),
    # so the worst name lands in {4, 5}; what matters is it is strictly worse.
    assert worst["rank"] >= 4
    assert best["rank"] < worst["rank"]


def test_weights_shift_the_ranking():
    # Name A: strong agreement, weak magnitude. Name B: opposite. Re-weighting the
    # factors should be able to flip which one ranks higher.
    snaps = [
        EstimateSnapshot("A", up_30d=10, down_30d=0, eps_fy1_60d=1.0, eps_fy1=1.01),
        EstimateSnapshot("B", up_30d=5, down_30d=5, eps_fy1_60d=1.0, eps_fy1=1.30),
        EstimateSnapshot("C", up_30d=5, down_30d=5, eps_fy1_60d=1.0, eps_fy1=1.0),
    ]
    agree_heavy = score_universe(snaps, Weights(agreement=1, magnitude=0, upside=0, surprise=0))
    mag_heavy = score_universe(snaps, Weights(agreement=0, magnitude=1, upside=0, surprise=0))
    assert agree_heavy.loc["A", "score"] > agree_heavy.loc["B", "score"]
    assert mag_heavy.loc["B", "score"] > mag_heavy.loc["A", "score"]


def test_rank_distribution_matches_zacks_shape():
    # 200 unique monotonic scores -> buckets should approximate 5/15/60/15/5.
    snaps = [snap_with_magnitude(f"N{i:03d}", (i - 100) / 100.0) for i in range(200)]
    tbl = score_universe(snaps)
    counts = tbl["rank"].value_counts().to_dict()
    assert counts.get(1, 0) == pytest.approx(10, abs=3)   # ~5%
    assert counts.get(2, 0) == pytest.approx(30, abs=5)   # ~15%
    assert counts.get(3, 0) == pytest.approx(120, abs=8)  # ~60%
    assert counts.get(4, 0) == pytest.approx(30, abs=5)   # ~15%
    assert counts.get(5, 0) == pytest.approx(10, abs=3)   # ~5%
    # Ranking must be monotonic in score: no higher-scored name gets a worse rank.
    s = tbl.sort_values("score", ascending=False)["rank"].values
    assert all(s[i] <= s[i + 1] for i in range(len(s) - 1))


def test_assign_ranks_direct():
    scores = pd.Series({t: float(v) for t, v in [("a", 5), ("b", 4), ("c", 3), ("d", 2), ("e", 1)]})
    ranks = assign_ranks(scores)
    assert ranks["a"] < ranks["e"]  # highest score -> best rank


# --------------------------------------------------------------------------- #
# Edge cases / robustness                                                      #
# --------------------------------------------------------------------------- #
def test_empty_universe():
    tbl = score_universe([])
    assert tbl.empty
    assert "rank" in tbl.columns


def test_single_name_is_neutral_not_crash():
    # No cross-section to standardize against -> neutral z (0) -> score 0, no
    # exception. The percentile of a lone name is degenerate (100th pct -> rank 1);
    # what we assert is that the SCORE is neutral and the rank is valid.
    tbl = score_universe([snap_with_magnitude("SOLO", 0.25)])
    assert len(tbl) == 1
    assert tbl.loc["SOLO", "score"] == 0.0
    assert int(tbl.loc["SOLO", "rank"]) in {1, 2, 3, 4, 5}


def test_factor_entirely_missing_across_universe():
    # No surprise data anywhere: surprise_z must be all-zero, not NaN, and must not
    # blow up the composite.
    snaps = [snap_with_magnitude(f"T{i}", m) for i, m in enumerate([0.2, 0.0, -0.2])]
    tbl = score_universe(snaps)
    assert (tbl["surprise_z"] == 0).all()
    assert tbl["score"].notna().all()


def test_partial_missing_name_still_ranked():
    # One fully-populated name, one with only agreement. Both must appear with a rank.
    snaps = [
        EstimateSnapshot("FULL", up_30d=9, down_30d=1, eps_fy1_60d=1.0, eps_fy1=1.2,
                         most_accurate_fy1=1.3, surprises=[0.05, 0.03]),
        EstimateSnapshot("THIN", up_30d=1, down_30d=9),
        EstimateSnapshot("MID", up_30d=5, down_30d=5),
    ]
    tbl = score_universe(snaps)
    assert set(tbl.index) == {"FULL", "THIN", "MID"}
    assert tbl["rank"].notna().all()
    assert tbl.loc["FULL", "score"] > tbl.loc["THIN", "score"]


def test_bad_weights_raise():
    with pytest.raises(ValueError):
        score_universe([snap_with_magnitude("A", 0.1)],
                       Weights(agreement=0, magnitude=0, upside=0, surprise=0))


# --------------------------------------------------------------------------- #
# Adapter                                                                      #
# --------------------------------------------------------------------------- #
def test_reconstructed_source_rank_lookup():
    snaps = [snap_with_magnitude(f"T{i:02d}", m)
             for i, m in enumerate([0.3, 0.1, 0.0, -0.1, -0.3])]
    src = ReconstructedZacksSource(snaps)
    assert src.rank("T00") is not None
    assert src.rank("t00") == src.rank("T00")      # case-insensitive
    assert src.rank("NOPE") is None                # unknown ticker
    assert src.rank("T00") <= src.rank("T04")      # best-revision name ranks better
