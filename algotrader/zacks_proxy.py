"""Reconstruct a Zacks-Rank-style score from earnings-estimate-revision inputs.

WHY THIS EXISTS
---------------
The published Zacks Rank is *reactive*: it is a lagged transform of trailing
estimate-revision data, updated weekly, and (per 40 years of tape-watching) it
flips late — often after a name has already moved 20-30%. The subscriber crowd
trades the published rank, so the rank change is a datable, mechanical event.

If we can reconstruct the rank from its *inputs* (estimate revisions, which
update daily and are gettable), we can compute today's rank a beat BEFORE Zacks
publishes it — i.e. front-run the crowd flow. This module is that reconstruction.
It is deliberately transparent and data-source-agnostic: the input schema mirrors
the fields yfinance / FMP / Finnhub all expose, so any feed swaps in unchanged.

THE FOUR ZACKS FACTORS (what we approximate)
--------------------------------------------
1. Agreement  — are analysts revising in the SAME direction, and how one-sided.
2. Magnitude  — the SIZE of the recent change to the consensus estimate.
3. Upside     — the most-accurate analyst's estimate vs the consensus (a lead).
4. Surprise   — the recent earnings-surprise pattern.

Zacks does not publish the exact weights; revision Agreement + Magnitude are the
documented dominant drivers, so they carry the most weight by default. Everything
here is parameterized so we can tune/learn weights against realized forward
returns later.

The composite is CROSS-SECTIONAL: each raw factor is winsorized and z-scored
across the whole universe on a given date, the z-scores are weighted and summed,
and names are bucketed into ranks 1..5 using Zacks' own 5/15/60/15/5 distribution
(1 = Strong Buy = top 5%). Ranking a single name is meaningless — you must score
the universe together, which is exactly the shape the eventual backtest needs.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------- #
# Input schema — one point-in-time snapshot per ticker.                        #
# Field names mirror common vendor payloads (yfinance eps_trend / eps_revisions,
# FMP analyst-estimates, Finnhub estimates) so a loader is a thin field mapping.
# All fields optional: a real feed will have gaps, and each factor degrades to
# "neutral" (z = 0) for names missing its inputs rather than dropping the name.
# --------------------------------------------------------------------------- #
@dataclass
class EstimateSnapshot:
    ticker: str

    # Consensus EPS estimate for the current fiscal YEAR (FY1): value now and at
    # trailing lookbacks. Drives the Magnitude factor (drift of the consensus).
    eps_fy1: float | None = None
    eps_fy1_7d: float | None = None
    eps_fy1_30d: float | None = None
    eps_fy1_60d: float | None = None
    eps_fy1_90d: float | None = None

    # Same for the current fiscal QUARTER (FQ1). Quarter numbers move faster and
    # matter more into an earnings date; blended into Magnitude.
    eps_fq1: float | None = None
    eps_fq1_30d: float | None = None
    eps_fq1_60d: float | None = None

    # Revision COUNTS over trailing windows: how many analysts revised up vs down.
    # Drives the Agreement factor. (yfinance eps_revisions: up/downLast7/30days.)
    up_7d: int | None = None
    down_7d: int | None = None
    up_30d: int | None = None
    down_30d: int | None = None

    # Most-accurate analyst's FY1 estimate vs consensus — the Upside factor.
    most_accurate_fy1: float | None = None

    # Recent earnings surprises as fractions (actual - est) / |est|, MOST RECENT
    # FIRST. Drives the Surprise factor.
    surprises: Sequence[float] | None = None


@dataclass
class Weights:
    """Relative weights of the four factors in the composite. Normalized at use,
    so absolute magnitudes don't matter — only ratios. Defaults lean on revision
    agreement + magnitude, the documented dominant Zacks drivers."""
    agreement: float = 0.35
    magnitude: float = 0.35
    upside: float = 0.15
    surprise: float = 0.15


DEFAULT_WEIGHTS = Weights()

# Zacks rank distribution: cumulative-from-the-top percentile cutoffs.
# Rank 1 = top 5%, 2 = next 15%, 3 = middle 60%, 4 = next 15%, 5 = bottom 5%.
_RANK_CUTOFFS = [(0.95, 1), (0.80, 2), (0.20, 3), (0.05, 4)]  # else -> 5


# --------------------------------------------------------------------------- #
# Per-ticker raw factor computations. Each returns a float or np.nan (missing). #
# Sign convention throughout: HIGHER = more bullish.                           #
# --------------------------------------------------------------------------- #
def _pct_change(new: float | None, old: float | None) -> float:
    """(new - old) / |old|. Using |old| keeps the sign of the numerator, so it
    behaves correctly through negative estimates (a loss shrinking toward zero
    reads as an improvement). np.nan if either side missing or old == 0."""
    if new is None or old is None:
        return np.nan
    if old == 0:
        return np.nan
    return (new - old) / abs(old)


def raw_agreement(s: EstimateSnapshot) -> float:
    """Net revision balance in [-1, 1]: (up - down) / (up + down), blending the
    30-day window (primary) with the 7-day (recency tilt). Falls back to the sign
    of consensus drift if no counts are present."""
    parts, wts = [], []
    for up, down, w in ((s.up_30d, s.down_30d, 0.6), (s.up_7d, s.down_7d, 0.4)):
        if up is None or down is None:
            continue
        tot = up + down
        if tot <= 0:
            continue
        parts.append((up - down) / tot)
        wts.append(w)
    if parts:
        return float(np.average(parts, weights=wts))
    # Fallback: no explicit counts — infer direction from FY1 consensus drift.
    drift = _pct_change(s.eps_fy1, s.eps_fy1_30d)
    if np.isnan(drift):
        return np.nan
    return float(np.sign(drift))


def raw_magnitude(s: EstimateSnapshot) -> float:
    """Size of the recent consensus revision. FY1 60-day drift (primary) blended
    with FQ1 30-day drift. Raw ratio; cross-sectional z-scoring handles scale."""
    parts, wts = [], []
    fy1 = _pct_change(s.eps_fy1, s.eps_fy1_60d)
    if not np.isnan(fy1):
        parts.append(fy1); wts.append(0.6)
    fq1 = _pct_change(s.eps_fq1, s.eps_fq1_30d)
    if not np.isnan(fq1):
        parts.append(fq1); wts.append(0.4)
    if not parts:
        return np.nan
    return float(np.average(parts, weights=wts))


def raw_upside(s: EstimateSnapshot) -> float:
    """(most-accurate FY1 - consensus FY1) / |consensus|. A most-accurate estimate
    above consensus signals the consensus is likely to be revised up."""
    return _pct_change(s.most_accurate_fy1, s.eps_fy1)


# A surprise "fraction" is (actual - est) / |est|. When a consensus estimate sits
# near zero, a trivial absolute beat produces an absurd fraction (e.g. 8.3 = 830%).
# Those are denominator artifacts, not signal, so each surprise is clipped to a sane
# band before averaging. |surprise| > 100% essentially never reflects real news.
SURPRISE_CAP = 1.0


def raw_surprise(s: EstimateSnapshot) -> float:
    """Recency-weighted average of recent surprise fractions (most recent first),
    each clipped to +/-SURPRISE_CAP to defuse near-zero-estimate blowups."""
    if not s.surprises:
        return np.nan
    vals = [float(np.clip(v, -SURPRISE_CAP, SURPRISE_CAP))
            for v in s.surprises if v is not None and not np.isnan(v)]
    if not vals:
        return np.nan
    w = np.array([0.5 ** i for i in range(len(vals))], dtype=float)  # geometric decay
    return float(np.average(vals, weights=w))


# --------------------------------------------------------------------------- #
# Cross-sectional standardization.                                             #
# --------------------------------------------------------------------------- #
def _winsorize(x: pd.Series, lo: float = 0.02, hi: float = 0.98) -> pd.Series:
    finite = x.dropna()
    if len(finite) < 5:  # too few to clip meaningfully
        return x
    ql, qh = finite.quantile(lo), finite.quantile(hi)
    return x.clip(lower=ql, upper=qh)


def _zscore(x: pd.Series) -> pd.Series:
    """Standardize finite values to mean 0 / std 1; missing -> 0 (neutral).
    Degenerate universes (fewer than 2 finite values, or zero variance) -> all 0."""
    finite = x.dropna()
    if len(finite) < 2:
        return pd.Series(0.0, index=x.index)
    mu, sd = finite.mean(), finite.std(ddof=0)
    if sd == 0 or np.isnan(sd):
        return pd.Series(0.0, index=x.index)
    return ((x - mu) / sd).fillna(0.0)


def assign_ranks(scores: pd.Series) -> pd.Series:
    """Bucket composite scores into Zacks ranks 1..5 by cross-sectional percentile
    (1 = best = top 5%). Higher score -> better rank."""
    pct = scores.rank(pct=True, method="average")  # 1.0 = highest score
    out = pd.Series(5, index=scores.index, dtype=int)
    # Apply from the loosest cutoff to the tightest so higher ranks overwrite.
    for lo, rank in reversed(_RANK_CUTOFFS):  # (0.05,4),(0.20,3),(0.80,2),(0.95,1)
        out[pct > lo] = rank
    return out


# --------------------------------------------------------------------------- #
# Public entry point.                                                          #
# --------------------------------------------------------------------------- #
FACTOR_COLS = ["agreement", "magnitude", "upside", "surprise"]


def score_universe(
    snapshots: Iterable[EstimateSnapshot],
    weights: Weights = DEFAULT_WEIGHTS,
) -> pd.DataFrame:
    """Score a universe snapshot and return a DataFrame indexed by ticker with:
        agreement/magnitude/upside/surprise  — raw factor values (np.nan if missing)
        *_z                                   — winsorized cross-sectional z-scores
        score                                 — weighted composite of the z-scores
        pct                                   — score percentile (1.0 = best)
        rank                                  — Zacks-style bucket 1..5 (1 = best)
    Sorted best-rank-first. Ranking is only meaningful across a universe, so pass
    the whole cross-section for a given date at once."""
    rows = list(snapshots)
    if not rows:
        return pd.DataFrame(
            columns=FACTOR_COLS + [f"{c}_z" for c in FACTOR_COLS] + ["score", "pct", "rank"]
        )

    raw = pd.DataFrame(
        {
            "ticker": [r.ticker for r in rows],
            "agreement": [raw_agreement(r) for r in rows],
            "magnitude": [raw_magnitude(r) for r in rows],
            "upside": [raw_upside(r) for r in rows],
            "surprise": [raw_surprise(r) for r in rows],
        }
    ).set_index("ticker")

    w = np.array([weights.agreement, weights.magnitude, weights.upside, weights.surprise], dtype=float)
    wsum = w.sum()
    if wsum <= 0:
        raise ValueError("weights must sum to a positive number")
    w = w / wsum

    score = pd.Series(0.0, index=raw.index)
    for col, wi in zip(FACTOR_COLS, w):
        z = _zscore(_winsorize(raw[col]))
        raw[f"{col}_z"] = z
        score = score + wi * z

    raw["score"] = score
    raw["pct"] = score.rank(pct=True, method="average")
    raw["rank"] = assign_ranks(score)
    return raw.sort_values("score", ascending=False)


class ReconstructedZacksSource:
    """Adapter exposing the repo's ZacksSource-style `.rank(ticker)` on top of a
    reconstructed universe score, so it can slot into the existing screen pipeline
    in place of the (lagging) published-rank sources. Score the universe once, then
    look ranks up by ticker. Call `refresh()` when new snapshots arrive."""

    def __init__(self, snapshots: Iterable[EstimateSnapshot] | None = None,
                 weights: Weights = DEFAULT_WEIGHTS):
        self.weights = weights
        self._table: pd.DataFrame = pd.DataFrame()
        if snapshots is not None:
            self.refresh(snapshots)

    def refresh(self, snapshots: Iterable[EstimateSnapshot]) -> pd.DataFrame:
        self._table = score_universe(snapshots, self.weights)
        return self._table

    def rank(self, ticker: str) -> int | None:
        t = ticker.upper().strip()
        if self._table.empty or t not in self._table.index:
            return None
        return int(self._table.loc[t, "rank"])
