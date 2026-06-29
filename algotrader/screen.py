"""Combine the data sources into a ranked candidate universe.

Pipeline: Finviz screen -> attach Zacks Rank -> keep Rank <= cfg.zacks_max_rank
-> return tickers (best rank first). This is the 'what to own' decision; risk.py
decides 'how much' and the broker decides 'how to get there'.
"""
from __future__ import annotations
import logging
import pandas as pd
from .config import Config
from .sources import FinvizSource, ZacksSource

log = logging.getLogger("screen")


def build_candidates(cfg: Config, finviz: FinvizSource,
                     zacks: ZacksSource | None) -> pd.DataFrame:
    df = finviz.screen().copy()
    if df.empty or "Ticker" not in df.columns:
        log.warning("Finviz screen returned no tickers")
        return pd.DataFrame(columns=["Ticker", "zacks_rank"])

    if cfg.zacks_enabled and zacks is not None:
        df["zacks_rank"] = [zacks.rank(t) for t in df["Ticker"]]
        before = len(df)
        df = df[df["zacks_rank"].notna() & (df["zacks_rank"] <= cfg.zacks_max_rank)]
        df = df.sort_values("zacks_rank", kind="stable")
        log.info("Zacks filter (<=%d): %d -> %d names",
                 cfg.zacks_max_rank, before, len(df))
    else:
        df["zacks_rank"] = pd.NA

    return df.reset_index(drop=True)
