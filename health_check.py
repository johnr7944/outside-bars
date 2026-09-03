"""Self-contained health check for the estimate-accrual store. Runs on the droplet
right after the daily accrual; writes a glanceable report so a silent failure can't
quietly eat weeks of data while nobody is watching.

Writes:
  data/health_report.txt   overwritten each run — the current status at a glance
  data/health_history.log  one appended line per run — the trend over time

Flags STALE if the newest capture is older than the last weekday (i.e. a scheduled
run was missed). Exit code 2 on any problem so cron mail / logs can catch it.

    python health_check.py
"""
from __future__ import annotations

import datetime as dt
import json
import sys

import pandas as pd

STORE = "data/estimates_store.csv"
REPORT = "data/health_report.txt"
HISTORY = "data/health_history.log"


def _populated(row) -> bool:
    if pd.notna(row.get("eps_fy1")) or pd.notna(row.get("up_30d")):
        return True
    s = row.get("surprises")
    return isinstance(s, str) and s not in ("", "[]")


def _last_expected_weekday(today: dt.date) -> dt.date:
    """Most recent weekday on/before today (accrual runs Mon-Fri)."""
    d = today
    while d.weekday() >= 5:  # Sat=5, Sun=6
        d -= dt.timedelta(days=1)
    return d


def main() -> int:
    now = dt.datetime.now(dt.timezone.utc)
    today = now.date()
    lines: list[str] = []
    ok = True

    try:
        df = pd.read_csv(STORE)
    except FileNotFoundError:
        report = f"NO STORE FILE at {STORE} as of {now:%Y-%m-%d %H:%M} UTC — accrual has never succeeded."
        _write(REPORT, report)
        print(report)
        return 2

    dates = sorted(df["as_of"].astype(str).unique())
    latest = dates[-1]
    latest_rows = df[df["as_of"].astype(str) == latest]
    populated = int(latest_rows.apply(_populated, axis=1).sum())
    cover = 100.0 * populated / max(len(latest_rows), 1)

    # Staleness: is the newest capture at least as recent as the last weekday?
    latest_date = dt.date.fromisoformat(latest)
    expected = _last_expected_weekday(today)
    stale_days = (expected - latest_date).days
    if stale_days > 0:
        ok = False
        status = f"STALE — newest capture {latest} is {stale_days} weekday(s) behind (expected >= {expected})"
    elif cover < 50:
        ok = False
        status = f"LOW COVERAGE — only {cover:.0f}% of names populated on {latest}"
    else:
        status = "OK"

    # Coverage over the last few dates (trend).
    recent = []
    for d in dates[-5:]:
        rows = df[df["as_of"].astype(str) == d]
        pop = int(rows.apply(_populated, axis=1).sum())
        recent.append(f"{d}:{100.0*pop/max(len(rows),1):.0f}%")

    lines.append(f"ESTIMATE ACCRUAL HEALTH — generated {now:%Y-%m-%d %H:%M} UTC")
    lines.append(f"Store: {STORE}")
    lines.append(f"Dates captured: {len(dates)}  ({dates[0]} .. {latest})")
    lines.append(f"Latest: {latest}  rows={len(latest_rows)}  populated={populated} ({cover:.0f}%)")
    lines.append(f"Recent coverage: {'  '.join(recent)}")
    lines.append(f"STATUS: {status}")
    report = "\n".join(lines)
    _write(REPORT, report)

    hist = {"ts": now.isoformat(), "latest": latest, "dates": len(dates),
            "rows": len(latest_rows), "populated": populated, "cover_pct": round(cover, 1),
            "status": "OK" if ok else status.split(" —")[0]}
    with open(HISTORY, "a") as f:
        f.write(json.dumps(hist) + "\n")

    print(report)
    return 0 if ok else 2


def _write(path: str, text: str) -> None:
    with open(path, "w") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    sys.exit(main())
