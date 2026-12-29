"""Daily scanner for recent 50/200-session Golden Cross events."""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from data.data_loader import getActiveTickers
from data.indicators import calculateGoldenCross, calculateVolumeSma
from jobs.common import fetch_price_history, get_supabase_client

logger = logging.getLogger(__name__)
TABLE_NAME = "golden_cross_signals"
LOOKBACK_SESSIONS = 5
HISTORY_SESSIONS = 300


def _finite_or_none(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def build_recent_cross_records(
    ticker: str,
    history: pd.DataFrame,
    scanned_at: datetime | None = None,
) -> list[dict[str, Any]]:
    """Build persisted records for crosses in the latest five trading bars."""
    if len(history) < 201:
        return []
    ordered = history.sort_values("price_date").drop_duplicates("price_date").reset_index(drop=True)
    if len(ordered) < 201:
        return []

    indicators = calculateGoldenCross(
        ordered, short_period=50, long_period=200,
        lookback_sessions=LOOKBACK_SESSIONS,
    )
    recent = indicators.tail(LOOKBACK_SESSIONS)
    cross_positions = np.flatnonzero(recent["golden_cross"].to_numpy(dtype=bool))
    if len(cross_positions) == 0:
        return []

    latest = indicators.iloc[-1]
    latest_date = pd.Timestamp(latest["price_date"]).date().isoformat()
    latest_close = _finite_or_none(latest["close"])
    sma50 = _finite_or_none(latest["sma50"])
    sma200 = _finite_or_none(latest["sma200"])
    spread = _finite_or_none(latest["sma_spread_pct"])
    distance = (
        _finite_or_none((latest_close / sma200 - 1) * 100)
        if latest_close is not None and sma200 not in (None, 0) else None
    )

    closes = pd.to_numeric(indicators["close"], errors="coerce")
    return_52w = None
    if len(closes) >= 253 and _finite_or_none(closes.iloc[-253]) not in (None, 0):
        return_52w = _finite_or_none((closes.iloc[-1] / closes.iloc[-253] - 1) * 100)

    if "volume" in indicators.columns:
        volume_sma = calculateVolumeSma(
            pd.to_numeric(indicators["volume"], errors="coerce"), 20
        )
        latest_volume_sma = _finite_or_none(volume_sma.iloc[-1])
    else:
        latest_volume_sma = None
    latest_volume = _finite_or_none(latest.get("volume"))
    volume_ratio = (
        _finite_or_none(latest_volume / latest_volume_sma)
        if latest_volume is not None and latest_volume_sma not in (None, 0) else None
    )
    is_active = bool(latest["sma50"] > latest["sma200"])
    scan_timestamp = (scanned_at or datetime.now(timezone.utc)).isoformat()

    records: list[dict[str, Any]] = []
    for position in cross_positions:
        cross_row = recent.iloc[int(position)]
        cross_date = pd.Timestamp(cross_row["price_date"]).date().isoformat()
        sessions_since = len(indicators) - 1 - int(recent.index[int(position)])
        records.append({
            "ticker": str(ticker).strip().upper(),
            "cross_date": cross_date,
            "scan_date": latest_date,
            "sessions_since_cross": int(sessions_since),
            "close": latest_close,
            "sma50": sma50,
            "sma200": sma200,
            "spread_pct": spread,
            "distance_from_sma200_pct": distance,
            "return_52w_pct": return_52w,
            "volume": int(latest_volume) if latest_volume is not None else None,
            "volume_sma20": latest_volume_sma,
            "volume_ratio_20": volume_ratio,
            "is_recent": True,
            "is_active": is_active,
            "scanned_at": scan_timestamp,
        })
    return records


def run_scan(client=None) -> dict[str, int]:
    """Scan the active configured universe and persist current recent events."""
    client = client or get_supabase_client()
    tickers = [ticker for ticker in getActiveTickers(client) if ticker.upper() != "SPY"]
    records: list[dict[str, Any]] = []
    skipped_short_history = 0
    scan_timestamp = datetime.now(timezone.utc)

    # Do not clear the previous successful snapshot if any ticker read fails.
    for ticker in tickers:
        try:
            history = fetch_price_history(client, ticker, limit=HISTORY_SESSIONS)
        except RuntimeError as exc:
            if "No price history found" in str(exc):
                logger.warning("%s: no price history; skipped", ticker)
                skipped_short_history += 1
                continue
            raise
        if len(history) < 201:
            skipped_short_history += 1
            continue
        records.extend(build_recent_cross_records(ticker, history, scanned_at=scan_timestamp))

    # Upsert the current snapshot first. If this succeeds, then expire only
    # older snapshots; an upsert failure therefore never blanks the dashboard.
    if records:
        client.table(TABLE_NAME).upsert(
            records, on_conflict="ticker,cross_date"
        ).execute()
    client.table(TABLE_NAME).update({"is_recent": False}).eq("is_recent", True).lt(
        "scanned_at", scan_timestamp.isoformat()
    ).execute()

    result = {
        "tickers_scanned": len(tickers),
        "cross_events_recent": len(records),
        "tickers_without_200_sessions": skipped_short_history,
    }
    logger.info("Golden Cross scan completed: %s", result)
    return result


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run_scan()


if __name__ == "__main__":
    main()
