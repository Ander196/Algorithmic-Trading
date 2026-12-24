"""One-off, point-in-time S&P 500 missing-session backfill.

Separate from the daily ingestion workflow. Dry-run is the default.
Only XNYS sessions inside historical membership windows are considered.
Existing (ticker, price_date) rows are never updated.
"""
from __future__ import annotations

import argparse
import logging
import time
from datetime import date, datetime, time as datetime_time, timedelta, timezone
from pathlib import Path

import exchange_calendars as xcals
import pandas as pd

from data.data_loader_historical import fetchPriceData, getSupabaseClient
from data.sp500_universe import get_sp500_price_periods, get_sp500_tickers

logger = logging.getLogger(__name__)
BACKFILL_START = date(2010, 1, 1)
PAGE_SIZE = 1_000
INSERT_BATCH_SIZE = 500
MAX_SESSIONS_PER_REQUEST = 252
REPORT_PATH = Path("reports/sp500_pit_backfill")


def _date_text(value: date) -> str:
    return value.isoformat()


def _get_existing_stock_tickers(client) -> set[str]:
    tickers: set[str] = set()
    offset = 0
    while True:
        response = (
            client.table("stocks").select("ticker").order("ticker")
            .range(offset, offset + PAGE_SIZE - 1).execute()
        )
        rows = response.data or []
        tickers.update(
            str(row["ticker"]).strip().upper()
            for row in rows if row.get("ticker")
        )
        if len(rows) < PAGE_SIZE:
            return tickers
        offset += PAGE_SIZE


def _get_existing_price_dates(client, ticker: str, end_exclusive: date) -> set[date]:
    dates: set[date] = set()
    offset = 0
    while True:
        response = (
            client.table("stock_prices").select("price_date")
            .eq("ticker", ticker)
            .gte("price_date", _date_text(BACKFILL_START))
            .lt("price_date", _date_text(end_exclusive))
            .order("price_date")
            .range(offset, offset + PAGE_SIZE - 1).execute()
        )
        rows = response.data or []
        dates.update(date.fromisoformat(row["price_date"]) for row in rows)
        if len(rows) < PAGE_SIZE:
            return dates
        offset += PAGE_SIZE


def _membership_sessions(calendar, ticker: str, end_exclusive: date) -> list[date]:
    expected: set[date] = set()
    for period in get_sp500_price_periods(ticker):
        start = max(BACKFILL_START, period.start_date)
        end = min(period.end_date_exclusive or end_exclusive, end_exclusive)
        if start >= end:
            continue
        sessions = calendar.sessions_in_range(
            pd.Timestamp(start), pd.Timestamp(end - timedelta(days=1))
        )
        expected.update(session.date() for session in sessions)
    return sorted(expected)


def _missing_blocks(sessions: list[date], existing: set[date]) -> list[list[date]]:
    blocks: list[list[date]] = []
    current: list[date] = []
    for session in sessions:
        if session in existing:
            if current:
                blocks.append(current)
                current = []
        else:
            current.append(session)
    if current:
        blocks.append(current)
    return blocks


def _chunk_sessions(
    sessions: list[date], max_sessions: int = MAX_SESSIONS_PER_REQUEST
) -> list[list[date]]:
    if max_sessions <= 0:
        raise ValueError("max_sessions must be positive")
    return [
        sessions[i:i + max_sessions]
        for i in range(0, len(sessions), max_sessions)
    ]


def _fetch_missing_rows(ticker: str, missing_sessions: list[date]) -> tuple[pd.DataFrame, int]:
    requested = set(missing_sessions)
    if not requested:
        return pd.DataFrame(), 0

    first, last = min(requested), max(requested)
    start_dt = datetime.combine(first, datetime_time.min).replace(tzinfo=timezone.utc)
    end_dt = datetime.combine(
        last + timedelta(days=1), datetime_time.min
    ).replace(tzinfo=timezone.utc)

    frame = fetchPriceData(
        ticker, startDate=start_dt, endDate=end_dt, diagnostic=True
    )
    if frame is None or frame.empty:
        return pd.DataFrame(), len(requested)

    frame = frame.copy()
    frame["price_date"] = pd.to_datetime(frame["price_date"], errors="coerce").dt.date
    frame = frame.loc[frame["price_date"].isin(requested)].copy()
    unavailable = len(requested) - frame["price_date"].nunique()
    frame["price_date"] = frame["price_date"].map(_date_text)
    return frame, unavailable


def _insert_without_overwrite(client, ticker: str, frame: pd.DataFrame) -> int:
    if frame is None or frame.empty:
        return 0

    now = datetime.now(timezone.utc).isoformat()
    records = []
    for row in frame.to_dict("records"):
        close = float(row["close"])
        records.append({
            "ticker": ticker,
            "price_date": str(row["price_date"]),
            "open": float(row["open"]),
            "high": float(row["high"]),
            "low": float(row["low"]),
            "close": close,
            "adj_close": (
                float(row["adj_close"])
                if pd.notna(row.get("adj_close")) else close
            ),
            "volume": int(row["volume"]),
            "inserted_at": now,
        })

    inserted = 0
    for offset in range(0, len(records), INSERT_BATCH_SIZE):
        response = (
            client.table("stock_prices")
            .upsert(
                records[offset:offset + INSERT_BATCH_SIZE],
                on_conflict="ticker,price_date",
                ignore_duplicates=True,
            ).execute()
        )
        inserted += len(response.data or [])
    return inserted


def backfill(
    *, execute: bool = False, only_ticker: str | None = None,
    max_tickers: int | None = None, delay_seconds: float = 0.15,
    max_sessions_per_request: int = MAX_SESSIONS_PER_REQUEST,
) -> pd.DataFrame:
    if max_sessions_per_request <= 0:
        raise ValueError("max_sessions_per_request must be positive")

    client = getSupabaseClient()
    calendar = xcals.get_calendar("XNYS")
    # Exclude today so no partial daily candle is considered missing.
    end_exclusive = datetime.now(timezone.utc).date()
    catalog_tickers = _get_existing_stock_tickers(client)
    tickers = get_sp500_tickers()

    if only_ticker:
        normalized = only_ticker.strip().upper()
        if normalized not in set(tickers):
            raise ValueError(f"{normalized} is not in the PIT S&P 500 membership catalog")
        tickers = [normalized]
    if max_tickers is not None:
        tickers = tickers[:max_tickers]

    rows: list[dict[str, object]] = []
    print(
        f"Mode={'EXECUTE' if execute else 'DRY RUN'}; "
        f"period=[{BACKFILL_START}, {end_exclusive}); tickers={len(tickers)}; "
        f"max_sessions/request={max_sessions_per_request}"
    )

    for index, ticker in enumerate(tickers, start=1):
        if ticker not in catalog_tickers:
            rows.append({
                "ticker": ticker, "expected_sessions": 0, "existing_sessions": 0,
                "missing_sessions": 0, "provider_rows": 0,
                "unavailable_sessions": 0, "inserted_rows": 0,
                "status": "missing_stocks_catalog_row",
            })
            continue

        expected = _membership_sessions(calendar, ticker, end_exclusive)
        if not expected:
            continue
        existing = _get_existing_price_dates(client, ticker, end_exclusive)
        missing = [day for day in expected if day not in existing]
        chunks = [
            chunk
            for block in _missing_blocks(expected, existing)
            for chunk in _chunk_sessions(block, max_sessions_per_request)
        ]

        provider_rows = unavailable = inserted = 0
        if execute:
            for chunk in chunks:
                frame, not_available = _fetch_missing_rows(ticker, chunk)
                provider_rows += len(frame)
                unavailable += not_available
                if not frame.empty:
                    inserted += _insert_without_overwrite(client, ticker, frame)
                if delay_seconds:
                    time.sleep(delay_seconds)

        if not missing:
            status = "complete"
        elif not execute:
            status = "dry_run_missing"
        elif provider_rows == 0:
            status = "provider_returned_no_rows"
        elif unavailable:
            status = "partially_available"
        else:
            status = "fetched"

        rows.append({
            "ticker": ticker,
            "expected_sessions": len(expected),
            "existing_sessions": len(expected) - len(missing),
            "missing_sessions": len(missing),
            "provider_rows": provider_rows,
            "unavailable_sessions": unavailable,
            "inserted_rows": inserted,
            "status": status,
        })
        print(
            f"[{index}/{len(tickers)}] {ticker}: expected={len(expected)} "
            f"existing={len(expected)-len(missing)} missing={len(missing)} "
            f"provider={provider_rows} inserted={inserted} "
            f"unavailable={unavailable} requests={len(chunks)}"
        )

    report = pd.DataFrame(rows)
    REPORT_PATH.mkdir(parents=True, exist_ok=True)
    suffix = "executed" if execute else "dry_run"
    report_file = REPORT_PATH / f"sp500_pit_backfill_{suffix}_{end_exclusive}.csv"
    report.to_csv(report_file, index=False)

    print("\nSUMMARY")
    if not report.empty:
        for column in (
            "expected_sessions", "existing_sessions", "missing_sessions",
            "provider_rows", "unavailable_sessions", "inserted_rows",
        ):
            print(f"  {column}: {int(report[column].fillna(0).sum())}")
        print(f"  tickers: {len(report)}")
        print(f"  report: {report_file.resolve()}")
    print("Existing stock_prices rows were never updated.")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Backfill only missing XNYS sessions for historical S&P 500 members"
    )
    parser.add_argument("--execute", action="store_true", help="Persist missing rows")
    parser.add_argument("--ticker", help="Limit to one historical constituent")
    parser.add_argument("--max-tickers", type=int, help="Limit tickers for a test run")
    parser.add_argument(
        "--max-sessions-per-request", type=int,
        default=MAX_SESSIONS_PER_REQUEST,
    )
    parser.add_argument("--delay", type=float, default=0.15)
    args = parser.parse_args()
    if args.max_tickers is not None and args.max_tickers <= 0:
        parser.error("--max-tickers must be positive")
    if args.delay < 0 or args.max_sessions_per_request <= 0:
        parser.error("delay and max sessions per request must be positive")

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    backfill(
        execute=args.execute,
        only_ticker=args.ticker,
        max_tickers=args.max_tickers,
        delay_seconds=args.delay,
        max_sessions_per_request=args.max_sessions_per_request,
    )


if __name__ == "__main__":
    main()
