"""Read-only inventory of missing Alpha price sessions and EODHD free-plan fit.

The job compares an input list of Alpha tickers with existing Supabase rows,
using stored SPY sessions as the reference market calendar and point-in-time
S&P 500 membership windows as the eligibility boundary. It does not call
EODHD, write to Supabase, or approve any historical price repair.
"""
from __future__ import annotations

import argparse
import math
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
from dotenv import load_dotenv

from data.excluded_tickers import ALPHA_DATA_QUALITY_EXCLUDED_TICKERS
from data.sp500_universe import SP500_BENCHMARK_TICKER, SP500_HISTORY_START, get_sp500_price_periods
from jobs.common import get_supabase_client


DEFAULT_TICKERS_CSV = Path("reports/alpha_missing_tickers.csv")
DEFAULT_OUTPUT_DIR = Path("reports/alpha_eodhd_backfill_plan")
DEFAULT_FREE_HISTORY_YEARS = 1
DEFAULT_CALLS_PER_DAY = 20
DEFAULT_TICKER_BATCH_SIZE = 25
DEFAULT_PAGE_SIZE = 1000

PLAN_COLUMNS = (
    "ticker",
    "status",
    "membership_period_count",
    "required_start_date",
    "required_end_date",
    "expected_sessions",
    "stored_sessions",
    "total_stored_dates",
    "stored_dates_inside_membership",
    "stored_dates_outside_membership",
    "stored_dates_inside_membership_not_on_spy_calendar",
    "first_stored_date",
    "last_stored_date",
    "first_stored_date_inside_membership",
    "last_stored_date_inside_membership",
    "first_stored_date_outside_membership",
    "last_stored_date_outside_membership",
    "has_stored_dates_outside_membership",
    "missing_sessions",
    "missing_free_window_sessions",
    "missing_pre_free_window_sessions",
    "first_missing_date",
    "last_missing_date",
    "first_missing_free_date",
    "last_missing_free_date",
    "first_missing_pre_free_date",
    "last_missing_pre_free_date",
    "eodhd_free_request_estimate",
    "calendar_warning",
    "details",
)
RANGE_COLUMNS = (
    "ticker",
    "membership_start_date",
    "membership_end_date_exclusive",
    "missing_range_start",
    "missing_range_end",
    "missing_sessions",
    "eodhd_free_window",
)
SESSION_COLUMNS = (
    "ticker",
    "price_date",
    "eodhd_free_window",
    "membership_start_date",
    "membership_end_date_exclusive",
)
SUMMARY_COLUMNS = ("metric", "value")
INVENTORY_COLUMNS = (
    "ticker",
    "total_stored_dates",
    "first_stored_date",
    "last_stored_date",
    "stored_dates_inside_membership",
    "first_stored_date_inside_membership",
    "last_stored_date_inside_membership",
    "stored_dates_outside_membership",
    "first_stored_date_outside_membership",
    "last_stored_date_outside_membership",
    "stored_dates_inside_membership_not_on_spy_calendar",
    "has_stored_dates_outside_membership",
)


def subtract_calendar_years(value: date, years: int = 1) -> date:
    """Subtract calendar years safely, including leap-day inputs."""
    if years < 0:
        raise ValueError("years must be >= 0")
    try:
        return value.replace(year=value.year - years)
    except ValueError:
        # February 29 -> February 28 in the previous non-leap year.
        return value.replace(year=value.year - years, day=28)


def _read_tickers(path: Path, max_tickers: int | None = None) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"Missing ticker input CSV: {path}")
    frame = pd.read_csv(path)
    if "ticker" not in frame.columns:
        raise ValueError("tickers CSV must contain a 'ticker' column")
    values = (
        frame["ticker"].dropna().astype(str).str.strip().str.upper()
        .loc[lambda series: series.ne("")]
        .drop_duplicates().tolist()
    )
    if not values:
        raise ValueError("tickers CSV contains no ticker values")
    if max_tickers is not None:
        if max_tickers <= 0:
            raise ValueError("max_tickers must be > 0")
        values = values[:max_tickers]
    return values


def _fetch_price_dates(
    client: Any,
    tickers: list[str],
    start_date: date,
    end_date_exclusive: date,
    *,
    ticker_batch_size: int = DEFAULT_TICKER_BATCH_SIZE,
    page_size: int = DEFAULT_PAGE_SIZE,
) -> dict[str, set[date]]:
    """Read ticker/date keys from Supabase with bounded batches and pagination."""
    if ticker_batch_size <= 0 or page_size <= 0:
        raise ValueError("ticker_batch_size and page_size must be > 0")

    output: dict[str, set[date]] = {ticker: set() for ticker in tickers}
    for batch_start in range(0, len(tickers), ticker_batch_size):
        batch = tickers[batch_start : batch_start + ticker_batch_size]
        offset = 0
        while True:
            response = (
                client.table("stock_prices")
                .select("ticker,price_date")
                .in_("ticker", batch)
                .gte("price_date", start_date.isoformat())
                .lt("price_date", end_date_exclusive.isoformat())
                .order("ticker")
                .order("price_date")
                .range(offset, offset + page_size - 1)
                .execute()
            )
            records = response.data or []
            for row in records:
                ticker = str(row["ticker"]).strip().upper()
                raw_date = str(row["price_date"])[:10]
                if ticker in output:
                    output[ticker].add(date.fromisoformat(raw_date))
            if len(records) < page_size:
                break
            offset += len(records)
    return output


def _build_missing_ranges(
    ticker: str,
    missing_records: list[dict[str, Any]],
    calendar_position: dict[date, int],
) -> list[dict[str, Any]]:
    """Compress missing sessions into adjacent SPY-calendar ranges."""
    if not missing_records:
        return []
    ordered = sorted(
        missing_records,
        key=lambda row: (
            row["membership_start_date"],
            row["price_date"],
        ),
    )
    ranges: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    previous_position: int | None = None

    for row in ordered:
        position = calendar_position[row["price_date"]]
        same_window = (
            current is not None
            and current["membership_start_date"] == row["membership_start_date"].isoformat()
            and current["membership_end_date_exclusive"] == row["membership_end_date_exclusive"].isoformat()
            and current["eodhd_free_window"] == row["eodhd_free_window"]
        )
        adjacent = previous_position is not None and position == previous_position + 1

        if current is None or not (same_window and adjacent):
            if current is not None:
                ranges.append(current)
            current = {
                "ticker": ticker,
                "membership_start_date": row["membership_start_date"].isoformat(),
                "membership_end_date_exclusive": row["membership_end_date_exclusive"].isoformat(),
                "missing_range_start": row["price_date"].isoformat(),
                "missing_range_end": row["price_date"].isoformat(),
                "missing_sessions": 1,
                "eodhd_free_window": row["eodhd_free_window"],
            }
        else:
            current["missing_range_end"] = row["price_date"].isoformat()
            current["missing_sessions"] += 1
        previous_position = position

    if current is not None:
        ranges.append(current)
    return ranges


def _build_history_inventory(
    membership_periods: tuple[Any, ...],
    stored_dates: set[date],
    calendar_dates: set[date],
    *,
    as_of_date: date,
) -> dict[str, Any]:
    """Describe all in-scope stored dates, including dates outside membership."""
    as_of_exclusive = as_of_date + timedelta(days=1)
    effective_ranges: list[tuple[date, date]] = []
    for period in membership_periods:
        start = period.start_date
        raw_end = period.end_date_exclusive or as_of_exclusive
        end = min(raw_end, as_of_exclusive)
        if start < end:
            effective_ranges.append((start, end))

    in_scope = sorted({
        day for day in stored_dates
        if SP500_HISTORY_START <= day <= as_of_date
    })
    inside = [
        day for day in in_scope
        if any(start <= day < end for start, end in effective_ranges)
    ]
    inside_set = set(inside)
    outside = [day for day in in_scope if day not in inside_set]
    inside_not_spy = [day for day in inside if day not in calendar_dates]

    def _first(values: list[date]) -> str | None:
        return values[0].isoformat() if values else None

    def _last(values: list[date]) -> str | None:
        return values[-1].isoformat() if values else None

    return {
        "total_stored_dates": len(in_scope),
        "stored_dates_inside_membership": len(inside),
        "stored_dates_outside_membership": len(outside),
        "stored_dates_inside_membership_not_on_spy_calendar": len(inside_not_spy),
        "first_stored_date": _first(in_scope),
        "last_stored_date": _last(in_scope),
        "first_stored_date_inside_membership": _first(inside),
        "last_stored_date_inside_membership": _last(inside),
        "first_stored_date_outside_membership": _first(outside),
        "last_stored_date_outside_membership": _last(outside),
        "has_stored_dates_outside_membership": bool(outside),
    }


def _empty_plan_row(
    ticker: str,
    status: str,
    membership_period_count: int = 0,
    details: str = "",
    history_inventory: dict[str, Any] | None = None,
) -> dict[str, Any]:
    row = {column: None for column in PLAN_COLUMNS}
    row.update(
        {
            "ticker": ticker,
            "status": status,
            "membership_period_count": membership_period_count,
            "expected_sessions": 0,
            "stored_sessions": 0,
            "missing_sessions": 0,
            "missing_free_window_sessions": 0,
            "missing_pre_free_window_sessions": 0,
            "eodhd_free_request_estimate": 0,
            "calendar_warning": "",
            "details": details,
        }
    )
    row.update(history_inventory or {})
    return row


def build_ticker_plan(
    ticker: str,
    periods: Iterable[Any],
    calendar_dates: Iterable[date],
    stored_dates: set[date],
    *,
    as_of_date: date,
    free_window_start: date,
    calendar_first_date: date | None = None,
    calendar_last_date: date | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Build one ticker's plan, compressed missing ranges and optional date rows."""
    normalized = str(ticker).strip().upper()
    membership_periods = tuple(periods)
    calendar = sorted(set(calendar_dates))
    calendar_set = set(calendar)
    history_inventory = _build_history_inventory(
        membership_periods,
        stored_dates,
        calendar_set,
        as_of_date=as_of_date,
    )

    if normalized in ALPHA_DATA_QUALITY_EXCLUDED_TICKERS:
        return (
            _empty_plan_row(
                normalized,
                "excluded_alpha_data_quality",
                len(membership_periods),
                "Ticker is in the Alpha-only data-quality quarantine; no backfill is planned.",
                history_inventory=history_inventory,
            ),
            [],
            [],
        )
    if not membership_periods:
        return (
            _empty_plan_row(
                normalized,
                "not_in_sp500_membership",
                details="No point-in-time S&P 500 membership interval was found.",
                history_inventory=history_inventory,
            ),
            [],
            [],
        )

    calendar_position = {day: index for index, day in enumerate(calendar)}
    effective_as_of_exclusive = as_of_date + timedelta(days=1)
    expected_records: list[dict[str, Any]] = []
    warnings: list[str] = []

    for period in membership_periods:
        period_start = period.start_date
        raw_end = period.end_date_exclusive or effective_as_of_exclusive
        period_end = min(raw_end, effective_as_of_exclusive)
        if period_start >= period_end:
            continue
        if calendar_first_date and period_start < calendar_first_date:
            warnings.append(
                f"SPY calendar starts {calendar_first_date}; membership starts earlier ({period_start})"
            )
        if calendar_last_date and period_end > calendar_last_date + timedelta(days=7):
            warnings.append(
                f"SPY calendar ends {calendar_last_date}; membership window extends to {period_end}"
            )

        for trading_date in calendar:
            if period_start <= trading_date < period_end:
                expected_records.append(
                    {
                        "price_date": trading_date,
                        "membership_start_date": period_start,
                        "membership_end_date_exclusive": period_end,
                    }
                )

    expected_records.sort(
        key=lambda row: (row["price_date"], row["membership_start_date"])
    )
    # Membership windows are validated as non-overlapping in data.sp500_universe.
    if not expected_records:
        return (
            _empty_plan_row(
                normalized,
                "no_reference_calendar_sessions",
                len(membership_periods),
                "No SPY reference sessions overlap the configured membership windows.",
                history_inventory=history_inventory,
            ),
            [],
            [],
        )

    missing_records: list[dict[str, Any]] = []
    for expected in expected_records:
        trading_date = expected["price_date"]
        if trading_date in stored_dates:
            continue
        missing_records.append(
            {
                **expected,
                "eodhd_free_window": trading_date >= free_window_start,
            }
        )

    free_missing = [
        row["price_date"]
        for row in missing_records
        if row["eodhd_free_window"]
    ]
    older_missing = [
        row["price_date"]
        for row in missing_records
        if not row["eodhd_free_window"]
    ]
    if not missing_records:
        status = "complete_against_spy_calendar"
        details = "Every SPY reference session inside the configured membership windows has a stored row."
    elif free_missing and older_missing:
        status = "mixed_free_and_paid_history"
        details = "Some missing sessions are inside the free one-year window; older gaps require a historical plan."
    elif free_missing:
        status = "free_plan_candidate"
        details = "All missing sessions fall inside the configured free one-year window."
    else:
        status = "paid_history_required"
        details = "All missing sessions predate the configured free one-year window."

    ranges = _build_missing_ranges(
        normalized, missing_records, calendar_position
    )
    session_rows = [
        {
            "ticker": normalized,
            "price_date": row["price_date"].isoformat(),
            "eodhd_free_window": row["eodhd_free_window"],
            "membership_start_date": row["membership_start_date"].isoformat(),
            "membership_end_date_exclusive": row["membership_end_date_exclusive"].isoformat(),
        }
        for row in missing_records
    ]

    expected_dates = [row["price_date"] for row in expected_records]
    plan_row = {
        "ticker": normalized,
        "status": status,
        "membership_period_count": len(membership_periods),
        "required_start_date": min(expected_dates).isoformat(),
        "required_end_date": max(expected_dates).isoformat(),
        "expected_sessions": len(expected_records),
        "stored_sessions": len(expected_records) - len(missing_records),
        **history_inventory,
        "missing_sessions": len(missing_records),
        "missing_free_window_sessions": len(free_missing),
        "missing_pre_free_window_sessions": len(older_missing),
        "first_missing_date": min((row["price_date"] for row in missing_records), default=None),
        "last_missing_date": max((row["price_date"] for row in missing_records), default=None),
        "first_missing_free_date": min(free_missing, default=None),
        "last_missing_free_date": max(free_missing, default=None),
        "first_missing_pre_free_date": min(older_missing, default=None),
        "last_missing_pre_free_date": max(older_missing, default=None),
        "eodhd_free_request_estimate": int(bool(free_missing)),
        "calendar_warning": "; ".join(warnings),
        "details": details,
    }
    for column in (
        "first_missing_date", "last_missing_date",
        "first_missing_free_date", "last_missing_free_date",
        "first_missing_pre_free_date", "last_missing_pre_free_date",
    ):
        if plan_row[column] is not None:
            plan_row[column] = plan_row[column].isoformat()

    return plan_row, ranges, session_rows


def build_backfill_summary(
    plan: pd.DataFrame,
    *,
    as_of_date: date,
    free_window_start: date,
    calls_per_day: int,
    spy_dates: list[date],
) -> pd.DataFrame:
    """Summarize missing coverage and the theoretical free-plan request schedule."""
    requests = int(plan["eodhd_free_request_estimate"].fillna(0).sum())
    statuses = plan["status"].value_counts().to_dict()

    def _numeric(column: str) -> pd.Series:
        values = plan[column] if column in plan.columns else pd.Series(0, index=plan.index)
        return pd.to_numeric(values, errors="coerce").fillna(0)

    def _boolean(column: str) -> pd.Series:
        values = plan[column] if column in plan.columns else pd.Series(False, index=plan.index)
        return values.fillna(False).astype(bool)

    total_stored = _numeric("total_stored_dates")
    stored_inside = _numeric("stored_dates_inside_membership")
    stored_outside = _numeric("stored_dates_outside_membership")
    stored_inside_not_spy = _numeric("stored_dates_inside_membership_not_on_spy_calendar")
    identity_review = _boolean("has_stored_dates_outside_membership")
    metrics: dict[str, Any] = {
        "as_of_date": as_of_date.isoformat(),
        "free_window_start_inclusive": free_window_start.isoformat(),
        "input_tickers": int(len(plan)),
        "eligible_tickers": int(
            (~plan["status"].isin(
                ["excluded_alpha_data_quality", "not_in_sp500_membership"]
            )).sum()
        ),
        "tickers_with_missing_sessions": int(plan["missing_sessions"].fillna(0).gt(0).sum()),
        "expected_sessions": int(plan["expected_sessions"].fillna(0).sum()),
        "stored_sessions": int(plan["stored_sessions"].fillna(0).sum()),
        "missing_sessions": int(plan["missing_sessions"].fillna(0).sum()),
        "missing_inside_free_window": int(plan["missing_free_window_sessions"].fillna(0).sum()),
        "missing_before_free_window": int(plan["missing_pre_free_window_sessions"].fillna(0).sum()),
        "tickers_with_free_window_gaps": requests,
        "tickers_with_older_gaps": int(plan["missing_pre_free_window_sessions"].fillna(0).gt(0).sum()),
        "estimated_free_api_requests": requests,
        "minimum_days_at_configured_daily_limit": math.ceil(requests / calls_per_day) if requests else 0,
        "configured_free_calls_per_day": calls_per_day,
        "spy_calendar_first_session": min(spy_dates).isoformat() if spy_dates else "",
        "spy_calendar_last_session": max(spy_dates).isoformat() if spy_dates else "",
        "spy_calendar_sessions": len(spy_dates),
        "status_excluded_alpha_quality": int(statuses.get("excluded_alpha_data_quality", 0)),
        "status_not_in_membership": int(statuses.get("not_in_sp500_membership", 0)),
        "status_no_reference_calendar": int(statuses.get("no_reference_calendar_sessions", 0)),
        "status_complete": int(statuses.get("complete_against_spy_calendar", 0)),
        "status_free_plan_candidate": int(statuses.get("free_plan_candidate", 0)),
        "status_mixed_free_and_paid": int(statuses.get("mixed_free_and_paid_history", 0)),
        "status_paid_history_required": int(statuses.get("paid_history_required", 0)),
        "inventory_start_date": SP500_HISTORY_START.isoformat(),
        "inventory_end_date_inclusive": as_of_date.isoformat(),
        "tickers_with_any_existing_history": int(total_stored.gt(0).sum()),
        "tickers_with_history_inside_membership": int(stored_inside.gt(0).sum()),
        "tickers_with_history_outside_membership": int(stored_outside.gt(0).sum()),
        "tickers_with_no_existing_history_in_scope": int(total_stored.eq(0).sum()),
        "total_existing_price_dates": int(total_stored.sum()),
        "existing_dates_inside_membership": int(stored_inside.sum()),
        "existing_dates_outside_membership": int(stored_outside.sum()),
        "existing_dates_inside_membership_not_on_spy_calendar": int(stored_inside_not_spy.sum()),
        "tickers_flagged_for_has_stored_dates_outside_membership": int(identity_review.sum()),
        "calendar_proxy_note": (
            "Missing candidates are exact absent (ticker, price_date) keys on stored SPY sessions "
            "inside the curated membership/last-trade windows. Existing rows outside membership "
            "are inventoried separately and never count as replacements for an in-window key."
        ),
        "preservation_note": (
            "Read-only audit: existing stock_prices rows are not updated or deleted. "
            "A future repair must re-check each exact key and insert only when absent."
        ),
    }
    if spy_dates:
        stale_days = (as_of_date - max(spy_dates)).days
        metrics["spy_calendar_stale_calendar_days"] = stale_days
        metrics["spy_calendar_warning"] = (
            f"SPY calendar is {stale_days} calendar days behind as-of date."
            if stale_days > 7 else ""
        )
    else:
        metrics["spy_calendar_stale_calendar_days"] = None
        metrics["spy_calendar_warning"] = "No SPY dates available."
    return pd.DataFrame(
        [{"metric": key, "value": value} for key, value in metrics.items()],
        columns=SUMMARY_COLUMNS,
    )


def audit_backfill_plan(
    tickers_csv: Path = DEFAULT_TICKERS_CSV,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    *,
    client: Any | None = None,
    as_of_date: date | None = None,
    calls_per_day: int = DEFAULT_CALLS_PER_DAY,
    ticker_batch_size: int = DEFAULT_TICKER_BATCH_SIZE,
    page_size: int = DEFAULT_PAGE_SIZE,
    max_tickers: int | None = None,
    write_missing_sessions: bool = False,
) -> dict[str, int]:
    """Create read-only CSVs describing the exact candidate sessions to backfill."""
    if calls_per_day <= 0:
        raise ValueError("calls_per_day must be > 0")
    load_dotenv(".env.secrets")
    run_date = as_of_date or date.today()
    free_window_start = subtract_calendar_years(run_date, DEFAULT_FREE_HISTORY_YEARS)
    tickers = _read_tickers(tickers_csv, max_tickers=max_tickers)

    periods_by_ticker = {
        ticker: tuple(get_sp500_price_periods(ticker))
        for ticker in tickers
    }
    # Inventory every input symbol, including quarantined/no-membership symbols,
    # so pre-membership or post-membership rows remain visible in the report.
    query_tickers = sorted(set(tickers) | {SP500_BENCHMARK_TICKER})
    inventory_start = SP500_HISTORY_START
    end_exclusive = run_date + timedelta(days=1)

    supabase_client = client if client is not None else get_supabase_client()
    price_dates = _fetch_price_dates(
        supabase_client,
        query_tickers,
        inventory_start,
        end_exclusive,
        ticker_batch_size=ticker_batch_size,
        page_size=page_size,
    )
    spy_dates = sorted(
        day for day in price_dates.get(SP500_BENCHMARK_TICKER, set())
        if inventory_start <= day <= run_date
    )
    if not spy_dates:
        raise RuntimeError(
            "No SPY price dates found in stock_prices for the requested audit range; "
            "cannot build a reliable reference trading calendar."
        )

    calendar_set = set(spy_dates)
    calendar_position = {day: index for index, day in enumerate(spy_dates)}
    plan_rows: list[dict[str, Any]] = []
    range_rows: list[dict[str, Any]] = []
    session_rows: list[dict[str, Any]] = []

    for position, ticker in enumerate(tickers, start=1):
        row, missing_ranges, missing_sessions = build_ticker_plan(
            ticker,
            periods_by_ticker[ticker],
            calendar_set,
            price_dates.get(ticker, set()),
            as_of_date=run_date,
            free_window_start=free_window_start,
            calendar_first_date=min(spy_dates),
            calendar_last_date=max(spy_dates),
        )
        plan_rows.append(row)
        range_rows.extend(missing_ranges)
        if write_missing_sessions:
            session_rows.extend(missing_sessions)
        print(
            f"[{position}/{len(tickers)}] {ticker}: "
            f"expected={row['expected_sessions']} stored_on_expected_sessions={row['stored_sessions']} "
            f"stored_total={row['total_stored_dates']} "
            f"stored_inside_membership={row['stored_dates_inside_membership']} "
            f"stored_outside_membership={row['stored_dates_outside_membership']} "
            f"missing={row['missing_sessions']} status={row['status']}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    plan_frame = pd.DataFrame(plan_rows, columns=PLAN_COLUMNS).sort_values("ticker")
    ranges_frame = pd.DataFrame(range_rows, columns=RANGE_COLUMNS)
    summary_frame = build_backfill_summary(
        plan_frame,
        as_of_date=run_date,
        free_window_start=free_window_start,
        calls_per_day=calls_per_day,
        spy_dates=spy_dates,
    )
    plan_frame.to_csv(output_dir / "alpha_eodhd_backfill_plan.csv", index=False)
    plan_frame.loc[:, INVENTORY_COLUMNS].to_csv(
        output_dir / "alpha_eodhd_existing_history_inventory.csv", index=False
    )
    ranges_frame.to_csv(output_dir / "alpha_eodhd_missing_ranges.csv", index=False)
    summary_frame.to_csv(output_dir / "alpha_eodhd_backfill_summary.csv", index=False)
    if write_missing_sessions:
        pd.DataFrame(session_rows, columns=SESSION_COLUMNS).to_csv(
            output_dir / "alpha_eodhd_missing_sessions.csv", index=False
        )

    counts = {
        "input_tickers": int(len(plan_frame)),
        "tickers_with_any_existing_history": int(plan_frame["total_stored_dates"].gt(0).sum()),
        "tickers_with_history_outside_membership": int(plan_frame["stored_dates_outside_membership"].gt(0).sum()),
        "total_existing_price_dates": int(plan_frame["total_stored_dates"].sum()),
        "tickers_with_missing_sessions": int(plan_frame["missing_sessions"].fillna(0).gt(0).sum()),
        "missing_sessions": int(plan_frame["missing_sessions"].fillna(0).sum()),
        "missing_inside_free_window": int(plan_frame["missing_free_window_sessions"].fillna(0).sum()),
        "missing_before_free_window": int(plan_frame["missing_pre_free_window_sessions"].fillna(0).sum()),
        "estimated_free_api_requests": int(plan_frame["eodhd_free_request_estimate"].fillna(0).sum()),
    }
    print("\n=== Alpha EODHD backfill plan (read-only) ===")
    for key, value in counts.items():
        print(f"{key}: {value}")
    print(f"Reports: {output_dir.resolve()}")
    print("No EODHD requests were made. Supabase was queried read-only and was not modified.")
    print("Missing candidates are exact absent ticker/date keys; existing rows are preserved.")
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inventory missing Alpha sessions and estimate EODHD free-plan coverage"
    )
    parser.add_argument("--tickers-csv", type=Path, default=DEFAULT_TICKERS_CSV)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--as-of-date", default=None, help="Override the audit date (YYYY-MM-DD).")
    parser.add_argument("--calls-per-day", type=int, default=DEFAULT_CALLS_PER_DAY)
    parser.add_argument("--ticker-batch-size", type=int, default=DEFAULT_TICKER_BATCH_SIZE)
    parser.add_argument("--page-size", type=int, default=DEFAULT_PAGE_SIZE)
    parser.add_argument("--max-tickers", type=int, default=None)
    parser.add_argument(
        "--write-missing-sessions",
        action="store_true",
        help="Also write one CSV row per missing SPY session (may be large).",
    )
    args = parser.parse_args()
    try:
        audit_backfill_plan(
            args.tickers_csv,
            args.output_dir,
            as_of_date=date.fromisoformat(args.as_of_date) if args.as_of_date else None,
            calls_per_day=args.calls_per_day,
            ticker_batch_size=args.ticker_batch_size,
            page_size=args.page_size,
            max_tickers=args.max_tickers,
            write_missing_sessions=args.write_missing_sessions,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
