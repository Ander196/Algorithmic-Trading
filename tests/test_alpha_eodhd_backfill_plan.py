from __future__ import annotations

from datetime import date
from types import SimpleNamespace

import pandas as pd

from jobs.audit_alpha_eodhd_backfill_plan import (
    build_backfill_summary,
    build_ticker_plan,
    subtract_calendar_years,
)


def _period(start: str, end: str | None):
    return SimpleNamespace(
        start_date=date.fromisoformat(start),
        end_date_exclusive=date.fromisoformat(end) if end else None,
    )


def test_subtract_calendar_years_handles_leap_day():
    assert subtract_calendar_years(date(2024, 2, 29)) == date(2023, 2, 28)


def test_build_ticker_plan_separates_free_and_older_missing_sessions():
    calendar = [
        date(2025, 12, 23),
        date(2025, 12, 24),
        date(2025, 12, 26),
        date(2025, 12, 29),
    ]
    row, ranges, sessions = build_ticker_plan(
        "ABC",
        [_period("2025-12-23", "2025-12-30")],
        calendar,
        stored_dates={date(2025, 12, 29)},
        as_of_date=date(2026, 12, 24),
        free_window_start=date(2025, 12, 24),
        calendar_first_date=min(calendar),
        calendar_last_date=max(calendar),
    )

    assert row["expected_sessions"] == 4
    assert row["stored_sessions"] == 1
    assert row["missing_sessions"] == 3
    assert row["missing_pre_free_window_sessions"] == 1
    assert row["missing_free_window_sessions"] == 2
    assert row["status"] == "mixed_free_and_paid_history"
    assert row["eodhd_free_request_estimate"] == 1
    assert len(ranges) == 2
    assert [item["eodhd_free_window"] for item in ranges] == [False, True]
    assert len(sessions) == 3


def test_build_ticker_plan_compresses_only_adjacent_missing_spy_sessions():
    calendar = [
        date(2026, 1, 2),
        date(2026, 1, 5),
        date(2026, 1, 6),
        date(2026, 1, 7),
    ]
    row, ranges, sessions = build_ticker_plan(
        "ABC",
        [_period("2026-01-01", "2026-01-08")],
        calendar,
        stored_dates={date(2026, 1, 5)},
        as_of_date=date(2026, 1, 8),
        free_window_start=date(2025, 1, 8),
    )

    assert row["missing_sessions"] == 3
    assert len(ranges) == 2
    assert ranges[0]["missing_range_start"] == "2026-01-02"
    assert ranges[0]["missing_range_end"] == "2026-01-02"
    assert ranges[1]["missing_range_start"] == "2026-01-06"
    assert ranges[1]["missing_range_end"] == "2026-01-07"
    assert len(sessions) == 3


def test_build_ticker_plan_excludes_alpha_quality_quarantine():
    row, ranges, sessions = build_ticker_plan(
        "EP",
        [_period("2000-01-01", None)],
        [date(2026, 1, 2)],
        stored_dates=set(),
        as_of_date=date(2026, 1, 3),
        free_window_start=date(2025, 1, 3),
    )

    assert row["status"] == "excluded_alpha_data_quality"
    assert row["expected_sessions"] == 0
    assert ranges == []
    assert sessions == []


def test_build_ticker_plan_flags_missing_membership():
    row, ranges, sessions = build_ticker_plan(
        "UNKNOWN",
        [],
        [date(2026, 1, 2)],
        stored_dates=set(),
        as_of_date=date(2026, 1, 3),
        free_window_start=date(2025, 1, 3),
    )

    assert row["status"] == "not_in_sp500_membership"
    assert ranges == []
    assert sessions == []


def test_build_backfill_summary_estimates_one_call_per_free_gap_ticker():
    plan = pd.DataFrame(
        [
            {
                "ticker": "AAA",
                "status": "free_plan_candidate",
                "expected_sessions": 10,
                "stored_sessions": 8,
                "missing_sessions": 2,
                "missing_free_window_sessions": 2,
                "missing_pre_free_window_sessions": 0,
                "eodhd_free_request_estimate": 1,
            },
            {
                "ticker": "BBB",
                "status": "paid_history_required",
                "expected_sessions": 10,
                "stored_sessions": 7,
                "missing_sessions": 3,
                "missing_free_window_sessions": 0,
                "missing_pre_free_window_sessions": 3,
                "eodhd_free_request_estimate": 0,
            },
        ]
    )

    summary = build_backfill_summary(
        plan,
        as_of_date=date(2026, 12, 24),
        free_window_start=date(2025, 12, 24),
        calls_per_day=20,
        spy_dates=[date(2026, 12, 23)],
    ).set_index("metric")["value"]

    assert int(summary["missing_sessions"]) == 5
    assert int(summary["missing_inside_free_window"]) == 2
    assert int(summary["missing_before_free_window"]) == 3
    assert int(summary["estimated_free_api_requests"]) == 1
    assert int(summary["minimum_days_at_configured_daily_limit"]) == 1
