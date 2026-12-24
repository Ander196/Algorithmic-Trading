from datetime import date, datetime, timezone
from types import SimpleNamespace

import pandas as pd

from data import data_loader_historical as historical_loader
from jobs import backfill_sp500_pit_gaps as backfill


def test_chunk_sessions_bounds_provider_request_size():
    sessions = [date(2020, 1, 1) + pd.Timedelta(days=i) for i in range(600)]

    chunks = backfill._chunk_sessions(sessions, max_sessions=252)

    assert [len(chunk) for chunk in chunks] == [252, 252, 96]
    assert [day for chunk in chunks for day in chunk] == sessions


def test_chunk_sessions_rejects_non_positive_limit():
    try:
        backfill._chunk_sessions([date(2020, 1, 1)], max_sessions=0)
    except ValueError as exc:
        assert "positive" in str(exc)
    else:
        raise AssertionError("Expected ValueError")


def test_missing_blocks_only_groups_consecutive_missing_sessions():
    sessions = [
        date(2020, 1, 2),
        date(2020, 1, 3),
        date(2020, 1, 6),
        date(2020, 1, 7),
    ]

    blocks = backfill._missing_blocks(
        sessions,
        existing={date(2020, 1, 3)},
    )

    assert blocks == [
        [date(2020, 1, 2)],
        [date(2020, 1, 6), date(2020, 1, 7)],
    ]


def test_fetch_missing_rows_keeps_only_requested_sessions(monkeypatch):
    requested = [date(2020, 1, 2), date(2020, 1, 6)]
    frame = pd.DataFrame({
        "price_date": ["2020-01-02", "2020-01-03", "2020-01-06"],
        "open": [10.0, 11.0, 12.0],
        "high": [11.0, 12.0, 13.0],
        "low": [9.0, 10.0, 11.0],
        "close": [10.5, 11.5, 12.5],
        "adj_close": [10.5, 11.5, 12.5],
        "volume": [100, 110, 120],
    })
    monkeypatch.setattr(
        backfill,
        "fetchPriceData",
        lambda ticker, startDate, endDate, diagnostic=False: frame,
    )

    result, unavailable = backfill._fetch_missing_rows("AAA", requested)

    assert result["price_date"].tolist() == ["2020-01-02", "2020-01-06"]
    assert unavailable == 0


def test_insert_uses_ignore_duplicates_and_never_update():
    calls = []

    class Query:
        def upsert(self, records, **kwargs):
            calls.append((records, kwargs))
            return self

        def execute(self):
            return SimpleNamespace(data=[])

    class Client:
        def table(self, name):
            assert name == "stock_prices"
            return Query()

    frame = pd.DataFrame({
        "price_date": ["2020-01-02"],
        "open": [10.0],
        "high": [11.0],
        "low": [9.0],
        "close": [10.5],
        "adj_close": [10.4],
        "volume": [100],
    })

    inserted = backfill._insert_without_overwrite(Client(), "AAA", frame)

    assert inserted == 0
    assert calls[0][1] == {
        "on_conflict": "ticker,price_date",
        "ignore_duplicates": True,
    }


def test_fetch_price_data_diagnostic_reports_provider_exception(monkeypatch, capsys):
    class BrokenTicker:
        def history(self, **kwargs):
            raise RuntimeError("provider unavailable")

    monkeypatch.setattr(
        historical_loader.yf,
        "Ticker",
        lambda symbol: BrokenTicker(),
    )
    monkeypatch.setattr(historical_loader.time, "sleep", lambda _: None)

    result = historical_loader.fetchPriceData(
        "AAA",
        startDate=datetime(2020, 1, 2, tzinfo=timezone.utc),
        endDate=datetime(2020, 1, 7, tzinfo=timezone.utc),
        retries=1,
        diagnostic=True,
    )

    captured = capsys.readouterr().out
    assert result is None
    assert "provider exception" in captured
    assert "AAA" in captured
    assert "provider unavailable" in captured
