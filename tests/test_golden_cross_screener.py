"""Unit tests for daily Golden Cross detection and record construction."""
import numpy as np
import pandas as pd

from data.indicators import calculateGoldenCross, calculateSma
from jobs.scan_golden_crosses import build_recent_cross_records


def make_history(closes):
    dates = pd.bdate_range("2025-01-02", periods=len(closes))
    return pd.DataFrame({
        "price_date": dates,
        "open": closes,
        "high": np.asarray(closes) + 1,
        "low": np.asarray(closes) - 1,
        "close": closes,
        "volume": np.full(len(closes), 1_000_000),
    })


def test_calculate_sma_uses_full_trading_session_window():
    values = pd.Series([1.0, 2.0, 3.0, 4.0])
    result = calculateSma(values, 3)
    assert np.isnan(result.iloc[1])
    assert result.iloc[2] == 2.0
    assert result.iloc[3] == 3.0


def test_golden_cross_detected_when_short_sma_moves_above_long_sma():
    history = make_history([100.0] * 200 + [150.0] * 5)
    result = calculateGoldenCross(history)
    crosses = result.index[result["golden_cross"]].tolist()
    assert crosses == [200]
    assert result.iloc[-1]["golden_cross_recent"]
    assert result.iloc[-1]["golden_cross_recent_active"]
    assert result.iloc[-1]["sessions_since_golden_cross"] == 4


def test_recent_cross_is_kept_when_trend_has_already_reversed():
    history = make_history([100.0] * 200 + [150.0] + [50.0] * 4)
    result = calculateGoldenCross(history)
    latest = result.iloc[-1]
    assert result["golden_cross"].sum() == 1
    assert bool(latest["golden_cross_recent"])
    assert not bool(latest["golden_cross_recent_active"])
    assert latest["sma50"] < latest["sma200"]


def test_cross_expires_after_five_trading_sessions():
    history = make_history([100.0] * 200 + [150.0] * 6)
    result = calculateGoldenCross(history)
    assert bool(result.iloc[204]["golden_cross_recent"])
    assert not bool(result.iloc[205]["golden_cross_recent"])


def test_scanner_record_separates_recent_event_and_active_state():
    history = make_history([100.0] * 200 + [150.0] + [50.0] * 4)
    records = build_recent_cross_records("test", history)
    assert len(records) == 1
    record = records[0]
    assert record["ticker"] == "TEST"
    assert record["sessions_since_cross"] == 4
    assert record["is_recent"] is True
    assert record["is_active"] is False
    assert record["sma50"] < record["sma200"]


def test_scanner_skips_insufficient_history():
    history = make_history([100.0] * 200)
    assert build_recent_cross_records("TEST", history) == []
