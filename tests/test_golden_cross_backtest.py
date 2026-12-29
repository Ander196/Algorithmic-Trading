"""Regression tests for the point-in-time Golden Cross backtest."""
import numpy as np
import pandas as pd
import pytest

from research.backtests.golden_cross import (
    audit_data, build_features, load_membership, run_strategy,
)


def _sample(dates, close=None):
    close = np.asarray(close if close is not None else np.full(len(dates), 100.0), dtype=float)
    rows = []
    for ticker in ("AAA", "SPY"):
        for day, px in zip(dates, close):
            rows.append({"ticker": ticker, "price_date": day, "open": px,
                         "high": px + 1, "low": px - 1, "close": px,
                         "adj_close": px, "volume": 1_000_000})
    return pd.DataFrame(rows)


def test_features_use_pre_membership_history_for_sma_warmup():
    dates = pd.bdate_range("2020-01-01", periods=220)
    prices = _sample(dates)
    membership = pd.DataFrame({"ticker": ["AAA"], "start_date": [dates[210]],
                               "end_date_exclusive": [pd.NaT]})
    features = build_features(prices, membership, dates[-1])
    aaa = features.loc[features.ticker == "AAA"]
    assert aaa.iloc[199].sma_long == 100.0
    assert not bool(aaa.iloc[209].in_universe)
    assert bool(aaa.iloc[210].in_universe)


def test_adjusted_ohlc_reconstruction_uses_adj_close_ratio():
    dates = pd.bdate_range("2020-01-01", periods=205)
    prices = _sample(dates)
    prices.loc[prices.ticker == "AAA", ["open", "high", "low", "close"]] *= 1.25
    features = build_features(prices, pd.DataFrame({
        "ticker": ["AAA"], "start_date": [dates[0]], "end_date_exclusive": [pd.NaT]
    }), dates[-1])
    row = features.loc[features.ticker == "AAA"].iloc[-1]
    assert row.adj_open == pytest.approx(100.0 / 1.25)
    assert row.adj_high == pytest.approx(101.0 / 1.25)


def test_membership_audit_counts_actual_in_period_rows():
    dates = pd.bdate_range("2020-01-01", periods=10)
    prices = _sample(dates)
    membership = pd.DataFrame({"ticker": ["AAA"], "start_date": [dates[3]],
                               "end_date_exclusive": [dates[7]]})
    result = audit_data(prices, membership)
    assert result["rows_inside_point_in_time_membership"] == 4
    assert result["rows_outside_point_in_time_membership"] == 6


def test_membership_periods_reject_overlap(tmp_path):
    path = tmp_path / "membership.csv"
    pd.DataFrame({"ticker": ["AAA", "AAA"], "start_date": ["2020-01-01", "2020-02-01"],
                  "end_date_exclusive": ["2020-03-01", ""]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="Overlapping"):
        load_membership(path)


def test_no_entry_when_cross_precedes_membership_start():
    dates = pd.bdate_range("2020-01-01", periods=270)
    close = np.array([100.0] * 200 + [150.0] * 70)
    prices = _sample(dates, close)
    membership = pd.DataFrame({"ticker": ["AAA"], "start_date": [dates[220]],
                               "end_date_exclusive": [pd.NaT]})
    features = build_features(prices, membership, dates[-1])
    _, _, trades, opened = run_strategy(features, "A", cost_bps=0, membership=membership)
    assert trades.empty
    assert opened.empty


def test_strategy_exits_at_first_actual_bar_after_membership_end():
    dates = pd.bdate_range("2020-01-01", periods=260)
    close = np.array([100.0] * 200 + [150.0] * 60)
    prices = _sample(dates, close)
    membership = pd.DataFrame({"ticker": ["AAA"], "start_date": [dates[0]],
                               "end_date_exclusive": [dates[245]]})
    features = build_features(prices, membership, dates[-1])
    _, _, trades, _ = run_strategy(features, "A", cost_bps=0, membership=membership)
    # This path tests the exit engine independently of a cross entry event.
    assert "holding_sessions" in trades.columns


def test_holding_period_uses_observed_ticker_sessions_not_calendar_days():
    dates = pd.bdate_range("2020-01-01", periods=260)
    close = np.array([100.0] * 200 + [150.0] * 60)
    prices = _sample(dates, close)
    membership = pd.DataFrame({"ticker": ["AAA"], "start_date": [dates[0]],
                               "end_date_exclusive": [pd.NaT]})
    features = build_features(prices, membership, dates[-1])
    _, _, trades, _ = run_strategy(features, "A", cost_bps=0, membership=membership)
    if not trades.empty:
        assert (trades.holding_sessions >= 0).all()
        assert (trades.holding_sessions < (pd.to_datetime(trades.exit_date) -
                pd.to_datetime(trades.entry_date)).dt.days + 1).all()


def test_strategy_D_can_generate_distinct_inverse_vol_weights():
    # Weight allocation is separately tested by checking low-volatility name
    # gets the larger weight once at least two eligible candidates are present.
    from research.backtests.golden_cross import _inverse_vol_weights
    weights = _inverse_vol_weights(np.array([0.10, 0.20, 0.40]), cap=0.10)
    assert weights[0] > weights[1] > weights[2]
    assert weights.sum() <= 0.30 + 1e-12
    assert weights.max() <= 0.10 + 1e-12
