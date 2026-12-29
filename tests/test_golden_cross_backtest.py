"""Regression tests for the historical Golden Cross backtest."""
import numpy as np
import pandas as pd

from research.backtests.golden_cross import build_features, run_strategy


def test_features_use_pre_membership_history_for_sma_warmup():
    dates = pd.bdate_range("2020-01-01", periods=220)
    prices = pd.DataFrame({
        "ticker": ["AAA"] * 220 + ["SPY"] * 220,
        "price_date": list(dates) * 2,
        "open": [100.0] * 440,
        "high": [101.0] * 440,
        "low": [99.0] * 440,
        "close": [100.0] * 440,
        "adj_close": [100.0] * 440,
        "volume": [1_000_000] * 440,
    })
    membership = pd.DataFrame({
        "ticker": ["AAA"],
        "start_date": [dates[210]],
        "end_date_exclusive": [pd.NaT],
    })
    features = build_features(prices, membership, dates[-1])
    aaa = features.loc[features.ticker == "AAA"]
    assert aaa.iloc[199].sma_long == 100.0
    assert not bool(aaa.iloc[209].in_universe)
    assert bool(aaa.iloc[210].in_universe)


def test_adjusted_open_is_reconstructed_from_adjustment_factor():
    dates = pd.bdate_range("2020-01-01", periods=205)
    prices = pd.DataFrame({
        "ticker": ["AAA"] * 205 + ["SPY"] * 205,
        "price_date": list(dates) * 2,
        "open": [50.0] * 410,
        "high": [55.0] * 410,
        "low": [45.0] * 410,
        "close": [100.0] * 410,
        "adj_close": [80.0] * 410,
        "volume": [1_000_000] * 410,
    })
    membership = pd.DataFrame({
        "ticker": ["AAA"], "start_date": [dates[0]],
        "end_date_exclusive": [pd.NaT],
    })
    features = build_features(prices, membership, dates[-1])
    row = features.loc[features.ticker == "AAA"].iloc[-1]
    assert row.adj_open == 40.0
    assert row.adj_high == 44.0
    assert row.adj_low == 36.0


def test_no_entry_before_membership_start_even_if_cross_precedes_it():
    dates = pd.bdate_range("2020-01-01", periods=270)
    # A large step creates a Golden Cross before membership starts.
    close = np.array([100.0] * 200 + [150.0] * 70)
    prices = pd.DataFrame({
        "ticker": ["AAA"] * len(dates) + ["SPY"] * len(dates),
        "price_date": list(dates) * 2,
        "open": list(close) * 2,
        "high": list(close + 1) * 2,
        "low": list(close - 1) * 2,
        "close": list(close) * 2,
        "adj_close": list(close) * 2,
        "volume": [1_000_000] * (len(dates) * 2),
    })
    membership = pd.DataFrame({
        "ticker": ["AAA"], "start_date": [dates[220]],
        "end_date_exclusive": [pd.NaT],
    })
    features = build_features(prices, membership, dates[-1])
    _, _, trades = run_strategy(features, "A", cost_bps=0)
    assert trades.empty
