"""Regression tests for the point-in-time Golden Cross backtest."""
import numpy as np
import pandas as pd
import pytest

from research.backtests.golden_cross import (
    _inverse_vol_weights, audit_data, build_features, run_benchmarks, run_strategy,
)


def _members(tickers, start, end=None):
    return pd.DataFrame({
        "ticker": tickers,
        "start_date": [start] * len(tickers),
        "end_date_exclusive": [end] * len(tickers),
    })


def _features(dates, tickers=("AAA",), *, missing=None, crosses=None, vols=None, momenta=None):
    """Small deterministic feature panel; all prices are real supplied bars."""
    missing = missing or {}
    crosses = crosses or {}
    vols = vols or {}
    momenta = momenta or {}
    rows = []
    for ticker in (*tickers, "SPY"):
        ticker_dates = [d for d in dates if d not in set(missing.get(ticker, []))]
        for i, day in enumerate(ticker_dates):
            rows.append({
                "ticker": ticker, "price_date": day,
                "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0,
                "adj_close": 100.0, "adj_open": 100.0, "adj_high": 101.0, "adj_low": 99.0,
                "golden_cross": day in set(crosses.get(ticker, {}).get("golden", [])),
                "death_cross": day in set(crosses.get(ticker, {}).get("death", [])),
                "momentum_12_1": momenta.get(ticker, 0.25),
                "volatility_20": vols.get(ticker, 0.20),
                "in_universe": True,
            })
    return pd.DataFrame(rows).sort_values(["price_date", "ticker"]).reset_index(drop=True)


def test_build_features_uses_pre_membership_history_for_sma_warmup():
    dates = pd.bdate_range("2020-01-01", periods=220)
    prices = pd.DataFrame({
        "ticker": ["AAA"] * 220 + ["SPY"] * 220,
        "price_date": list(dates) * 2,
        "open": [100.0] * 440, "high": [101.0] * 440, "low": [99.0] * 440,
        "close": [100.0] * 440, "adj_close": [100.0] * 440, "volume": [1_000_000] * 440,
    })
    membership = _members(["AAA"], dates[210], pd.NaT)
    features = build_features(prices, membership, dates[-1])
    aaa = features.loc[features.ticker == "AAA"]
    assert aaa.iloc[199].sma_long == 100.0
    assert not bool(aaa.iloc[209].in_universe)
    assert bool(aaa.iloc[210].in_universe)


def test_build_features_reconstructs_adjusted_ohlc_from_ratio():
    dates = pd.bdate_range("2020-01-01", periods=205)
    prices = pd.DataFrame({
        "ticker": ["AAA"] * 205 + ["SPY"] * 205,
        "price_date": list(dates) * 2,
        "open": [50.0] * 410, "high": [55.0] * 410, "low": [45.0] * 410,
        "close": [100.0] * 410, "adj_close": [80.0] * 410, "volume": [1_000_000] * 410,
    })
    features = build_features(prices, _members(["AAA"], dates[0], pd.NaT), dates[-1])
    row = features.loc[features.ticker == "AAA"].iloc[-1]
    assert row.adj_open == pytest.approx(40.0)
    assert row.adj_high == pytest.approx(44.0)
    assert row.adj_low == pytest.approx(36.0)


def test_audit_counts_actual_point_in_time_member_rows():
    dates = pd.bdate_range("2020-01-01", periods=10)
    prices = pd.DataFrame({
        "ticker": ["AAA"] * 10 + ["SPY"] * 10,
        "price_date": list(dates) * 2,
        "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0,
        "adj_close": 100.0, "volume": 1000,
    })
    audit = audit_data(prices, _members(["AAA"], dates[3], dates[7]))
    assert audit["rows_inside_point_in_time_membership"] == 4
    assert audit["rows_outside_point_in_time_membership"] == 6


def test_entry_and_death_cross_use_next_actual_open_and_count_sessions():
    dates = pd.bdate_range("2020-01-01", periods=6)
    features = _features(dates, crosses={"AAA": {"golden": [dates[1]], "death": [dates[3]]}})
    _, _, trades, opened = run_strategy(
        features, "A", cost_bps=0, membership=_members(["AAA"], dates[0], pd.NaT)
    )
    assert len(trades) == 1
    trade = trades.iloc[0]
    assert trade.entry_date == dates[2].date().isoformat()
    assert trade.exit_date == dates[4].date().isoformat()
    assert trade.exit_reason == "death_cross"
    assert trade.holding_sessions == 2
    assert opened.empty


def test_membership_end_exits_on_first_actual_bar_after_gap():
    dates = pd.bdate_range("2020-01-01", periods=7)
    # No ticker bar on the effective removal date; the exit occurs at the
    # next actual ticker open (never at a fabricated or forward-filled bar).
    features = _features(
        dates, missing={"AAA": [dates[3]]},
        crosses={"AAA": {"golden": [dates[1]]}},
    )
    membership = _members(["AAA"], dates[0], dates[3])
    _, _, trades, opened = run_strategy(features, "A", cost_bps=0, membership=membership)
    assert len(trades) == 1
    assert trades.iloc[0].exit_date == dates[4].date().isoformat()
    assert trades.iloc[0].exit_reason == "membership_end"
    assert opened.empty


def test_recent_signal_can_execute_at_next_available_ticker_session_but_not_stale():
    dates = pd.bdate_range("2020-01-01", periods=7)
    features = _features(
        dates, missing={"AAA": [dates[2]]},
        crosses={"AAA": {"golden": [dates[1]]}},
    )
    membership = _members(["AAA"], dates[0], pd.NaT)
    _, daily, _, opened = run_strategy(features, "A", cost_bps=0, membership=membership)
    # One missed ticker observation is tolerated; entry executes on the next
    # actual ticker bar. No synthetic bar is inserted for the missing date.
    assert daily.loc[daily.date == dates[3], "positions"].iloc[0] == 1
    assert opened.shape[0] == 1


def test_terminal_position_keeps_last_real_mark_and_is_reported_as_stale():
    dates = pd.bdate_range("2020-01-01", periods=12)
    features = _features(
        dates, missing={"AAA": list(dates[3:])},
        crosses={"AAA": {"golden": [dates[1]]}},
    )
    membership = _members(["AAA"], dates[0], pd.NaT)
    summary, daily, _, opened = run_strategy(
        features, "A", cost_bps=0, membership=membership
    )
    assert summary["open_positions_at_end"] == 1
    assert opened.iloc[0].terminal_status == "marked_open_stale"
    assert opened.iloc[0].last_mark_adj_close == 100.0
    assert daily.iloc[-1].equity == pytest.approx(100_000.0)


def test_benchmark_starts_at_first_sessions_open_then_compounds_close_returns():
    dates = pd.bdate_range("2020-01-02", periods=2)
    features = pd.DataFrame({
        "ticker": ["SPY", "SPY"], "price_date": dates,
        "adj_open": [100.0, 110.0], "adj_close": [110.0, 121.0],
    })
    result = run_benchmarks(features, initial_cash=100_000.0)
    assert result["buy_hold"]["final_equity"] == pytest.approx(121_000.0)


def test_metrics_cagr_and_first_day_return_use_initial_cash():
    from research.backtests.golden_cross import _metrics
    index = pd.to_datetime(["2020-01-02", "2020-01-03"])
    equity = pd.Series([101_000.0, 102_000.0], index=index)
    trades = pd.DataFrame(columns=["net_pnl", "net_return", "holding_sessions"])
    result = _metrics(equity, trades, pd.Series([0.0, 0.0], index=index),
                      0.0, initial_cash=100_000.0)
    assert result["final_equity"] == 102_000.0
    assert result["cagr"] > 0

    declining = pd.Series([99_000.0, 98_000.0], index=index)
    declining_result = _metrics(
        declining, trades, pd.Series([0.0, 0.0], index=index),
        0.0, initial_cash=100_000.0,
    )
    assert declining_result["max_drawdown"] == pytest.approx(-0.02)


def test_inverse_vol_sizing_preserves_risk_differences_under_cap():
    weights = _inverse_vol_weights(np.array([0.10, 0.20, 0.40]), cap=0.10)
    assert weights[0] == pytest.approx(0.10)
    assert weights[1] > weights[2] > 0
    assert weights.max() <= 0.10
    assert weights.sum() < 0.30


def test_strategy_d_allocates_differently_from_equal_weight_strategy_c():
    dates = pd.bdate_range("2020-01-01", periods=260)
    features = _features(
        dates, tickers=("AAA", "BBB"),
        crosses={
            "AAA": {"golden": [dates[254]]},
            "BBB": {"golden": [dates[254]]},
        },
        vols={"AAA": 0.10, "BBB": 0.20},
        momenta={"AAA": 0.30, "BBB": 0.30},
    )
    # A rising benchmark makes close > SMA200 on the signal date.
    spy_mask = features.ticker == "SPY"
    features.loc[spy_mask, "adj_close"] = np.linspace(80.0, 120.0, spy_mask.sum())
    membership = _members(["AAA", "BBB"], dates[0], pd.NaT)
    _, _, _, c_open = run_strategy(features, "C", cost_bps=0, membership=membership)
    _, _, _, d_open = run_strategy(features, "D", cost_bps=0, membership=membership)
    c_budgets = c_open.set_index("ticker").entry_cost_basis
    d_budgets = d_open.set_index("ticker").entry_cost_basis
    assert c_budgets["AAA"] == pytest.approx(c_budgets["BBB"])
    assert d_budgets["AAA"] > d_budgets["BBB"]


def test_flat_membership_history_does_not_create_entry_from_pre_membership_cross():
    dates = pd.bdate_range("2020-01-01", periods=6)
    # A cross exists before membership starts; it must not be replayed as a new signal.
    features = _features(dates, crosses={"AAA": {"golden": [dates[1]]}})
    membership = _members(["AAA"], dates[3], pd.NaT)
    features.loc[(features.ticker == "AAA") & (features.price_date < dates[3]), "in_universe"] = False
    _, _, trades, opened = run_strategy(features, "A", cost_bps=0, membership=membership)
    assert trades.empty
    assert opened.empty
