import numpy as np
import pandas as pd
import pytest

from core.alpha_dataset import AlphaDatasetBuilder, AlphaDatasetConfig
from data.excluded_tickers import (
    is_excluded_from_alpha_history,
    is_excluded_ticker,
)


def _bars(seed: int, periods: int = 320) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=periods)
    returns = rng.normal(0.0004, 0.01, periods)
    close = 100 * np.exp(np.cumsum(returns))
    return pd.DataFrame(
        {
            "open": close * 0.999,
            "high": close * 1.005,
            "low": close * 0.995,
            "close": close,
            "volume": rng.integers(1_000_000, 5_000_000, periods),
        },
        index=dates,
    )


def test_dataset_is_cross_sectional_and_point_in_time() -> None:
    dataset = AlphaDatasetBuilder(
        AlphaDatasetConfig(min_history=252, horizon_days=5)
    ).build({"AAA": _bars(1), "BBB": _bars(2)}, _bars(3))

    assert dataset.index.names == ["date", "ticker"]
    assert {"AAA", "BBB"} == set(dataset.index.get_level_values("ticker"))
    assert "target_excess_return" in dataset.columns
    row = dataset.xs("AAA", level="ticker").iloc[0]
    assert pd.notna(row["return_20"])
    assert pd.notna(row["label_end_date"])


def test_features_do_not_change_when_future_bars_are_appended() -> None:
    base = _bars(1, 320)
    extended = _bars(1, 340)
    market_base = _bars(2, 320)
    market_extended = _bars(2, 340)

    config = AlphaDatasetConfig(min_history=252, horizon_days=5)
    builder = AlphaDatasetBuilder(config)
    base_ds = builder.build({"AAA": base}, market_base)
    extended_ds = builder.build({"AAA": extended}, market_extended)

    common = base_ds.index.intersection(extended_ds.index)
    feature = config.feature_columns[0]
    pd.testing.assert_series_equal(
        base_ds.loc[common, feature],
        extended_ds.loc[common, feature],
        check_names=False,
    )



def test_missing_ticker_session_does_not_compress_alpha_horizons() -> None:
    stock = _bars(11, periods=340)
    market = _bars(12, periods=340)
    missing_date = stock.index[270]
    stock = stock.drop(index=missing_date)

    # Restrict required features so the test isolates session alignment;
    # the production 252-session high/low features intentionally need a full
    # uninterrupted rolling window after a missing bar.
    config = AlphaDatasetConfig(
        min_history=20,
        horizon_days=5,
        feature_columns=("return_5",),
    )
    dataset = AlphaDatasetBuilder(config).build({"AAA": stock}, market)
    ticker_rows = dataset.xs("AAA", level="ticker")

    # The first available session after the missing bar must use the close
    # from exactly five market sessions earlier, not the fifth available
    # ticker observation (which would be six sessions earlier).
    first_after_gap = market.index[271]
    expected_after_gap = (
        stock.loc[first_after_gap, "close"] / stock.loc[market.index[266], "close"] - 1
    )
    assert ticker_rows.loc[first_after_gap, "return_5"] == pytest.approx(
        expected_after_gap
    )

    # Once rolling windows have recovered, the same calendar-based rule holds.
    valid_date = market.index[292]
    expected = stock.loc[valid_date, "close"] / stock.loc[market.index[287], "close"] - 1
    assert ticker_rows.loc[valid_date, "return_5"] == pytest.approx(expected)


def test_invalid_inputs_are_rejected() -> None:
    bad = _bars(1).drop(columns=["volume"])
    with pytest.raises(ValueError, match="missing required columns"):
        AlphaDatasetBuilder().build({"AAA": bad}, _bars(2))


@pytest.mark.parametrize("ticker", ["PARA", "CPWR", "EP", "GR"])
def test_alpha_quality_quarantine_does_not_change_operational_exclusions(
    ticker: str,
) -> None:
    assert is_excluded_from_alpha_history(ticker)
    assert not is_excluded_ticker(ticker)


def test_dataset_builder_excludes_non_snp_european_and_quarantined_tickers():
    stock = _bars(1)
    market = _bars(2)
    dataset = AlphaDatasetBuilder(
        AlphaDatasetConfig(min_history=252, horizon_days=5)
    ).build(
        {
            "AAA": stock,
            "ULVR.L": stock,
            "QRVO": _bars(4, periods=280),
            "CPWR": _bars(5),
            "PARA": _bars(6),
            "EP": _bars(7),
            "GR": _bars(8),
            "BBB": _bars(3),
        },
        market,
    )

    tickers = set(dataset.index.get_level_values("ticker"))
    assert tickers == {"AAA", "BBB", "QRVO"}
    assert "ULVR.L" not in tickers
    assert "PARA" not in tickers
    assert "CPWR" not in tickers
    assert "EP" not in tickers
    assert "GR" not in tickers
    # A retained delisted symbol contributes only within its stored history.
    qrvo_dates = dataset.xs("QRVO", level="ticker").index
    assert qrvo_dates.max() < _bars(4, periods=280).index.max()
