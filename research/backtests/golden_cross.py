"""Historical Golden Cross portfolio backtest using a Supabase stock_prices CSV.

Signals are formed from adjusted closes at a completed session close. Orders
execute at the next available ticker session's adjusted open. No market data is
downloaded, interpolated, or synthesized.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv

from jobs.common import get_supabase_client

REQUIRED = {"ticker", "price_date", "open", "close", "adj_close", "volume"}
COST_BPS = {"low": 5.0, "base": 10.0, "stress": 20.0}
MAX_POSITIONS = 10
POSITION_CAP = 0.10
TRADING_DAYS = 252
SPLITS = {
    "development": ("2000-01-03", "2012-12-31"),
    "validation": ("2013-01-01", "2018-12-31"),
    "out_of_sample": ("2019-01-01", None),
}


def load_prices_from_supabase(client, membership: pd.DataFrame, page_size: int = 1000) -> pd.DataFrame:
    """Read all available S&P 500 constituent and SPY rows from stock_prices.

    The query is paginated in stable ticker/date order. Missing sessions are
    retained as missing: no dates or prices are forward-filled or synthesized.
    """
    tickers = sorted(set(membership["ticker"].dropna().astype(str).str.upper()) | {"SPY"})
    batches = [tickers[i:i + 40] for i in range(0, len(tickers), 40)]
    rows: list[dict] = []
    for batch_number, ticker_batch in enumerate(batches, start=1):
        offset = 0
        while True:
            response = (
                client.table("stock_prices")
                .select("ticker,price_date,open,high,low,close,adj_close,volume")
                .in_("ticker", ticker_batch)
                .order("ticker")
                .order("price_date")
                .range(offset, offset + page_size - 1)
                .execute()
            )
            page = response.data or []
            if not page:
                break
            rows.extend(page)
            offset += len(page)
            if len(page) < page_size:
                break
        print(f"Supabase batch {batch_number}/{len(batches)}: {offset:,} rows")

    if not rows:
        raise ValueError("Supabase stock_prices returned no rows for S&P 500 members or SPY")
    prices = pd.DataFrame(rows)
    prices["ticker"] = prices["ticker"].astype(str).str.strip().str.upper()
    prices["price_date"] = pd.to_datetime(prices["price_date"], errors="coerce")
    for col in ("open", "high", "low", "close", "adj_close", "volume"):
        prices[col] = pd.to_numeric(prices[col], errors="coerce")
    prices = prices.dropna(subset=["ticker", "price_date", "open", "close", "adj_close"])
    prices = prices[
        (prices["open"] > 0) & (prices["close"] > 0) & (prices["adj_close"] > 0)
    ]
    prices = prices.sort_values(["ticker", "price_date"]).reset_index(drop=True)
    if prices.duplicated(["ticker", "price_date"]).any():
        dupes = int(prices.duplicated(["ticker", "price_date"]).sum())
        raise ValueError(f"Supabase returned {dupes} duplicate ticker/date rows")
    return prices


def load_membership(membership_path: Path) -> pd.DataFrame:
    membership = pd.read_csv(membership_path, dtype=str).fillna("")
    required_membership = {"ticker", "start_date", "end_date_exclusive"}
    if not required_membership.issubset(membership.columns):
        raise ValueError("Membership CSV must contain ticker,start_date,end_date_exclusive")
    membership["ticker"] = membership["ticker"].str.strip().str.upper()
    membership["start_date"] = pd.to_datetime(membership["start_date"], errors="coerce")
    membership["end_date_exclusive"] = pd.to_datetime(
        membership["end_date_exclusive"].replace("", pd.NA), errors="coerce"
    )
    if membership["start_date"].isna().any():
        raise ValueError("Membership CSV contains invalid start_date values")
    return membership

def _membership_mask(frame: pd.DataFrame, periods: pd.DataFrame | None) -> pd.Series:
    eligible = pd.Series(False, index=frame.index)
    if periods is None:
        return eligible
    for row in periods.itertuples(index=False):
        mask = frame["price_date"] >= row.start_date
        if pd.notna(row.end_date_exclusive):
            mask &= frame["price_date"] < row.end_date_exclusive
        eligible |= mask
    return eligible


def audit_data(prices: pd.DataFrame, membership: pd.DataFrame) -> dict:
    spy = prices.loc[prices.ticker == "SPY"]
    if spy.empty:
        raise ValueError("No SPY rows found in price CSV")
    start, end = spy.price_date.min(), spy.price_date.max()
    counts = prices.groupby("ticker").size()
    member_tickers = set(membership.ticker)
    data_tickers = set(prices.ticker) - {"SPY"}
    matched = data_tickers & member_tickers
    eligible = prices.loc[(prices.ticker == "SPY") | prices.ticker.isin(member_tickers)]
    adjustment = prices["adj_close"] / prices["close"]
    return {
        "input_rows": int(len(prices)),
        "input_tickers_including_spy": int(prices.ticker.nunique()),
        "membership_tickers": int(len(member_tickers)),
        "tickers_matching_membership": int(len(matched)),
        "tickers_without_membership_record": sorted(data_tickers - member_tickers),
        "rows_without_membership_record": int((~prices.ticker.isin(member_tickers | {"SPY"})).sum()),
        "duplicate_ticker_dates": int(prices.duplicated(["ticker", "price_date"]).sum()),
        "tickers_with_fewer_than_300_rows": int((counts < 300).sum()),
        "spy_first_date": start.date().isoformat(),
        "spy_last_date": end.date().isoformat(),
        "stock_prices_last_date": prices.price_date.max().date().isoformat(),
        "backtest_end_date": end.date().isoformat(),
        "rows_after_membership_filter": int(len(eligible)),
        "adjustment_factor_min": float(adjustment.min()),
        "adjustment_factor_median": float(adjustment.median()),
        "adjustment_factor_max": float(adjustment.max()),
        "assumptions": [
            "The backtest ends on the last SPY date; no SPY values are forward-filled.",
            "S&P 500 membership is point-in-time from data/sp500_membership.csv.",
            "Adjusted OHLC is approximated by multiplying raw OHLC by adj_close / close.",
            "Missing ticker observations are not synthesized; stale marks are valuation-only.",
        ],
    }


def build_features(
    prices: pd.DataFrame,
    membership: pd.DataFrame,
    end_date: pd.Timestamp,
    short_period: int = 50,
    long_period: int = 200,
) -> pd.DataFrame:
    """Calculate indicators on continuous price history, then tag membership."""
    if not (0 < short_period < long_period):
        raise ValueError("Require 0 < short_period < long_period")
    membership_by_ticker = {t: g for t, g in membership.groupby("ticker")}
    chunks = []
    for ticker, raw in prices.loc[prices.price_date <= end_date].groupby("ticker", sort=False):
        if ticker != "SPY" and ticker not in membership_by_ticker:
            continue
        frame = raw.sort_values("price_date").copy()
        factor = frame["adj_close"] / frame["close"]
        frame["adj_open"] = frame["open"] * factor
        frame["adj_high"] = frame["high"] * factor if "high" in frame else np.nan
        frame["adj_low"] = frame["low"] * factor if "low" in frame else np.nan
        px = frame["adj_close"]
        frame["sma_short"] = px.rolling(short_period, min_periods=short_period).mean()
        frame["sma_long"] = px.rolling(long_period, min_periods=long_period).mean()
        above = frame["sma_short"] > frame["sma_long"]
        previous_above = above.shift(1, fill_value=False).astype(bool)
        valid_previous = frame["sma_long"].shift(1).notna()
        frame["golden_cross"] = above & ~previous_above & valid_previous
        frame["death_cross"] = ~above & previous_above & frame["sma_long"].notna()
        frame["momentum_12_1"] = px.shift(21) / px.shift(252) - 1.0
        frame["volatility_20"] = px.pct_change().rolling(20, min_periods=20).std() * np.sqrt(TRADING_DAYS)
        if ticker == "SPY":
            frame["in_universe"] = True
        else:
            frame["in_universe"] = _membership_mask(frame, membership_by_ticker[ticker]).to_numpy()
        chunks.append(frame)
    if not chunks:
        raise ValueError("No eligible price histories after membership filtering")
    return pd.concat(chunks, ignore_index=True).sort_values(
        ["price_date", "ticker"]
    ).reset_index(drop=True)


def _metrics(equity: pd.Series, trades: pd.DataFrame, exposure: pd.Series, turnover: float) -> dict:
    if equity.empty:
        return {}
    returns = equity.pct_change().fillna(0.0)
    years = max((equity.index[-1] - equity.index[0]).days / 365.25, 1 / TRADING_DAYS)
    cagr = (equity.iloc[-1] / equity.iloc[0]) ** (1 / years) - 1 if equity.iloc[-1] > 0 else -1.0
    vol = returns.std(ddof=1) * np.sqrt(TRADING_DAYS)
    downside = returns.clip(upper=0).pow(2).mean() ** 0.5 * np.sqrt(TRADING_DAYS)
    drawdown = equity / equity.cummax() - 1
    gross_profit = float(trades.loc[trades.net_pnl > 0, "net_pnl"].sum()) if not trades.empty else 0.0
    gross_loss = float(-trades.loc[trades.net_pnl < 0, "net_pnl"].sum()) if not trades.empty else 0.0
    return {
        "start": equity.index[0].date().isoformat(),
        "end": equity.index[-1].date().isoformat(),
        "final_equity": float(equity.iloc[-1]),
        "cagr": float(cagr),
        "annualized_volatility": float(vol),
        "sharpe": float(returns.mean() * TRADING_DAYS / vol) if vol > 0 else None,
        "sortino": float(returns.mean() * TRADING_DAYS / downside) if downside > 0 else None,
        "max_drawdown": float(drawdown.min()),
        "calmar": float(cagr / abs(drawdown.min())) if drawdown.min() < 0 else None,
        "trade_count": int(len(trades)),
        "win_rate": float((trades.net_return > 0).mean()) if not trades.empty else None,
        "profit_factor": float(gross_profit / gross_loss) if gross_loss > 0 else None,
        "expectancy_per_trade": float(trades.net_return.mean()) if not trades.empty else None,
        "average_holding_sessions": float(trades.holding_sessions.mean()) if not trades.empty else None,
        "exposure": float(exposure.mean()),
        "turnover": float(turnover),
    }


def run_strategy(
    features: pd.DataFrame,
    strategy: str,
    cost_bps: float = 10.0,
    initial_cash: float = 100_000.0,
    start_date: str | None = None,
    end_date: str | None = None,
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    if strategy not in {"A", "B", "C", "D"}:
        raise ValueError("strategy must be A, B, C or D")
    spy = features.loc[features.ticker == "SPY"].set_index("price_date").sort_index()
    if spy.empty:
        raise ValueError("SPY feature history is empty")
    market_sma = spy.adj_close.rolling(200, min_periods=200).mean()
    market_ok = (spy.adj_close > market_sma).to_dict()
    all_dates = list(spy.index)
    start = pd.Timestamp(start_date) if start_date else all_dates[0]
    end = pd.Timestamp(end_date) if end_date else all_dates[-1]
    dates = [d for d in all_dates if start <= d <= end]
    by_ticker = {
        t: g.set_index("price_date").sort_index()
        for t, g in features.loc[features.ticker != "SPY"].groupby("ticker")
    }
    cash = float(initial_cash)
    positions: dict[str, dict] = {}
    trades, daily = [], []
    total_turnover = 0.0
    cost_rate = cost_bps / 10_000.0

    for day in dates:
        # A ticker's previous available bar is the signal; today's first
        # available bar after it is the executable next-session open.
        candidates = []
        for ticker, frame in by_ticker.items():
            if day not in frame.index:
                continue
            loc = frame.index.get_loc(day)
            if not isinstance(loc, (int, np.integer)) or loc == 0:
                continue
            signal = frame.iloc[loc - 1]
            current = frame.iloc[loc]
            if ticker in positions:
                should_exit = bool(signal["death_cross"]) or not bool(current["in_universe"])
                if should_exit:
                    px = float(current["adj_open"])
                    pos = positions.pop(ticker)
                    proceeds = pos["shares"] * px
                    fee = proceeds * cost_rate
                    cash += proceeds - fee
                    total_turnover += proceeds
                    net_pnl = proceeds - fee - pos["entry_cost_basis"]
                    trades.append({
                        "ticker": ticker, "entry_date": pos["entry_date"].date().isoformat(),
                        "exit_date": day.date().isoformat(), "entry_price_adj": pos["entry_price"],
                        "exit_price_adj": px, "shares": pos["shares"], "net_pnl": net_pnl,
                        "net_return": net_pnl / pos["entry_cost_basis"],
                        "holding_sessions": int((day - pos["entry_date"]).days),
                        "exit_reason": "death_cross" if bool(signal["death_cross"]) else "membership_end",
                    })
                continue
            if (not bool(signal["golden_cross"]) or not bool(signal["in_universe"])
                    or not bool(current["in_universe"])):
                continue
            if strategy in {"B", "C", "D"} and not market_ok.get(signal.name, False):
                continue
            momentum = signal["momentum_12_1"]
            volatility = signal["volatility_20"]
            if strategy in {"C", "D"} and (pd.isna(momentum) or momentum <= 0):
                continue
            if strategy == "D" and (pd.isna(volatility) or volatility <= 0):
                continue
            candidates.append((ticker, float(momentum) if pd.notna(momentum) else -np.inf,
                               float(volatility) if pd.notna(volatility) else np.nan,
                               float(current["adj_open"])))

        candidates.sort(key=(lambda x: (-x[1], x[0])) if strategy in {"C", "D"} else (lambda x: x[0]))
        slots = max(0, MAX_POSITIONS - len(positions))
        selected = candidates[:slots]
        if selected:
            equity_before = cash + sum(
                p["shares"] * float(by_ticker[t].loc[:day].iloc[-1]["adj_close"])
                for t, p in positions.items() if not by_ticker[t].loc[:day].empty
            )
            if strategy == "D":
                inv = np.array([1.0 / x[2] for x in selected], dtype=float)
                weights = np.minimum(POSITION_CAP, inv / inv.sum())
            else:
                weights = np.full(len(selected), POSITION_CAP)
            for (ticker, _, _, px), weight in zip(selected, weights):
                budget = min(cash, equity_before * float(weight))
                if budget <= 0 or not np.isfinite(px) or px <= 0:
                    continue
                fee = budget * cost_rate
                shares = (budget - fee) / px
                cash -= budget
                total_turnover += budget
                positions[ticker] = {
                    "shares": shares, "entry_date": day, "entry_price": px,
                    "entry_cost_basis": budget,
                }

        holdings_value = 0.0
        for ticker, pos in positions.items():
            hist = by_ticker[ticker].loc[:day]
            if not hist.empty:
                holdings_value += pos["shares"] * float(hist.iloc[-1]["adj_close"])
        equity = cash + holdings_value
        daily.append({"date": day, "equity": equity, "cash": cash,
                      "positions": len(positions),
                      "exposure": holdings_value / equity if equity else 0.0})

    daily_frame = pd.DataFrame(daily).set_index("date")
    trade_frame = pd.DataFrame(trades, columns=[
        "ticker", "entry_date", "exit_date", "entry_price_adj", "exit_price_adj",
        "shares", "net_pnl", "net_return", "holding_sessions", "exit_reason",
    ])
    summary = _metrics(daily_frame.equity, trade_frame, daily_frame.exposure,
                       total_turnover / initial_cash)
    summary.update({"strategy": strategy, "cost_bps_per_side": cost_bps,
                    "initial_cash": initial_cash, "open_positions_at_end": len(positions)})
    return summary, daily_frame.reset_index(), trade_frame


def run_benchmarks(features: pd.DataFrame, initial_cash: float = 100_000.0,
                   start_date: str | None = None, end_date: str | None = None) -> dict:
    spy = features.loc[features.ticker == "SPY"].sort_values("price_date").set_index("price_date")
    start = pd.Timestamp(start_date) if start_date else spy.index[0]
    end = pd.Timestamp(end_date) if end_date else spy.index[-1]
    returns = spy.adj_close.pct_change().fillna(0.0)
    sma = spy.adj_close.rolling(200, min_periods=200).mean()
    exposure = (spy.adj_close.shift(1) > sma.shift(1)).fillna(False).astype(float)
    frame = pd.DataFrame({"buy_hold": returns, "sma200": returns * exposure}).loc[start:end]
    result = {}
    for key, series in frame.items():
        equity = initial_cash * (1 + series).cumprod()
        years = max((equity.index[-1] - equity.index[0]).days / 365.25, 1 / TRADING_DAYS)
        vol = series.std(ddof=1) * np.sqrt(TRADING_DAYS)
        dd = equity / equity.cummax() - 1
        result[key] = {
            "final_equity": float(equity.iloc[-1]),
            "cagr": float((equity.iloc[-1] / initial_cash) ** (1 / years) - 1),
            "annualized_volatility": float(vol),
            "sharpe": float(series.mean() * TRADING_DAYS / vol) if vol > 0 else None,
            "max_drawdown": float(dd.min()),
            "exposure": 1.0 if key == "buy_hold" else float(exposure.loc[start:end].mean()),
        }
    return result


def run_all(features: pd.DataFrame, initial_cash: float, output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for cost_name, bps in COST_BPS.items():
        for strategy in "ABCD":
            summary, daily, trades = run_strategy(features, strategy, bps, initial_cash)
            rows.append(summary)
            suffix = f"{strategy}_{cost_name}"
            daily.to_csv(output_dir / f"equity_{suffix}.csv", index=False)
            trades.to_csv(output_dir / f"trades_{suffix}.csv", index=False)

    benchmarks = run_benchmarks(features, initial_cash)
    split_results = {}
    for split_name, (start, end) in SPLITS.items():
        split_results[split_name] = {
            "benchmarks": run_benchmarks(features, initial_cash, start, end),
            "strategies": [
                run_strategy(features, strategy, COST_BPS["base"], initial_cash, start, end)[0]
                for strategy in "ABCD"
            ],
        }
    report = {
        "benchmarks": benchmarks,
        "strategies": rows,
        "chronological_splits": split_results,
        "strategy_definitions": {
            "A": "Golden Cross; alphabetical ticker tie-break; max 10 concurrent 10%-NAV entries.",
            "B": "A plus SPY close above its SMA200 for new entries.",
            "C": "B plus positive 12-1 momentum; highest momentum first.",
            "D": "C plus inverse 20-session annualized volatility sizing; max 10% NAV per entry.",
        },
        "execution": "Signal at a completed ticker close; execute at the next available ticker session adjusted open.",
        "exit": "Death Cross or end of S&P 500 membership; execute at next available ticker session adjusted open.",
        "costs": "5, 10 and 20 basis points per side.",
        "limitations": [
            "Adjusted OHLC is reconstructed with adj_close / close because the export has no adjusted-open column.",
            "A position with no subsequent ticker observations remains marked at its last observed adjusted close.",
            "No taxes, borrow, leverage, or market impact beyond fixed transaction costs.",
            "Chronological splits restart with cash and do not carry positions across split boundaries.",
        ],
    }
    (output_dir / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    pd.DataFrame(rows).to_csv(output_dir / "strategy_metrics.csv", index=False)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--membership", type=Path, default=Path("data/sp500_membership.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("research/reports/golden_cross"))
    parser.add_argument("--initial-cash", type=float, default=100_000.0)
    args = parser.parse_args()
    load_dotenv(".env.secrets")
    membership = load_membership(args.membership)
    client = get_supabase_client()
    prices = load_prices_from_supabase(client, membership)
    audit = audit_data(prices, membership)
    features = build_features(prices, membership, pd.Timestamp(audit["spy_last_date"]))
    report = run_all(features, args.initial_cash, args.output_dir)
    report["data_audit"] = audit
    (args.output_dir / "data_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    (args.output_dir / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(json.dumps({"data_audit": audit, "benchmarks": report["benchmarks"],
                      "strategies": report["strategies"]}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
