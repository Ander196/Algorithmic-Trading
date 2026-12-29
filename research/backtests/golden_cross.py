"""Historical Golden Cross portfolio backtest.

Input is a Supabase stock_prices CSV export. No data is downloaded or repaired.
All signals are formed at close and orders are filled at the following session's
open. Prices are the adjusted OHLC values stored by the ingestion pipeline.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED = {"ticker", "price_date", "open", "close", "adj_close", "volume"}
COST_BPS = {"low": 5.0, "base": 10.0, "stress": 20.0}
MAX_POSITIONS = 10
POSITION_CAP = 0.10
TRADING_DAYS = 252


def load_inputs(prices_path: Path, membership_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    prices = pd.read_csv(prices_path)
    missing = REQUIRED - set(prices.columns)
    if missing:
        raise ValueError(f"CSV missing required columns: {sorted(missing)}")
    prices["ticker"] = prices["ticker"].astype(str).str.strip().str.upper()
    prices["price_date"] = pd.to_datetime(prices["price_date"], errors="coerce")
    for col in ("open", "close", "adj_close", "volume"):
        prices[col] = pd.to_numeric(prices[col], errors="coerce")
    prices = prices.dropna(subset=["ticker", "price_date", "open", "adj_close"])
    prices = prices[(prices["open"] > 0) & (prices["adj_close"] > 0)]
    if prices.duplicated(["ticker", "price_date"]).any():
        dupes = int(prices.duplicated(["ticker", "price_date"]).sum())
        raise ValueError(f"Found {dupes} duplicate ticker/date rows; resolve source data first")
    prices = prices.sort_values(["ticker", "price_date"]).reset_index(drop=True)
    membership = pd.read_csv(membership_path, dtype=str).fillna("")
    required_membership = {"ticker", "start_date", "end_date_exclusive"}
    if not required_membership.issubset(membership.columns):
        raise ValueError("Membership CSV must contain ticker,start_date,end_date_exclusive")
    membership["ticker"] = membership["ticker"].str.strip().str.upper()
    membership["start_date"] = pd.to_datetime(membership["start_date"])
    membership["end_date_exclusive"] = pd.to_datetime(
        membership["end_date_exclusive"].replace("", pd.NA)
    )
    return prices, membership


def audit_data(prices: pd.DataFrame, membership: pd.DataFrame) -> dict:
    spy = prices.loc[prices.ticker == "SPY"]
    if spy.empty:
        raise ValueError("No SPY rows found in price CSV")
    start, end = spy.price_date.min(), spy.price_date.max()
    counts = prices.groupby("ticker").size()
    member_tickers = set(membership.ticker)
    data_tickers = set(prices.ticker) - {"SPY"}
    matched = data_tickers & member_tickers
    eligible = prices.loc[
        (prices.ticker == "SPY") | prices.ticker.isin(member_tickers)
    ]
    return {
        "input_rows": int(len(prices)),
        "input_tickers_including_spy": int(prices.ticker.nunique()),
        "membership_tickers": int(len(member_tickers)),
        "tickers_matching_membership": int(len(matched)),
        "tickers_without_membership_record": sorted(data_tickers - member_tickers),
        "rows_without_membership_record": int((~prices.ticker.isin(member_tickers | {"SPY"})).sum()),
        "duplicate_ticker_dates": int(prices.duplicated(["ticker", "price_date"]).sum()),
        "missing_adj_close_after_cleaning": int(prices.adj_close.isna().sum()),
        "tickers_with_fewer_than_300_rows": int((counts < 300).sum()),
        "spy_first_date": start.date().isoformat(),
        "spy_last_date": end.date().isoformat(),
        "price_file_last_date": prices.price_date.max().date().isoformat(),
        "backtest_end_date": end.date().isoformat(),
        "rows_after_membership_filter": int(len(eligible)),
        "assumption": "Evaluation ends on the last SPY date; no SPY values are forward-filled.",
    }


def build_features(prices: pd.DataFrame, membership: pd.DataFrame, end_date: pd.Timestamp) -> pd.DataFrame:
    chunks = []
    membership_by_ticker = {t: g for t, g in membership.groupby("ticker")}
    for ticker, raw in prices.loc[prices.price_date <= end_date].groupby("ticker", sort=False):
        if ticker == "SPY":
            frame = raw.copy()
        else:
            periods = membership_by_ticker.get(ticker)
            if periods is None:
                continue
            frame = raw.copy()
            eligible = pd.Series(False, index=frame.index)
            for row in periods.itertuples(index=False):
                mask = frame.price_date >= row.start_date
                if pd.notna(row.end_date_exclusive):
                    mask &= frame.price_date < row.end_date_exclusive
                eligible |= mask
            frame = frame.loc[eligible].copy()
        if frame.empty:
            continue
        frame = frame.sort_values("price_date").copy()
        px = frame["adj_close"]
        frame["sma50"] = px.rolling(50, min_periods=50).mean()
        frame["sma200"] = px.rolling(200, min_periods=200).mean()
        prev_above = frame["sma50"].shift(1) > frame["sma200"].shift(1)
        above = frame["sma50"] > frame["sma200"]
        frame["golden_cross"] = above & ~prev_above.fillna(False) & frame["sma200"].shift(1).notna()
        frame["death_cross"] = (~above) & prev_above.fillna(False) & frame["sma200"].notna()
        frame["momentum_12_1"] = px.shift(21) / px.shift(252) - 1.0
        frame["volatility_20"] = px.pct_change().rolling(20, min_periods=20).std() * np.sqrt(TRADING_DAYS)
        chunks.append(frame)
    result = pd.concat(chunks, ignore_index=True)
    return result.sort_values(["price_date", "ticker"]).reset_index(drop=True)


def _metrics(equity: pd.Series, daily_returns: pd.Series, trades: pd.DataFrame, exposure: pd.Series, turnover: float) -> dict:
    if equity.empty:
        return {}
    years = max((equity.index[-1] - equity.index[0]).days / 365.25, 1 / TRADING_DAYS)
    cagr = (equity.iloc[-1] / equity.iloc[0]) ** (1 / years) - 1 if equity.iloc[-1] > 0 else -1.0
    vol = daily_returns.std(ddof=1) * np.sqrt(TRADING_DAYS)
    sharpe = (daily_returns.mean() * TRADING_DAYS) / vol if vol > 0 else np.nan
    downside = daily_returns.clip(upper=0).pow(2).mean() ** 0.5 * np.sqrt(TRADING_DAYS)
    sortino = (daily_returns.mean() * TRADING_DAYS) / downside if downside > 0 else np.nan
    drawdown = equity / equity.cummax() - 1
    max_dd = float(drawdown.min())
    gross_profit = float(trades.loc[trades.net_return > 0, "net_pnl"].sum()) if not trades.empty else 0.0
    gross_loss = float(-trades.loc[trades.net_return < 0, "net_pnl"].sum()) if not trades.empty else 0.0
    return {
        "start": equity.index[0].date().isoformat(),
        "end": equity.index[-1].date().isoformat(),
        "final_equity": float(equity.iloc[-1]),
        "cagr": float(cagr),
        "annualized_volatility": float(vol),
        "sharpe": float(sharpe) if np.isfinite(sharpe) else None,
        "sortino": float(sortino) if np.isfinite(sortino) else None,
        "max_drawdown": max_dd,
        "calmar": float(cagr / abs(max_dd)) if max_dd < 0 else None,
        "trade_count": int(len(trades)),
        "win_rate": float((trades.net_return > 0).mean()) if not trades.empty else None,
        "profit_factor": float(gross_profit / gross_loss) if gross_loss > 0 else None,
        "expectancy_per_trade": float(trades.net_return.mean()) if not trades.empty else None,
        "average_holding_sessions": float(trades.holding_sessions.mean()) if not trades.empty else None,
        "exposure": float(exposure.mean()),
        "turnover": float(turnover),
    }


def run_strategy(features: pd.DataFrame, strategy: str, cost_bps: float = 10.0, initial_cash: float = 100_000.0) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    if strategy not in {"A", "B", "C", "D"}:
        raise ValueError("strategy must be A, B, C or D")
    spy = features.loc[features.ticker == "SPY"].set_index("price_date").sort_index()
    spy["market_sma200"] = spy.adj_close.rolling(200, min_periods=200).mean()
    market_ok = (spy.adj_close > spy.market_sma200).to_dict()
    spy_dates = list(spy.index)
    date_pos = {d: i for i, d in enumerate(spy_dates)}
    by_ticker = {t: g.set_index("price_date").sort_index() for t, g in features.loc[features.ticker != "SPY"].groupby("ticker")}
    dates = spy.index
    cash = float(initial_cash)
    positions: dict[str, dict] = {}
    trades, daily = [], []
    total_turnover = 0.0
    cost_rate = cost_bps / 10_000.0
    for i, day in enumerate(dates):
        # Signals observed at the previous close are executed at today's open.
        if i > 0:
            signal_day = dates[i - 1]
            # Exit positions on a Death Cross from the previous completed session.
            for ticker in list(positions):
                frame = by_ticker[ticker]
                if signal_day in frame.index and bool(frame.at[signal_day, "death_cross"]):
                    if day in frame.index:
                        px = float(frame.at[day, "open"])
                        pos = positions.pop(ticker)
                        value = pos["shares"] * px
                        fee = value * cost_rate
                        cash += value - fee
                        total_turnover += value
                        net_pnl = value - fee - pos["entry_cost_basis"]
                        trades.append({
                            "ticker": ticker, "entry_date": pos["entry_date"].date().isoformat(),
                            "exit_date": day.date().isoformat(), "entry_price": pos["entry_price"],
                            "exit_price": px, "shares": pos["shares"], "net_pnl": net_pnl,
                            "net_return": net_pnl / pos["entry_cost_basis"],
                            "holding_sessions": i - pos["entry_index"],
                        })
            # Entries are ranked using information available at signal-day close.
            if strategy in {"B", "C", "D"} and not market_ok.get(signal_day, False):
                candidates = []
            else:
                candidates = []
                for ticker, frame in by_ticker.items():
                    if ticker in positions or signal_day not in frame.index or day not in frame.index:
                        continue
                    row = frame.loc[signal_day]
                    if not bool(row["golden_cross"]):
                        continue
                    mom = row["momentum_12_1"]
                    vol = row["volatility_20"]
                    if strategy in {"C", "D"} and (pd.isna(mom) or mom <= 0):
                        continue
                    if strategy == "D" and (pd.isna(vol) or vol <= 0):
                        continue
                    candidates.append((ticker, float(mom) if pd.notna(mom) else -np.inf,
                                       float(vol) if pd.notna(vol) else np.nan))
                if strategy in {"C", "D"}:
                    candidates.sort(key=lambda x: (-x[1], x[0]))
                else:
                    candidates.sort(key=lambda x: x[0])
            slots = max(0, MAX_POSITIONS - len(positions))
            selected = candidates[:slots]
            if selected:
                if strategy == "D":
                    inv = np.array([1.0 / x[2] for x in selected], dtype=float)
                    weights = np.minimum(POSITION_CAP, inv / inv.sum())
                else:
                    weights = np.full(len(selected), POSITION_CAP)
                equity_before = cash + sum(
                    p["shares"] * float(by_ticker[t].at[signal_day, "adj_close"])
                    for t, p in positions.items()
                    if signal_day in by_ticker[t].index
                )
                for (ticker, _, _), weight in zip(selected, weights):
                    frame = by_ticker[ticker]
                    px = float(frame.at[day, "open"])
                    budget = min(cash, equity_before * float(weight))
                    if budget <= 0:
                        continue
                    fee = budget * cost_rate
                    shares = (budget - fee) / px
                    if shares <= 0:
                        continue
                    cash -= budget
                    total_turnover += budget
                    positions[ticker] = {
                        "shares": shares, "entry_date": day, "entry_index": i,
                        "entry_price": px, "entry_cost_basis": budget,
                    }
        # Mark holdings at adjusted close. If a symbol has no row today, carry
        # its last observed close; the audit and report expose incomplete data.
        holdings_value = 0.0
        for ticker, pos in positions.items():
            frame = by_ticker[ticker]
            hist = frame.loc[frame.index <= day]
            if not hist.empty:
                holdings_value += pos["shares"] * float(hist.iloc[-1]["adj_close"])
        equity = cash + holdings_value
        daily.append({
            "date": day, "equity": equity, "cash": cash,
            "positions": len(positions), "exposure": holdings_value / equity if equity else 0.0,
        })
    # Open positions are marked to final close and reported as open, not fabricated exits.
    daily_frame = pd.DataFrame(daily).set_index("date")
    equity = daily_frame.equity
    daily_returns = equity.pct_change().fillna(0.0)
    exposure = daily_frame.exposure
    trade_frame = pd.DataFrame(trades, columns=[
        "ticker", "entry_date", "exit_date", "entry_price", "exit_price",
        "shares", "net_pnl", "net_return", "holding_sessions"
    ])
    summary = _metrics(equity, daily_returns, trade_frame, exposure, total_turnover / initial_cash)
    summary.update({"strategy": strategy, "cost_bps_per_side": cost_bps,
                    "initial_cash": initial_cash, "open_positions_at_end": len(positions)})
    return summary, daily_frame.reset_index(), trade_frame


def run_benchmarks(features: pd.DataFrame, initial_cash: float = 100_000.0) -> dict:
    spy = features.loc[features.ticker == "SPY"].sort_values("price_date").copy()
    spy = spy.set_index("price_date")
    returns = spy.adj_close.pct_change().fillna(0.0)
    buy_hold = initial_cash * (1 + returns).cumprod()
    sma = spy.adj_close.rolling(200, min_periods=200).mean()
    exposure = (spy.adj_close.shift(1) > sma.shift(1)).fillna(False).astype(float)
    trend_returns = returns * exposure
    trend = initial_cash * (1 + trend_returns).cumprod()
    def compact(eq, r, name):
        dd = eq / eq.cummax() - 1
        years = max((eq.index[-1] - eq.index[0]).days / 365.25, 1 / TRADING_DAYS)
        cagr = (eq.iloc[-1] / eq.iloc[0]) ** (1 / years) - 1
        vol = r.std(ddof=1) * np.sqrt(TRADING_DAYS)
        return {"strategy": name, "final_equity": float(eq.iloc[-1]), "cagr": float(cagr),
                "annualized_volatility": float(vol),
                "sharpe": float(r.mean() * TRADING_DAYS / vol) if vol else None,
                "max_drawdown": float(dd.min()), "exposure": float((exposure if name.endswith("SMA200") else pd.Series(1, index=eq.index)).mean())}
    return {"SPY_buy_hold": compact(buy_hold, returns, "SPY Buy & Hold"),
            "SPY_SMA200": compact(trend, trend_returns, "SPY SMA200")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True, type=Path, help="Supabase stock_prices CSV export")
    parser.add_argument("--membership", type=Path, default=Path("data/sp500_membership.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("research/reports/golden_cross"))
    parser.add_argument("--initial-cash", type=float, default=100_000.0)
    args = parser.parse_args()
    prices, membership = load_inputs(args.csv, args.membership)
    audit = audit_data(prices, membership)
    features = build_features(prices, membership, pd.Timestamp(audit["spy_last_date"]))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "data_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    rows = []
    for cost_name, bps in COST_BPS.items():
        for strategy in "ABCD":
            summary, daily, trades = run_strategy(features, strategy, bps, args.initial_cash)
            rows.append(summary)
            suffix = f"{strategy}_{cost_name}"
            daily.to_csv(args.output_dir / f"equity_{suffix}.csv", index=False)
            trades.to_csv(args.output_dir / f"trades_{suffix}.csv", index=False)
    benchmarks = run_benchmarks(features, args.initial_cash)
    report = {"data_audit": audit, "benchmarks": benchmarks, "strategies": rows,
              "strategy_definitions": {
                  "A": "Golden Cross; alphabetical ticker tie-break; max 10 concurrent 10%-NAV entries.",
                  "B": "A plus SPY close above its SMA200 for new entries.",
                  "C": "B plus positive 12-1 momentum; rank highest momentum first.",
                  "D": "C plus inverse 20-session annualized volatility sizing, max 10% NAV per entry.",
              },
              "execution": "Signal at close T; entry/exit at next available session open; adjusted OHLC; costs per side.",
              "exit": "Death Cross at close; exit next available ticker session open.",
              "limitations": ["Positions with no subsequent death cross remain marked to last available adjusted close.",
                              "No borrow, leverage, taxes, or market impact beyond the selected fixed bps cost.",
                              "No historical data is synthesized or forward-filled for signal generation."]}
    (args.output_dir / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    pd.DataFrame(rows).to_csv(args.output_dir / "strategy_metrics.csv", index=False)
    print(json.dumps({"audit": audit, "benchmarks": benchmarks,
                      "metrics": rows}, indent=2))


if __name__ == "__main__":
    main()
