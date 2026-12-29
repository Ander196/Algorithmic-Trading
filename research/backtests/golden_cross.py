"""Historical point-in-time Golden Cross portfolio backtest.

Reads prices directly from Supabase stock_prices. Missing observations are
never filled or synthesized. Adjusted OHLC is reconstructed with adj_close /
close in accordance with the repository's stock_prices contract.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv

from jobs.common import get_supabase_client

COST_BPS = {"low": 5.0, "base": 10.0, "stress": 20.0}
MAX_POSITIONS = 10
POSITION_CAP = 0.10
TRADING_DAYS = 252
MAX_SIGNAL_STALENESS_SESSIONS = 1
MAX_MARK_STALENESS_CALENDAR_DAYS = 7
SPLITS = {
    "development": ("2000-01-03", "2012-12-31"),
    "validation": ("2013-01-01", "2018-12-31"),
    "out_of_sample": ("2019-01-01", None),
}


def load_prices_from_supabase(client, membership: pd.DataFrame, page_size: int = 1000) -> pd.DataFrame:
    """Load available rows for all historical constituents and SPY."""
    tickers = sorted(set(membership["ticker"].dropna().astype(str).str.upper()) | {"SPY"})
    rows: list[dict] = []
    batches = [tickers[i:i + 40] for i in range(0, len(tickers), 40)]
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
    prices = prices.dropna(subset=["ticker", "price_date", "open", "high", "low", "close", "adj_close"])
    prices = prices[(prices[["open", "high", "low", "close", "adj_close"]] > 0).all(axis=1)].copy()
    prices = prices.sort_values(["ticker", "price_date"]).reset_index(drop=True)
    if prices.duplicated(["ticker", "price_date"]).any():
        dupes = int(prices.duplicated(["ticker", "price_date"]).sum())
        raise ValueError(f"Supabase returned {dupes} duplicate ticker/date rows")
    return prices


def load_membership(membership_path: Path) -> pd.DataFrame:
    membership = pd.read_csv(membership_path, dtype=str).fillna("")
    required = {"ticker", "start_date", "end_date_exclusive"}
    if not required.issubset(membership.columns):
        raise ValueError("Membership CSV must contain ticker,start_date,end_date_exclusive")
    membership["ticker"] = membership["ticker"].str.strip().str.upper()
    membership["start_date"] = pd.to_datetime(membership["start_date"], errors="coerce")
    membership["end_date_exclusive"] = pd.to_datetime(
        membership["end_date_exclusive"].replace("", pd.NA), errors="coerce"
    )
    if membership["start_date"].isna().any():
        raise ValueError("Membership CSV contains invalid start_date values")
    membership = membership.sort_values(["ticker", "start_date"]).reset_index(drop=True)
    if membership.duplicated(["ticker", "start_date"]).any():
        raise ValueError("Membership CSV contains duplicate ticker/start_date periods")
    for ticker, group in membership.groupby("ticker"):
        rows = list(group.itertuples(index=False))
        for previous, following in zip(rows, rows[1:]):
            if pd.isna(previous.end_date_exclusive) or previous.end_date_exclusive > following.start_date:
                raise ValueError(f"Overlapping membership periods for {ticker}")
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


def _membership_period_for_date(membership: pd.DataFrame, ticker: str, day: pd.Timestamp):
    periods = membership.loc[
        (membership.ticker == ticker)
        & (membership.start_date <= day)
        & (membership.end_date_exclusive.isna() | (membership.end_date_exclusive > day))
    ]
    if periods.empty:
        return None
    return periods.iloc[-1]


def audit_data(prices: pd.DataFrame, membership: pd.DataFrame) -> dict:
    spy = prices.loc[prices.ticker == "SPY"]
    if spy.empty:
        raise ValueError("No SPY rows found in stock_prices")
    start, end = spy.price_date.min(), spy.price_date.max()
    counts = prices.groupby("ticker").size()
    member_tickers = set(membership.ticker)
    data_tickers = set(prices.ticker) - {"SPY"}
    matched = data_tickers & member_tickers
    member_rows = prices.loc[prices.ticker != "SPY"].copy()
    member_rows["in_membership_period"] = False
    periods_by_ticker = {t: g for t, g in membership.groupby("ticker")}
    for ticker, indexes in member_rows.groupby("ticker").groups.items():
        member_rows.loc[indexes, "in_membership_period"] = _membership_mask(
            member_rows.loc[indexes], periods_by_ticker.get(ticker)
        ).to_numpy()
    factor = prices["adj_close"] / prices["close"]
    factor_spread = prices.assign(_factor=factor).groupby("ticker")["_factor"].agg(
        lambda values: float(values.max() - values.min())
    )
    factor_is_one = bool(np.allclose(factor.to_numpy(), 1.0, rtol=0, atol=1e-10))
    return {
        "input_rows": int(len(prices)),
        "input_tickers_including_spy": int(prices.ticker.nunique()),
        "membership_periods": int(len(membership)),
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
        "rows_inside_point_in_time_membership": int(member_rows.in_membership_period.sum()),
        "rows_outside_point_in_time_membership": int((~member_rows.in_membership_period).sum()),
        "adjustment_factor_min": float(factor.min()),
        "adjustment_factor_median": float(factor.median()),
        "adjustment_factor_max": float(factor.max()),
        "tickers_with_varying_adjustment_factor": int((factor_spread > 1e-8).sum()),
        "adjustment_factor_identically_one": factor_is_one,
        "price_adjustment_warning": (
            "adj_close equals close for every row. The schema documents adj_close as split/dividend adjusted, "
            "but this dataset does not evidence that adjustment. Verify upstream ingestion/provider."
            if factor_is_one else None
        ),
        "assumptions": [
            "The backtest ends on the last SPY session; no SPY values are forward-filled.",
            "Membership uses half-open [start_date, end_date_exclusive) historical intervals.",
            "Adjusted OHLC is reconstructed from raw OHLC multiplied by adj_close / close.",
            "No missing ticker sessions or prices are synthesized.",
            "Marks older than the configured staleness threshold are excluded and reported.",
        ],
    }


def build_features(prices: pd.DataFrame, membership: pd.DataFrame, end_date: pd.Timestamp,
                   short_period: int = 50, long_period: int = 200) -> pd.DataFrame:
    """Calculate indicators on continuous price history and tag PIT membership."""
    if not (0 < short_period < long_period):
        raise ValueError("Require 0 < short_period < long_period")
    membership_by_ticker = {t: g for t, g in membership.groupby("ticker")}
    chunks = []
    for ticker, raw in prices.loc[prices.price_date <= end_date].groupby("ticker", sort=False):
        if ticker != "SPY" and ticker not in membership_by_ticker:
            continue
        frame = raw.sort_values("price_date").copy()
        factor = frame["adj_close"] / frame["close"]
        frame["adjustment_factor"] = factor
        frame["adj_open"] = frame["open"] * factor
        frame["adj_high"] = frame["high"] * factor
        frame["adj_low"] = frame["low"] * factor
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
        frame["in_universe"] = True if ticker == "SPY" else _membership_mask(
            frame, membership_by_ticker[ticker]
        ).to_numpy()
        chunks.append(frame)
    if not chunks:
        raise ValueError("No eligible price histories after membership filtering")
    return pd.concat(chunks, ignore_index=True).sort_values(["price_date", "ticker"]).reset_index(drop=True)


def _metrics(equity: pd.Series, trades: pd.DataFrame, exposure: pd.Series,
             turnover: float, stale_mark_rows: int = 0) -> dict:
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
        "start": equity.index[0].date().isoformat(), "end": equity.index[-1].date().isoformat(),
        "final_equity": float(equity.iloc[-1]), "cagr": float(cagr),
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
        "exposure": float(exposure.mean()), "turnover": float(turnover),
        "stale_mark_rows_excluded": int(stale_mark_rows),
    }


def _find_ticker_bar(frame: pd.DataFrame, day: pd.Timestamp):
    """Return (position, row) only for an actual bar on day."""
    pos = frame.index.searchsorted(day, side="left")
    if pos >= len(frame.index) or frame.index[pos] != day or pos == 0:
        return None, None
    return pos, frame.iloc[pos]


def _portfolio_value(day, cash, positions, by_ticker, stale_counter):
    holdings, marked = 0.0, 0
    for ticker, pos in positions.items():
        history = by_ticker[ticker].loc[:day]
        if history.empty:
            continue
        last_date = history.index[-1]
        age = (day - last_date).days
        if age <= MAX_MARK_STALENESS_CALENDAR_DAYS:
            holdings += pos["shares"] * float(history.iloc[-1]["adj_close"])
            marked += 1
        else:
            stale_counter[0] += 1
    equity = cash + holdings
    return equity, holdings, marked


def run_strategy(features: pd.DataFrame, strategy: str, cost_bps: float = 10.0,
                 initial_cash: float = 100_000.0, start_date: str | None = None,
                 end_date: str | None = None, membership: pd.DataFrame | None = None
                 ) -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run one strategy and return metrics, daily equity, closed trades and open positions."""
    if strategy not in {"A", "B", "C", "D"}:
        raise ValueError("strategy must be A, B, C or D")
    if membership is None:
        raise ValueError("membership DataFrame is required for exit-date enforcement")
    spy = features.loc[features.ticker == "SPY"].set_index("price_date").sort_index()
    if spy.empty:
        raise ValueError("SPY feature history is empty")
    market_sma = spy.adj_close.rolling(200, min_periods=200).mean()
    market_ok = (spy.adj_close > market_sma).to_dict()
    dates = [d for d in spy.index if (start_date is None or d >= pd.Timestamp(start_date))
             and (end_date is None or d <= pd.Timestamp(end_date))]
    by_ticker = {t: g.set_index("price_date").sort_index()
                 for t, g in features.loc[features.ticker != "SPY"].groupby("ticker")}
    cash = float(initial_cash)
    positions: dict[str, dict] = {}
    trades, daily = [], []
    total_turnover = 0.0
    cost_rate = cost_bps / 10_000.0
    stale_counter = [0]

    for day in dates:
        previous_market_day = spy.index[spy.index.get_loc(day) - 1] if spy.index.get_loc(day) > 0 else None
        candidates = []
        # Exit checks occur on every actual ticker session. No missing ticker
        # session is assumed; a membership deadline after its effective date
        # exits on the first observed bar at/after that date.
        for ticker, frame in by_ticker.items():
            pos_idx, current = _find_ticker_bar(frame, day)
            if current is None or ticker not in positions:
                continue
            signal = frame.iloc[pos_idx - 1]
            pos = positions[ticker]
            membership_end = pos["membership_end"]
            should_end = membership_end is not None and day >= membership_end
            death = bool(signal["death_cross"])
            if death or should_end:
                exit_px = float(current["adj_open"])
                proceeds = pos["shares"] * exit_px
                fee = proceeds * cost_rate
                cash += proceeds - fee
                total_turnover += proceeds
                net_pnl = proceeds - fee - pos["entry_cost_basis"]
                trades.append({
                    "ticker": ticker, "entry_date": pos["entry_date"].date().isoformat(),
                    "exit_date": day.date().isoformat(), "entry_price_adj": pos["entry_price"],
                    "exit_price_adj": exit_px, "shares": pos["shares"], "net_pnl": net_pnl,
                    "net_return": net_pnl / pos["entry_cost_basis"],
                    "holding_sessions": int(pos["entry_session_pos"] - 0 + pos["exit_session_pos"]),
                    "exit_reason": "death_cross" if death else "membership_end",
                })
                del positions[ticker]

        # Entry: previous ticker close must equal previous SPY session close.
        if previous_market_day is not None:
            for ticker, frame in by_ticker.items():
                pos_idx, current = _find_ticker_bar(frame, day)
                if current is None or ticker in positions:
                    continue
                signal = frame.iloc[pos_idx - 1]
                signal_day = frame.index[pos_idx - 1]
                if signal_day != previous_market_day:
                    continue
                if not bool(signal["golden_cross"]) or not bool(signal["in_universe"]) or not bool(current["in_universe"]):
                    continue
                if strategy in {"B", "C", "D"} and not market_ok.get(previous_market_day, False):
                    continue
                momentum, volatility = signal["momentum_12_1"], signal["volatility_20"]
                if strategy in {"C", "D"} and (pd.isna(momentum) or momentum <= 0):
                    continue
                if strategy == "D" and (pd.isna(volatility) or volatility <= 0):
                    continue
                candidates.append((ticker, float(momentum) if pd.notna(momentum) else -np.inf,
                                   float(volatility) if pd.notna(volatility) else np.nan,
                                   float(current["adj_open"]), pos_idx))
        candidates.sort(key=(lambda item: (-item[1], item[0])) if strategy in {"C", "D"} else (lambda item: item[0]))
        selected = candidates[:max(0, MAX_POSITIONS - len(positions))]
        if selected:
            equity_before, _, _ = _portfolio_value(day, cash, positions, by_ticker, stale_counter)
            if strategy == "D":
                inv = np.array([1.0 / item[2] for item in selected], dtype=float)
                raw = inv / inv.sum()
                # Enforce cap without flattening eligible inverse-vol differences.
                weights = raw.copy()
                while np.any(weights > POSITION_CAP + 1e-12):
                    capped = weights > POSITION_CAP
                    excess = float((weights[capped] - POSITION_CAP).sum())
                    weights[capped] = POSITION_CAP
                    uncapped = ~capped
                    if not uncapped.any():
                        break
                    weights[uncapped] += excess * weights[uncapped] / weights[uncapped].sum()
                weights = np.minimum(weights, POSITION_CAP)
            else:
                weights = np.full(len(selected), POSITION_CAP)
            for item, weight in zip(selected, weights):
                ticker, _, _, entry_px, pos_idx = item
                budget = min(cash, equity_before * float(weight))
                if budget <= 0 or not np.isfinite(entry_px) or entry_px <= 0:
                    continue
                fee = budget * cost_rate
                shares = (budget - fee) / entry_px
                cash -= budget
                total_turnover += budget
                period = _membership_period_for_date(membership, ticker, day)
                membership_end = None if period is None or pd.isna(period.end_date_exclusive) else period.end_date_exclusive
                positions[ticker] = {
                    "shares": shares, "entry_date": day, "entry_price": entry_px,
                    "entry_cost_basis": budget, "entry_session_pos": pos_idx,
                    "exit_session_pos": pos_idx - pos_idx,
                    "membership_end": membership_end,
                }
        equity, holdings, marked = _portfolio_value(day, cash, positions, by_ticker, stale_counter)
        daily.append({"date": day, "equity": equity, "cash": cash, "positions": len(positions),
                      "marked_positions": marked, "exposure": holdings / equity if equity else 0.0})

    end_day = dates[-1] if dates else None
    open_rows = []
    for ticker, pos in positions.items():
        hist = by_ticker[ticker].loc[:end_day] if end_day is not None else by_ticker[ticker].iloc[0:0]
        last_date = hist.index[-1] if not hist.empty else None
        age = (end_day - last_date).days if last_date is not None and end_day is not None else None
        mark = float(hist.iloc[-1]["adj_close"]) if not hist.empty and age <= MAX_MARK_STALENESS_CALENDAR_DAYS else None
        open_rows.append({
            "ticker": ticker, "entry_date": pos["entry_date"].date().isoformat(),
            "entry_price_adj": pos["entry_price"], "shares": pos["shares"],
            "last_observation_date": last_date.date().isoformat() if last_date is not None else None,
            "last_mark_age_days": age, "last_mark_adj_close": mark,
            "membership_end": pos["membership_end"].date().isoformat() if pos["membership_end"] is not None else None,
            "terminal_status": "marked_open" if mark is not None else "unpriced_or_stale",
        })
    daily_frame = pd.DataFrame(daily).set_index("date")
    trade_frame = pd.DataFrame(trades, columns=[
        "ticker", "entry_date", "exit_date", "entry_price_adj", "exit_price_adj",
        "shares", "net_pnl", "net_return", "holding_sessions", "exit_reason",
    ])
    open_frame = pd.DataFrame(open_rows)
    summary = _metrics(daily_frame.equity, trade_frame, daily_frame.exposure,
                       total_turnover / initial_cash, stale_counter[0])
    summary.update({
        "strategy": strategy, "cost_bps_per_side": cost_bps, "initial_cash": initial_cash,
        "open_positions_at_end": len(positions),
        "terminal_open_marked_positions": int((open_frame.terminal_status == "marked_open").sum()) if not open_frame.empty else 0,
        "terminal_open_unpriced_positions": int((open_frame.terminal_status != "marked_open").sum()) if not open_frame.empty else 0,
    })
    return summary, daily_frame.reset_index(), trade_frame, open_frame


def run_benchmarks(features: pd.DataFrame, initial_cash: float = 100_000.0,
                   start_date: str | None = None, end_date: str | None = None) -> dict:
    all_spy = features.loc[features.ticker == "SPY"].sort_values("price_date").set_index("price_date")
    start = pd.Timestamp(start_date) if start_date else all_spy.index[0]
    end = pd.Timestamp(end_date) if end_date else all_spy.index[-1]
    spy = all_spy.loc[(all_spy.index >= start) & (all_spy.index <= end)].copy()
    returns = spy.adj_close.pct_change().fillna(0.0)
    sma = all_spy.adj_close.rolling(200, min_periods=200).mean().reindex(spy.index)
    exposure = (all_spy.adj_close.shift(1).reindex(spy.index) > sma.shift(1)).fillna(False).astype(float)
    frame = pd.DataFrame({"buy_hold": returns, "sma200": returns * exposure}, index=spy.index)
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
            "max_drawdown": float(dd.min()), "exposure": 1.0 if key == "buy_hold" else float(exposure.mean()),
        }
    return result


def run_all(features: pd.DataFrame, membership: pd.DataFrame,
            initial_cash: float, output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for cost_name, bps in COST_BPS.items():
        for strategy in "ABCD":
            summary, daily, trades, open_positions = run_strategy(
                features, strategy, bps, initial_cash, membership=membership
            )
            rows.append(summary)
            suffix = f"{strategy}_{cost_name}"
            daily.to_csv(output_dir / f"equity_{suffix}.csv", index=False)
            trades.to_csv(output_dir / f"trades_{suffix}.csv", index=False)
            open_positions.to_csv(output_dir / f"open_positions_{suffix}.csv", index=False)
    benchmarks = run_benchmarks(features, initial_cash)
    split_results = {}
    for split_name, (start, end) in SPLITS.items():
        split_results[split_name] = {
            "benchmarks": run_benchmarks(features, initial_cash, start, end),
            "strategies": [
                run_strategy(features, strategy, COST_BPS["base"], initial_cash,
                             start, end, membership)[0] for strategy in "ABCD"
            ],
        }
    report = {
        "benchmarks": benchmarks, "strategies": rows,
        "chronological_splits": split_results,
        "strategy_definitions": {
            "A": "Golden Cross; alphabetical ticker tie-break; max 10 concurrent 10%-NAV entries.",
            "B": "A plus SPY close above its SMA200 for new entries.",
            "C": "B plus positive 12-1 momentum; highest momentum first.",
            "D": "C plus capped inverse-volatility weights; max 10% NAV per position.",
        },
        "execution": "Signal on previous common market session close; execute at current actual ticker open.",
        "exit": "Death Cross or end of point-in-time membership; next actual ticker open. Terminal open positions are reported without synthetic liquidation.",
        "costs": "5, 10 and 20 basis points per side.",
        "limitations": [
            "Adjusted OHLC uses raw OHLC times adj_close / close; stock_prices has no adjusted OHLC columns.",
            "If adj_close/close is identically 1, upstream adjustment must be verified; see data_audit warning.",
            "Positions with marks older than the configured threshold are excluded from equity and reported as unpriced_or_stale.",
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
    prices = load_prices_from_supabase(get_supabase_client(), membership)
    audit = audit_data(prices, membership)
    features = build_features(prices, membership, pd.Timestamp(audit["spy_last_date"]))
    report = run_all(features, membership, args.initial_cash, args.output_dir)
    report["data_audit"] = audit
    (args.output_dir / "data_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    (args.output_dir / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"data_audit": audit, "benchmarks": report["benchmarks"],
                      "strategies": report["strategies"]}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
