"""Timeframe-aware quantitative performance metrics."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from quanteval.types import PerformanceSummary, Side, Timeframe, Trade

_MAX_FINITE_RATIO = 999.0


def _safe_float(val: float, default: float = 0.0) -> float:
    return float(val) if math.isfinite(val) else default


def _max_drawdown_durations(
    equity_curve: pd.Series,
    timeframe: Timeframe,
) -> tuple[int, float]:
    """Compute maximum underwater duration in bars and wall-clock hours."""
    vals = equity_curve.astype(float).tolist()
    n = len(vals)
    if n == 0:
        return 0, 0.0

    is_dt = isinstance(equity_curve.index, pd.DatetimeIndex)
    timestamps = equity_curve.index if is_dt else None

    peak_val = vals[0]
    peak_idx = 0
    max_bars = 0
    max_hours = 0.0

    for i in range(1, n):
        v = vals[i]
        if v >= peak_val:
            peak_val = v
            peak_idx = i
        else:
            dur_bars = i - peak_idx
            if dur_bars > max_bars:
                max_bars = dur_bars
            if timestamps is not None:
                dur_hours = (timestamps[i] - timestamps[peak_idx]).total_seconds() / 3600.0
            else:
                dur_hours = dur_bars * (timeframe.minutes / 60.0)
            if dur_hours > max_hours:
                max_hours = dur_hours

    return max_bars, _safe_float(max_hours)


def compute_performance_summary(
    equity_curve: pd.Series,
    returns: pd.Series,
    positions: pd.Series,
    trades: list[Trade],
    *,
    timeframe: Timeframe,
    risk_free_rate: float = 0.04,
    benchmark_equity: pd.Series | None = None,
) -> PerformanceSummary:
    """Compute a timeframe-aware ``PerformanceSummary`` from backtest outputs."""
    bars_count = len(equity_curve)
    if bars_count == 0:
        return PerformanceSummary(timeframe=timeframe)

    bars_per_year = timeframe.bars_per_year
    eq = equity_curve.astype(float)
    start_eq = float(eq.iloc[0])
    end_eq = float(eq.iloc[-1])

    total_return = (end_eq / start_eq) - 1.0 if start_eq > 0.0 else 0.0

    years = bars_count / bars_per_year
    if years > 0.0 and start_eq > 0.0:
        ratio = end_eq / start_eq
        if ratio <= 0.0:
            cagr = -1.0
        else:
            log_growth = math.log(ratio) / years
            log_growth = max(-50.0, min(50.0, log_growth))
            cagr = math.expm1(log_growth)
    else:
        cagr = 0.0

    clean_ret = returns.dropna().astype(float)
    n_ret = len(clean_ret)
    rf_per_bar = risk_free_rate / bars_per_year
    sqrt_bpy = math.sqrt(bars_per_year)

    if n_ret > 1:
        ret_std = float(clean_ret.std(ddof=1))
        annual_volatility = _safe_float(ret_std * sqrt_bpy)
        excess = clean_ret - rf_per_bar
        excess_mean = float(excess.mean())
        sharpe_ratio = _safe_float((excess_mean / ret_std) * sqrt_bpy) if ret_std > 1e-12 else 0.0

        downside = np.minimum(excess.to_numpy(dtype=float), 0.0)
        downside_dev = math.sqrt(float(np.mean(downside * downside)))
        sortino_ratio = (
            _safe_float((excess_mean / downside_dev) * sqrt_bpy)
            if (ret_std > 1e-12 and downside_dev > 1e-12)
            else 0.0
        )
    else:
        annual_volatility = 0.0
        sharpe_ratio = 0.0
        sortino_ratio = 0.0

    running_max = eq.cummax().replace(0.0, np.nan)
    drawdown = (eq / running_max) - 1.0
    max_drawdown = _safe_float(float(drawdown.min())) if not drawdown.isna().all() else 0.0
    max_drawdown = min(0.0, max_drawdown)

    max_dd_bars, max_dd_hours = _max_drawdown_durations(eq, timeframe)
    calmar_ratio = _safe_float(cagr / abs(max_drawdown)) if max_drawdown < -1e-12 else 0.0

    # Trade-level metrics
    num_trades = len(trades)
    long_trades = sum(1 for t in trades if t.side is Side.LONG)
    short_trades = sum(1 for t in trades if t.side is Side.SHORT)
    total_commission = float(sum(t.commission for t in trades))
    total_slippage = float(sum(t.slippage for t in trades))

    if num_trades > 0:
        winners = [t for t in trades if t.net_pnl > 0.0]
        losers = [t for t in trades if t.net_pnl < 0.0]
        win_rate = len(winners) / num_trades

        gross_profit = float(sum(t.net_pnl for t in winners))
        gross_loss = abs(float(sum(t.net_pnl for t in losers)))
        if gross_loss > 1e-12:
            profit_factor = _safe_float(gross_profit / gross_loss)
        elif gross_profit > 0.0:
            profit_factor = _MAX_FINITE_RATIO
        else:
            profit_factor = 0.0

        avg_win_pct = float(np.mean([t.return_pct for t in winners])) if winners else 0.0
        avg_loss_pct = float(np.mean([t.return_pct for t in losers])) if losers else 0.0
        payoff_ratio = (
            _safe_float(avg_win_pct / abs(avg_loss_pct))
            if (winners and abs(avg_loss_pct) > 1e-12)
            else 0.0
        )
        expectancy = float(np.mean([t.return_pct for t in trades]))
        avg_bars_held = float(np.mean([t.bars_held for t in trades]))
        avg_duration_minutes = float(np.mean([t.duration_minutes for t in trades]))
    else:
        win_rate = 0.0
        profit_factor = 0.0
        avg_win_pct = 0.0
        avg_loss_pct = 0.0
        payoff_ratio = 0.0
        expectancy = 0.0
        avg_bars_held = 0.0
        avg_duration_minutes = 0.0

    exposure_pct = (
        float((positions.astype(float).abs() > 0.0).mean()) if len(positions) > 0 else 0.0
    )

    # Benchmark-relative metrics
    benchmark_return: float | None = None
    alpha: float | None = None
    information_ratio: float | None = None

    if benchmark_equity is not None and not benchmark_equity.empty:
        bm = benchmark_equity.astype(float).reindex(eq.index).ffill().bfill()
        bm_start = float(bm.iloc[0])
        bm_end = float(bm.iloc[-1])
        benchmark_return = _safe_float((bm_end / bm_start) - 1.0) if bm_start > 0.0 else 0.0

        bm_ret = bm.pct_change().fillna(0.0)
        strat_ret = returns.astype(float).reindex(eq.index).fillna(0.0)
        active = strat_ret - bm_ret

        if len(active) > 1:
            active_std = float(active.std(ddof=1))
            information_ratio = (
                _safe_float((float(active.mean()) / active_std) * sqrt_bpy)
                if active_std > 1e-12
                else 0.0
            )
            bm_var = float(bm_ret.var(ddof=1))
            if bm_var > 1e-15:
                cov = float(np.cov(strat_ret.to_numpy(), bm_ret.to_numpy(), ddof=1)[0, 1])
                beta = cov / bm_var
                alpha = _safe_float(
                    (
                        (float(strat_ret.mean()) - rf_per_bar)
                        - beta * (float(bm_ret.mean()) - rf_per_bar)
                    )
                    * bars_per_year
                )
            else:
                alpha = _safe_float(
                    (float(strat_ret.mean()) - float(bm_ret.mean())) * bars_per_year
                )
        else:
            information_ratio = 0.0
            alpha = 0.0

    return PerformanceSummary(
        total_return=_safe_float(total_return),
        cagr=_safe_float(cagr),
        annual_volatility=annual_volatility,
        sharpe_ratio=sharpe_ratio,
        sortino_ratio=sortino_ratio,
        calmar_ratio=calmar_ratio,
        max_drawdown=max_drawdown,
        max_drawdown_duration_bars=max_dd_bars,
        max_drawdown_duration_hours=max_dd_hours,
        profit_factor=profit_factor,
        expectancy=_safe_float(expectancy),
        win_rate=_safe_float(win_rate),
        avg_win_pct=_safe_float(avg_win_pct),
        avg_loss_pct=_safe_float(avg_loss_pct),
        payoff_ratio=payoff_ratio,
        num_trades=num_trades,
        long_trades=long_trades,
        short_trades=short_trades,
        avg_bars_held=_safe_float(avg_bars_held),
        avg_duration_minutes=_safe_float(avg_duration_minutes),
        exposure_pct=_safe_float(exposure_pct),
        total_commission=_safe_float(total_commission),
        total_slippage=_safe_float(total_slippage),
        benchmark_return=benchmark_return,
        alpha=alpha,
        information_ratio=information_ratio,
        bars_count=bars_count,
        timeframe=timeframe,
    )
