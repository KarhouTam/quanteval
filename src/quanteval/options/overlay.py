"""Synthetic directional option overlay models mapped from underlying backtests."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Literal

import numpy as np
import pandas as pd

from quanteval.exceptions import OptionPricingError
from quanteval.options.black_scholes import (
    bs_greeks,
    bs_price,
    estimate_realized_vol,
    solve_strike_for_delta,
)
from quanteval.types import (
    US_EASTERN,
    BacktestResult,
    OptionOverlayConfig,
    OptionOverlayResult,
    OptionTrade,
    PerformanceSummary,
    Side,
    Timeframe,
)

_SECONDS_PER_DAY = 86_400.0
_DAYS_PER_YEAR = 365.0
_TRADING_HOURS_PER_YEAR = 252.0 * 6.5
_FINITE_RATIO_CAP = 999.0


def _dte_days_to_years(dte_days: float, *, is_zero_dte: bool) -> float:
    if is_zero_dte:
        return (dte_days * 24.0) / _TRADING_HOURS_PER_YEAR
    return dte_days / _DAYS_PER_YEAR


class BaseOptionModel(ABC):
    """Abstract base class implementing the ``OptionModel`` protocol.

    Provides a clean extension point for both synthetic Black-Scholes overlays
    and future historical option-chain replay models.
    """

    name: str = 'base_option_model'

    @abstractmethod
    def simulate(
        self,
        underlying_result: BacktestResult,
        config: OptionOverlayConfig | None = None,
        *,
        iv_series: pd.Series | None = None,
    ) -> OptionOverlayResult:
        """Simulate option trades mapped from an underlying directional BacktestResult."""


class BlackScholesOptionOverlay(BaseOptionModel):
    """Black-Scholes directional long-option overlay (long -> call, short -> put).

    Risk-based contract sizing rule:
        ``contracts = int((current_equity * config.max_risk_pct) // (entry_ask * multiplier))``,
        capped by available cash including round-trip commissions. Trades whose
        ``max_risk_pct`` budget cannot purchase at least 1 contract are skipped
        (and tracked in ``result.metadata['skipped_trades']``) so that per-trade
        debit risk never silently exceeds ``config.max_risk_pct``.
    """

    name: str = 'black_scholes_overlay'

    def __init__(self, *, strike_step: float | None = 1.0) -> None:
        if strike_step is not None and (not math.isfinite(strike_step) or strike_step <= 0.0):
            raise OptionPricingError(f'strike_step must be positive or None, got {strike_step!r}')
        self.strike_step = strike_step

    def simulate(
        self,
        underlying_result: BacktestResult,
        config: OptionOverlayConfig | None = None,
        *,
        iv_series: pd.Series | None = None,
    ) -> OptionOverlayResult:
        cfg = config if config is not None else OptionOverlayConfig()
        timeframe = underlying_result.timeframe

        index = (
            underlying_result.equity_curve.index
            if not underlying_result.equity_curve.empty
            else underlying_result.data.index
        )
        initial_capital = _resolve_initial_capital(underlying_result)
        close_series = _extract_close_series(underlying_result.data, index)
        iv_lookup = _build_iv_lookup(
            cfg=cfg,
            close_series=close_series,
            timeframe=timeframe,
            target_index=index,
            iv_series=iv_series,
        )

        sorted_trades = sorted(
            underlying_result.trades,
            key=lambda t: (t.entry_time, t.exit_time, t.trade_id),
        )

        half_spread_rate = (cfg.spread_bps / 2.0) / 10_000.0
        n_bars = len(index)
        equity_values = np.full(n_bars, initial_capital, dtype=float)
        active_mask = np.zeros(n_bars, dtype=bool)

        current_equity = initial_capital
        option_trades: list[OptionTrade] = []
        taken_bars_held: list[int] = []
        skipped_trades = 0
        last_realized_idx = 0

        for trade in sorted_trades:
            entry_spot = float(
                trade.raw_entry_price if trade.raw_entry_price is not None else trade.entry_price
            )
            exit_spot = float(
                trade.raw_exit_price if trade.raw_exit_price is not None else trade.exit_price
            )
            if entry_spot <= 0.0 or exit_spot <= 0.0:
                raise OptionPricingError(
                    f'Underlying trade {trade.trade_id} has non-positive spot prices: '
                    f'entry={entry_spot}, exit={exit_spot}'
                )

            option_type: Literal['call', 'put'] = 'call' if trade.side is Side.LONG else 'put'
            elapsed_days = max(
                (trade.exit_time - trade.entry_time).total_seconds() / _SECONDS_PER_DAY,
                0.0,
            )
            is_zero_dte = cfg.dte == 0
            entry_dte_days = _compute_entry_dte_days(trade.entry_time, cfg.dte, elapsed_days)
            exit_dte_days = max(entry_dte_days - elapsed_days, 0.0)

            entry_iv = _lookup_iv(iv_lookup, trade.entry_time, cfg.fixed_iv)
            exit_iv = _lookup_iv(iv_lookup, trade.exit_time, entry_iv)

            entry_t = _dte_days_to_years(entry_dte_days, is_zero_dte=is_zero_dte)
            exit_t = _dte_days_to_years(exit_dte_days, is_zero_dte=is_zero_dte)

            strike = solve_strike_for_delta(
                spot=entry_spot,
                t_years=entry_t,
                r=cfg.risk_free_rate,
                q=cfg.dividend_yield,
                sigma=entry_iv,
                target_delta=cfg.target_delta,
                option_type=option_type,
                strike_step=self.strike_step,
            )

            entry_greeks = bs_greeks(
                spot=entry_spot,
                strike=strike,
                t_years=entry_t,
                r=cfg.risk_free_rate,
                q=cfg.dividend_yield,
                sigma=entry_iv,
                option_type=option_type,
            )
            entry_mid = max(entry_greeks.price, cfg.min_option_price)
            exit_mid = bs_price(
                spot=exit_spot,
                strike=strike,
                t_years=exit_t,
                r=cfg.risk_free_rate,
                q=cfg.dividend_yield,
                sigma=exit_iv,
                option_type=option_type,
            )

            entry_half_spread = max(entry_mid * half_spread_rate, cfg.min_half_spread)
            exit_half_spread = max(exit_mid * half_spread_rate, cfg.min_half_spread)
            entry_ask = entry_mid + entry_half_spread
            exit_bid = max(exit_mid - exit_half_spread, 0.0)

            contract_debit = entry_ask * cfg.contract_multiplier
            round_trip_comm = 2.0 * cfg.commission_per_contract
            risk_budget = current_equity * cfg.max_risk_pct
            contracts = int(risk_budget // contract_debit) if contract_debit > 0.0 else 0
            if contracts >= 1:
                unit_cash_need = contract_debit + round_trip_comm
                max_affordable = int(current_equity // unit_cash_need) if unit_cash_need > 0 else 0
                contracts = min(contracts, max_affordable)

            if contracts < 1:
                skipped_trades += 1
                continue

            equity_before = current_equity
            capital_at_risk = contract_debit * contracts
            gross_pnl = (exit_mid - entry_mid) * contracts * cfg.contract_multiplier
            spread_cost = (
                ((entry_ask - entry_mid) + (exit_mid - exit_bid))
                * contracts
                * cfg.contract_multiplier
            )
            commission = round_trip_comm * contracts
            net_pnl = (exit_bid - entry_ask) * contracts * cfg.contract_multiplier - commission
            return_on_premium = net_pnl / capital_at_risk if capital_at_risk > 0.0 else 0.0
            return_on_equity = net_pnl / equity_before if equity_before > 0.0 else 0.0

            opt_trade = OptionTrade(
                trade_id=trade.trade_id,
                symbol=trade.symbol,
                option_type=option_type,
                strike=strike,
                entry_time=trade.entry_time,
                exit_time=trade.exit_time,
                entry_spot=entry_spot,
                exit_spot=exit_spot,
                entry_dte_days=entry_dte_days,
                exit_dte_days=exit_dte_days,
                entry_iv=entry_iv,
                exit_iv=exit_iv,
                entry_delta=entry_greeks.delta,
                entry_premium=entry_ask,
                exit_premium=exit_bid,
                contracts=contracts,
                capital_at_risk=capital_at_risk,
                gross_pnl=gross_pnl,
                commission=commission,
                spread_cost=spread_cost,
                net_pnl=net_pnl,
                return_on_premium=return_on_premium,
                return_on_equity=return_on_equity,
                exit_reason=trade.exit_reason,
            )
            option_trades.append(opt_trade)
            taken_bars_held.append(max(int(trade.bars_held), 1))

            current_equity = equity_before + net_pnl

            if n_bars > 0:
                entry_idx = _locate_bar_index(index, trade.entry_time)
                exit_idx = max(_locate_bar_index(index, trade.exit_time), entry_idx)

                if entry_idx > last_realized_idx:
                    equity_values[last_realized_idx:entry_idx] = equity_before

                if exit_idx > entry_idx:
                    active_mask[entry_idx:exit_idx] = True
                    open_cash = (
                        equity_before - capital_at_risk - cfg.commission_per_contract * contracts
                    )
                    for bar_i in range(entry_idx, exit_idx):
                        bar_ts = index[bar_i]
                        bar_spot = (
                            float(close_series.iloc[bar_i])
                            if close_series is not None
                            and math.isfinite(float(close_series.iloc[bar_i]))
                            else entry_spot
                        )
                        bar_elapsed = max(
                            (bar_ts - trade.entry_time).total_seconds() / _SECONDS_PER_DAY,
                            0.0,
                        )
                        bar_rem_t = _dte_days_to_years(
                            max(entry_dte_days - bar_elapsed, 0.0),
                            is_zero_dte=is_zero_dte,
                        )
                        bar_iv = _lookup_iv(iv_lookup, bar_ts, entry_iv)
                        mtm_mid = bs_price(
                            spot=max(bar_spot, 1e-6),
                            strike=strike,
                            t_years=bar_rem_t,
                            r=cfg.risk_free_rate,
                            q=cfg.dividend_yield,
                            sigma=bar_iv,
                            option_type=option_type,
                        )
                        equity_values[bar_i] = (
                            open_cash + mtm_mid * contracts * cfg.contract_multiplier
                        )
                else:
                    active_mask[entry_idx] = True

                equity_values[exit_idx:] = current_equity
                last_realized_idx = exit_idx

        option_equity_curve = pd.Series(
            equity_values, index=index, dtype=float, name='option_equity'
        )
        if n_bars > 0:
            prev_equity = option_equity_curve.shift(1).fillna(initial_capital)
            option_returns = (
                (option_equity_curve - prev_equity) / prev_equity.replace(0.0, np.nan)
            ).fillna(0.0)
        else:
            option_returns = pd.Series(dtype=float, index=index)
        option_returns.name = 'option_returns'

        option_summary = _compute_option_summary(
            equity_curve=option_equity_curve,
            returns=option_returns,
            active_mask=active_mask,
            option_trades=option_trades,
            bars_held_list=taken_bars_held,
            initial_capital=initial_capital,
            timeframe=timeframe,
            risk_free_rate=cfg.risk_free_rate,
            benchmark_equity=underlying_result.benchmark_equity,
        )

        return OptionOverlayResult(
            config=cfg,
            underlying_result=underlying_result,
            option_trades=option_trades,
            option_equity_curve=option_equity_curve,
            option_returns=option_returns,
            option_summary=option_summary,
            metadata={
                'model': self.name,
                'initial_capital': initial_capital,
                'underlying_trades': len(underlying_result.trades),
                'simulated_trades': len(option_trades),
                'skipped_trades': skipped_trades,
                'iv_mode': cfg.iv_mode,
                'strike_step': self.strike_step,
            },
        )


def _resolve_initial_capital(result: BacktestResult) -> float:
    meta_cap = result.metadata.get('initial_capital')
    if meta_cap is not None:
        cap = float(meta_cap)
    elif not result.equity_curve.empty:
        cap = float(result.equity_curve.iloc[0])
    else:
        cap = 100_000.0
    if not math.isfinite(cap) or cap <= 0.0:
        raise OptionPricingError(f'Initial capital must be finite and positive, got {cap!r}')
    return cap


def _extract_close_series(data: pd.DataFrame, index: pd.Index) -> pd.Series | None:
    if data is None or data.empty:
        return None
    if 'close' in data.columns:
        series = data['close']
    elif 'Close' in data.columns:
        series = data['Close']
    else:
        return None
    if len(index) > 0 and not series.index.equals(index):
        series = series.reindex(index).ffill().bfill()
    return pd.to_numeric(series, errors='coerce').astype(float)


def _normalize_timestamp_for_index(ts: pd.Timestamp, idx: pd.DatetimeIndex) -> pd.Timestamp:
    ts_val = pd.Timestamp(ts)
    if idx.tz is not None:
        if ts_val.tz is None:
            return ts_val.tz_localize(idx.tz)
        return ts_val.tz_convert(idx.tz)
    if ts_val.tz is not None:
        return ts_val.tz_convert(US_EASTERN).tz_localize(None)
    return ts_val


def _align_series_timezone(series: pd.Series, target_index: pd.Index) -> pd.Series:
    if not isinstance(series.index, pd.DatetimeIndex):
        return series
    aligned = series.sort_index()
    if isinstance(target_index, pd.DatetimeIndex):
        if target_index.tz is not None:
            if aligned.index.tz is None:
                aligned.index = aligned.index.tz_localize(target_index.tz)
            else:
                aligned.index = aligned.index.tz_convert(target_index.tz)
        elif aligned.index.tz is not None:
            aligned.index = aligned.index.tz_convert(US_EASTERN).tz_localize(None)
    return aligned


def _build_iv_lookup(
    *,
    cfg: OptionOverlayConfig,
    close_series: pd.Series | None,
    timeframe: Timeframe,
    target_index: pd.Index,
    iv_series: pd.Series | None,
) -> pd.Series | None:
    if cfg.iv_mode == 'fixed':
        return None

    if cfg.iv_mode == 'vix_series':
        if iv_series is None:
            raise OptionPricingError("iv_series must be provided when iv_mode='vix_series'")
        cleaned = pd.to_numeric(iv_series, errors='coerce').dropna().astype(float)
        if cleaned.empty:
            raise OptionPricingError("iv_series contains no valid values for iv_mode='vix_series'")
        if float(cleaned.median()) > 3.0:
            cleaned = cleaned / 100.0
        cleaned = cleaned.clip(lower=0.01)
        return _align_series_timezone(cleaned, target_index)

    if cfg.iv_mode == 'realized_vol':
        if close_series is None or close_series.empty:
            return None
        rv = estimate_realized_vol(close_series, timeframe=timeframe, window=cfg.rv_window)
        return (rv * cfg.iv_multiplier).clip(lower=0.01)

    raise OptionPricingError(f'Unsupported iv_mode: {cfg.iv_mode!r}')


def _lookup_iv(iv_lookup: pd.Series | None, ts: pd.Timestamp, fallback: float) -> float:
    if iv_lookup is None or iv_lookup.empty:
        return max(float(fallback), 0.01)

    if isinstance(iv_lookup.index, pd.DatetimeIndex):
        query_ts = _normalize_timestamp_for_index(ts, iv_lookup.index)
        pos = int(iv_lookup.index.searchsorted(query_ts, side='right')) - 1
        pos = max(pos, 0)
        val = float(iv_lookup.iloc[pos])
    else:
        val = float(iv_lookup.iloc[0])

    if not math.isfinite(val) or val <= 0.0:
        return max(float(fallback), 0.01)
    return max(val, 0.01)


def _compute_entry_dte_days(
    entry_time: pd.Timestamp,
    dte: int,
    elapsed_days: float,
) -> float:
    if dte > 0:
        return max(float(dte), 1.0 / 24.0)

    ts = pd.Timestamp(entry_time)
    entry_et = ts.tz_convert(US_EASTERN) if ts.tz is not None else ts
    market_close = entry_et.replace(hour=16, minute=0, second=0, microsecond=0)
    remaining_days = (market_close - entry_et).total_seconds() / _SECONDS_PER_DAY
    if remaining_days > 0.0:
        return max(remaining_days, 1.0 / 390.0)
    return max(elapsed_days, 1.0 / 24.0)


def _locate_bar_index(index: pd.Index, ts: pd.Timestamp) -> int:
    n_bars = len(index)
    if n_bars == 0:
        return 0
    query = _normalize_timestamp_for_index(ts, index) if isinstance(index, pd.DatetimeIndex) else ts
    pos = int(index.searchsorted(query, side='left'))
    return min(max(pos, 0), n_bars - 1)


def _safe_float(value: float, default: float = 0.0) -> float:
    return float(value) if math.isfinite(value) else default


def _compute_drawdown_stats(
    equity_curve: pd.Series,
    initial_capital: float,
    timeframe: Timeframe,
) -> tuple[float, int, float]:
    n_bars = len(equity_curve)
    if n_bars == 0:
        return 0.0, 0, 0.0

    eq = equity_curve.to_numpy(dtype=float)
    running_max = np.maximum(np.maximum.accumulate(eq), initial_capital)
    drawdowns = np.where(running_max > 0.0, eq / running_max - 1.0, 0.0)
    max_dd = float(np.min(drawdowns))

    max_dur_bars = 0
    max_dur_hours = 0.0
    cur_dur_bars = 0
    peak_idx = 0
    is_dt_index = isinstance(equity_curve.index, pd.DatetimeIndex)

    for i in range(n_bars):
        if drawdowns[i] < 0.0:
            cur_dur_bars += 1
            if cur_dur_bars > max_dur_bars:
                max_dur_bars = cur_dur_bars
            if is_dt_index:
                hours = max(
                    (equity_curve.index[i] - equity_curve.index[peak_idx]).total_seconds() / 3600.0,
                    0.0,
                )
            else:
                hours = cur_dur_bars * timeframe.minutes / 60.0
            if hours > max_dur_hours:
                max_dur_hours = hours
        else:
            cur_dur_bars = 0
            peak_idx = i

    return _safe_float(max_dd), max_dur_bars, _safe_float(max_dur_hours)


def _compute_option_summary(
    *,
    equity_curve: pd.Series,
    returns: pd.Series,
    active_mask: np.ndarray,
    option_trades: list[OptionTrade],
    bars_held_list: list[int],
    initial_capital: float,
    timeframe: Timeframe,
    risk_free_rate: float,
    benchmark_equity: pd.Series | None,
) -> PerformanceSummary:
    n_bars = len(equity_curve)
    bars_per_year = timeframe.bars_per_year
    ann_sqrt = math.sqrt(bars_per_year)

    total_return = (float(equity_curve.iloc[-1]) / initial_capital - 1.0) if n_bars > 0 else 0.0
    years = n_bars / bars_per_year if bars_per_year > 0.0 else 0.0
    if years > 0.0 and (1.0 + total_return) > 0.0:
        cagr = (1.0 + total_return) ** (1.0 / years) - 1.0
    elif (1.0 + total_return) <= 0.0:
        cagr = -1.0
    else:
        cagr = 0.0

    ret_arr = returns.to_numpy(dtype=float) if n_bars > 0 else np.array([], dtype=float)
    ret_std = float(np.std(ret_arr, ddof=1)) if n_bars > 1 else 0.0
    annual_volatility = ret_std * ann_sqrt

    rf_per_bar = risk_free_rate / bars_per_year
    excess = ret_arr - rf_per_bar
    excess_mean = float(np.mean(excess)) if n_bars > 0 else 0.0
    excess_std = float(np.std(excess, ddof=1)) if n_bars > 1 else 0.0
    sharpe_ratio = (excess_mean / excess_std * ann_sqrt) if excess_std > 1e-12 else 0.0

    downside = np.minimum(excess, 0.0)
    downside_dev = math.sqrt(float(np.mean(downside * downside))) if n_bars > 0 else 0.0
    sortino_ratio = (
        (excess_mean / downside_dev * ann_sqrt)
        if (excess_std > 1e-12 and downside_dev > 1e-12)
        else 0.0
    )

    max_dd, max_dd_bars, max_dd_hours = _compute_drawdown_stats(
        equity_curve, initial_capital, timeframe
    )
    calmar_ratio = (cagr / abs(max_dd)) if abs(max_dd) > 1e-12 else 0.0

    num_trades = len(option_trades)
    long_trades = sum(1 for t in option_trades if t.option_type == 'call')
    short_trades = sum(1 for t in option_trades if t.option_type == 'put')

    wins = [t for t in option_trades if t.net_pnl > 0.0]
    strict_losses = [t for t in option_trades if t.net_pnl < 0.0]

    win_rate = len(wins) / num_trades if num_trades > 0 else 0.0
    gross_profit = sum(t.net_pnl for t in wins)
    gross_loss = sum(-t.net_pnl for t in strict_losses)
    if gross_loss > 0.0:
        profit_factor = gross_profit / gross_loss
    elif gross_profit > 0.0:
        profit_factor = _FINITE_RATIO_CAP
    else:
        profit_factor = 0.0

    expectancy = sum(t.net_pnl for t in option_trades) / num_trades if num_trades > 0 else 0.0
    avg_win_pct = float(np.mean([t.return_on_premium for t in wins])) if wins else 0.0
    avg_loss_pct = (
        float(np.mean([t.return_on_premium for t in strict_losses])) if strict_losses else 0.0
    )
    if avg_loss_pct < 0.0:
        payoff_ratio = avg_win_pct / abs(avg_loss_pct)
    elif avg_win_pct > 0.0:
        payoff_ratio = _FINITE_RATIO_CAP
    else:
        payoff_ratio = 0.0

    avg_bars_held = float(np.mean(bars_held_list)) if bars_held_list else 0.0
    avg_duration_minutes = (
        float(
            np.mean(
                [
                    max((t.exit_time - t.entry_time).total_seconds() / 60.0, 0.0)
                    for t in option_trades
                ]
            )
        )
        if num_trades > 0
        else 0.0
    )
    exposure_pct = float(np.mean(active_mask)) if n_bars > 0 else 0.0
    total_commission = sum(t.commission for t in option_trades)
    total_slippage = sum(t.spread_cost for t in option_trades)

    benchmark_return: float | None = None
    alpha: float | None = None
    information_ratio: float | None = None

    if benchmark_equity is not None and not benchmark_equity.empty and n_bars > 0:
        bench = benchmark_equity.reindex(equity_curve.index).ffill().bfill()
        if not bench.empty and float(bench.iloc[0]) > 0.0:
            benchmark_return = _safe_float(float(bench.iloc[-1]) / float(bench.iloc[0]) - 1.0)
            bench_ret = bench.pct_change().fillna(0.0).to_numpy(dtype=float)
            active_ret = ret_arr - bench_ret
            tracking_err = float(np.std(active_ret, ddof=1)) * ann_sqrt if n_bars > 1 else 0.0
            ann_active = float(np.mean(active_ret)) * bars_per_year
            information_ratio = _safe_float(
                ann_active / tracking_err if tracking_err > 1e-12 else 0.0
            )
            bench_var = float(np.var(bench_ret, ddof=1)) if n_bars > 1 else 0.0
            if bench_var > 1e-18:
                beta = float(np.cov(ret_arr, bench_ret, ddof=1)[0, 1]) / bench_var
                bench_excess_mean = float(np.mean(bench_ret - rf_per_bar))
                alpha = _safe_float((excess_mean - beta * bench_excess_mean) * bars_per_year)
            else:
                alpha = _safe_float(ann_active)

    return PerformanceSummary(
        total_return=_safe_float(total_return),
        cagr=_safe_float(cagr),
        annual_volatility=_safe_float(annual_volatility),
        sharpe_ratio=_safe_float(sharpe_ratio),
        sortino_ratio=_safe_float(sortino_ratio),
        calmar_ratio=_safe_float(calmar_ratio),
        max_drawdown=_safe_float(max_dd),
        max_drawdown_duration_bars=max_dd_bars,
        max_drawdown_duration_hours=_safe_float(max_dd_hours),
        profit_factor=_safe_float(profit_factor),
        expectancy=_safe_float(expectancy),
        win_rate=_safe_float(win_rate),
        avg_win_pct=_safe_float(avg_win_pct),
        avg_loss_pct=_safe_float(avg_loss_pct),
        payoff_ratio=_safe_float(payoff_ratio),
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
        bars_count=n_bars,
        timeframe=timeframe,
    )
