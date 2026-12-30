"""Pine-faithful bar-by-bar fast backtesting engine."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from quanteval.dsl.registry import DEFAULT_REGISTRY, ComponentRegistry
from quanteval.dsl.spec import StrategySpec
from quanteval.engine.metrics import compute_performance_summary
from quanteval.exceptions import ExecutionError
from quanteval.indicators.evaluator import DSLEvaluator
from quanteval.indicators.primitives import atr
from quanteval.types import (
    US_EASTERN,
    BacktestResult,
    CostConfig,
    ExecutionConfig,
    ExitReason,
    RiskConfig,
    SessionConfig,
    Side,
    Timeframe,
    Trade,
    validate_ohlcv_frame,
)


def _parse_hhmm(hhmm: str) -> int:
    parts = hhmm.strip().split(':')
    if len(parts) != 2:
        raise ExecutionError(f"Invalid HH:MM time string '{hhmm}'")
    return int(parts[0]) * 60 + int(parts[1])


def _apply_slippage(raw_price: float, is_buy: bool, slippage_bps: float) -> float:
    rate = slippage_bps / 10_000.0
    return raw_price * (1.0 + rate) if is_buy else raw_price * (1.0 - rate)


def _leg_commission(fill_price: float, qty: float, costs: CostConfig) -> float:
    raw = qty * costs.commission_per_share + (fill_price * qty) * (costs.commission_bps / 10_000.0)
    return max(raw, costs.min_commission)


def _build_session_masks(
    index: pd.DatetimeIndex,
    timeframe: Timeframe,
    session: SessionConfig,
    early_closes: Mapping[date, str] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(in_rth, in_entry_window, is_flatten_bar)`` boolean masks."""
    n = len(index)
    if not timeframe.is_intraday:
        all_true = np.ones(n, dtype=bool)
        all_false = np.zeros(n, dtype=bool)
        return all_true, all_true.copy(), all_false

    idx_et = index.tz_convert(US_EASTERN) if index.tz is not None else index.tz_localize(US_EASTERN)
    mod = idx_et.hour.to_numpy() * 60.0 + idx_et.minute.to_numpy() + idx_et.second.to_numpy() / 60.0
    weekdays = idx_et.day_of_week.to_numpy() < 5

    rth_start = float(_parse_hhmm(session.rth_start))
    rth_end_base = float(_parse_hhmm(session.rth_end))
    rth_end = np.full(n, rth_end_base, dtype=float)
    if early_closes:
        idx_dates = idx_et.date
        for early_date, close_hhmm in early_closes.items():
            cutoff = min(rth_end_base, float(_parse_hhmm(close_hhmm)))
            rth_end = np.where(idx_dates == early_date, cutoff, rth_end)

    entry_start = float(_parse_hhmm(session.entry_start)) if session.entry_start else rth_start
    entry_end = (
        np.minimum(rth_end, float(_parse_hhmm(session.entry_end))) if session.entry_end else rth_end
    )

    rth_mask = weekdays & (mod >= rth_start) & (mod < rth_end)
    in_rth = rth_mask if session.rth_only else np.ones(n, dtype=bool)

    if session.entry_start is not None or session.entry_end is not None:
        in_entry_window = in_rth & (mod >= entry_start) & (mod < entry_end)
    else:
        in_entry_window = in_rth.copy()

    if session.flatten_eod:
        flatten_min = rth_end - float(session.flatten_minutes_before_close)
        is_flatten_bar = in_rth & (mod >= flatten_min)
    else:
        is_flatten_bar = np.zeros(n, dtype=bool)

    return in_rth, in_entry_window, is_flatten_bar


@dataclass
class _OpenPosition:
    side: Side
    qty: float
    entry_raw: float
    entry_fill: float
    entry_slip: float
    entry_comm: float
    entry_bar: int
    entry_time: pd.Timestamp
    stop_price: float | None
    tp_price: float | None
    trail_pct: float | None
    trail_atr_dist: float | None
    trail_stop: float | None
    best_price: float
    worst_price: float


class FastBacktestEngine:
    """Pine-faithful bar-by-bar backtest engine implementing ``BacktestEngine``."""

    name: str = 'fast'

    def __init__(self, registry: ComponentRegistry | None = None) -> None:
        self.registry = registry if registry is not None else DEFAULT_REGISTRY
        self.evaluator = DSLEvaluator(registry=self.registry)

    def run(
        self,
        spec: StrategySpec,
        data: pd.DataFrame,
        *,
        symbol: str = 'QQQ',
        timeframe: Timeframe | None = None,
        params: dict[str, Any] | None = None,
        execution: ExecutionConfig | None = None,
        htf_data: dict[Timeframe, pd.DataFrame] | None = None,
        benchmark_data: pd.DataFrame | None = None,
        early_closes: Mapping[date, str] | None = None,
    ) -> BacktestResult:
        """Execute ``spec`` on ``data`` and return a complete ``BacktestResult``."""
        if (
            spec.escape_hatch is not None
            and spec.escape_hatch.kind == 'pynecore'
            and spec.long_entry is None
            and spec.short_entry is None
        ):
            raise ExecutionError(
                f"Strategy '{spec.name}' uses a pynecore-only escape hatch; use PyneCoreBackend"
            )

        df = validate_ohlcv_frame(data)
        tf = timeframe if timeframe is not None else spec.timeframe
        exec_cfg = (
            execution
            if execution is not None
            else ExecutionConfig(costs=spec.costs, session=spec.session, risk=spec.risk)
        )
        costs = exec_cfg.costs
        session = exec_cfg.session
        risk = exec_cfg.risk

        evaluated = self.evaluator.evaluate_strategy(
            spec,
            df,
            params=params,
            htf_data=htf_data,
            session=session,
        )

        n = len(df)
        opens = df['open'].to_numpy(dtype=float)
        highs = df['high'].to_numpy(dtype=float)
        lows = df['low'].to_numpy(dtype=float)
        closes = df['close'].to_numpy(dtype=float)
        timestamps = df.index

        long_entry_sig = (
            evaluated.long_entry.to_numpy(dtype=bool)
            if evaluated.long_entry is not None
            else np.zeros(n, dtype=bool)
        )
        long_exit_sig = (
            evaluated.long_exit.to_numpy(dtype=bool)
            if evaluated.long_exit is not None
            else np.zeros(n, dtype=bool)
        )
        short_entry_sig = (
            evaluated.short_entry.to_numpy(dtype=bool)
            if evaluated.short_entry is not None
            else np.zeros(n, dtype=bool)
        )
        short_exit_sig = (
            evaluated.short_exit.to_numpy(dtype=bool)
            if evaluated.short_exit is not None
            else np.zeros(n, dtype=bool)
        )

        need_atr = any(
            x is not None
            for x in (
                risk.stop_loss_atr_mult,
                risk.take_profit_atr_mult,
                risk.trailing_stop_atr_mult,
            )
        )
        atr_arr = atr(df, risk.atr_length).to_numpy(dtype=float) if need_atr else np.full(n, np.nan)

        in_rth, in_entry_window, is_flatten_bar = _build_session_masks(
            timestamps, tf, session, early_closes=early_closes
        )

        realized_equity = float(exec_cfg.initial_capital)
        pos: _OpenPosition | None = None
        pending_action: str | None = None
        trades: list[Trade] = []
        trade_counter = 0

        equity_arr = np.empty(n, dtype=float)
        pos_arr = np.zeros(n, dtype=float)

        def _open_position(
            side: Side,
            raw_price: float,
            bar_idx: int,
            atr_val: float,
        ) -> _OpenPosition | None:
            nonlocal realized_equity
            if realized_equity <= 0.0 or raw_price <= 0.0:
                return None

            is_buy = side is Side.LONG
            fill_price = _apply_slippage(raw_price, is_buy=is_buy, slippage_bps=costs.slippage_bps)
            notional = realized_equity * risk.position_size_pct
            qty = notional / fill_price
            if qty <= 0.0:
                return None

            entry_slip = abs(fill_price - raw_price) * qty
            entry_comm = _leg_commission(fill_price, qty, costs)
            realized_equity -= entry_comm

            stop_price, tp_price, trail_pct, trail_atr_dist, trail_stop = self._init_risk_levels(
                side=side,
                entry_fill=fill_price,
                atr_val=atr_val,
                risk=risk,
            )
            return _OpenPosition(
                side=side,
                qty=qty,
                entry_raw=raw_price,
                entry_fill=fill_price,
                entry_slip=entry_slip,
                entry_comm=entry_comm,
                entry_bar=bar_idx,
                entry_time=timestamps[bar_idx],
                stop_price=stop_price,
                tp_price=tp_price,
                trail_pct=trail_pct,
                trail_atr_dist=trail_atr_dist,
                trail_stop=trail_stop,
                best_price=fill_price,
                worst_price=fill_price,
            )

        def _close_position(
            current: _OpenPosition,
            raw_exit: float,
            bar_idx: int,
            reason: ExitReason,
        ) -> None:
            nonlocal realized_equity, trade_counter
            is_buy = current.side is Side.SHORT
            exit_slip_bps = (
                costs.slippage_bps * costs.stop_slippage_mult
                if reason in (ExitReason.STOP_LOSS, ExitReason.TRAILING_STOP)
                else costs.slippage_bps
            )
            exit_fill = _apply_slippage(raw_exit, is_buy=is_buy, slippage_bps=exit_slip_bps)
            exit_slip = abs(exit_fill - raw_exit) * current.qty
            exit_comm = _leg_commission(exit_fill, current.qty, costs)

            sign = 1.0 if current.side is Side.LONG else -1.0
            gross_pnl = sign * (raw_exit - current.entry_raw) * current.qty
            total_slip = current.entry_slip + exit_slip
            total_comm = current.entry_comm + exit_comm
            net_pnl = sign * (exit_fill - current.entry_fill) * current.qty - total_comm

            # realized_equity already had current.entry_comm deducted at entry.
            realized_equity += sign * (exit_fill - current.entry_fill) * current.qty - exit_comm
            realized_equity = max(0.0, realized_equity)

            entry_notional = current.entry_fill * current.qty
            return_pct = net_pnl / entry_notional if entry_notional > 0.0 else 0.0

            if current.side is Side.LONG:
                mfe_pct = max(0.0, (current.best_price - current.entry_fill) / current.entry_fill)
                mae_pct = min(0.0, (current.worst_price - current.entry_fill) / current.entry_fill)
            else:
                mfe_pct = max(0.0, (current.entry_fill - current.best_price) / current.entry_fill)
                mae_pct = min(0.0, (current.entry_fill - current.worst_price) / current.entry_fill)

            exit_time = timestamps[bar_idx]
            bars_held = max(1, bar_idx - current.entry_bar)
            duration_minutes = (exit_time - current.entry_time).total_seconds() / 60.0

            trade_counter += 1
            trades.append(
                Trade(
                    trade_id=trade_counter,
                    symbol=symbol,
                    side=current.side,
                    entry_time=current.entry_time,
                    exit_time=exit_time,
                    entry_price=current.entry_fill,
                    exit_price=exit_fill,
                    raw_entry_price=current.entry_raw,
                    raw_exit_price=raw_exit,
                    qty=current.qty,
                    gross_pnl=gross_pnl,
                    commission=total_comm,
                    slippage=total_slip,
                    net_pnl=net_pnl,
                    return_pct=return_pct,
                    bars_held=bars_held,
                    duration_minutes=duration_minutes,
                    exit_reason=reason,
                    mfe_pct=mfe_pct,
                    mae_pct=mae_pct,
                )
            )

        for i in range(n):
            o = opens[i]
            h = highs[i]
            l = lows[i]
            c = closes[i]
            rth_bar = bool(in_rth[i])
            flatten_bar = bool(is_flatten_bar[i])
            is_final_bar = i == n - 1

            # 1. Fill any pending next-bar-open order (when process_orders_on_close=False)
            if pending_action is not None and rth_bar:
                action = pending_action
                pending_action = None
                entry_atr = atr_arr[i - 1] if i > 0 else atr_arr[i]

                if action == 'exit':
                    if pos is not None:
                        _close_position(pos, o, i, ExitReason.SIGNAL)
                        pos = None
                elif action == 'enter_long':
                    if pos is None:
                        pos = _open_position(Side.LONG, o, i, entry_atr)
                elif action == 'enter_short':
                    if pos is None and risk.allow_short:
                        pos = _open_position(Side.SHORT, o, i, entry_atr)
                elif action == 'reverse_to_long':
                    if pos is not None and pos.side is Side.SHORT:
                        _close_position(pos, o, i, ExitReason.REVERSE)
                        pos = None
                    if pos is None:
                        pos = _open_position(Side.LONG, o, i, entry_atr)
                elif action == 'reverse_to_short':
                    if pos is not None and pos.side is Side.LONG:
                        _close_position(pos, o, i, ExitReason.REVERSE)
                        pos = None
                    if pos is None and risk.allow_short:
                        pos = _open_position(Side.SHORT, o, i, entry_atr)

            # 2. Intrabar SL / TP / Trailing Stop check
            if pos is not None and rth_bar:
                exit_fill_raw, exit_reason = self._check_intrabar_stops(
                    pos=pos,
                    o=o,
                    h=h,
                    l=l,
                    c=c,
                    bar_idx=i,
                    policy=risk.intrabar_fill_policy,
                )
                if exit_reason is not None and exit_fill_raw is not None:
                    _close_position(pos, exit_fill_raw, i, exit_reason)
                    pos = None

            # 3. EOD flatten check
            if pos is not None and flatten_bar:
                _close_position(pos, c, i, ExitReason.EOD_FLATTEN)
                pos = None
                pending_action = None

            # 4. Evaluate close-of-bar signals (only during RTH and non-flatten bars)
            if (
                rth_bar
                and not flatten_bar
                and not (is_final_bar and exec_cfg.process_orders_on_close)
            ):
                can_enter = bool(in_entry_window[i])
                le = bool(long_entry_sig[i])
                lx = bool(long_exit_sig[i])
                se = bool(short_entry_sig[i]) and risk.allow_short
                sx = bool(short_exit_sig[i])

                desired: str | None = None
                if pos is None:
                    if le and can_enter:
                        desired = 'enter_long'
                    elif se and can_enter:
                        desired = 'enter_short'
                elif pos.side is Side.LONG:
                    if se and risk.reverse_on_opposite and can_enter:
                        desired = 'reverse_to_short'
                    elif lx:
                        desired = 'exit'
                else:  # SHORT
                    if le and risk.reverse_on_opposite and can_enter:
                        desired = 'reverse_to_long'
                    elif sx:
                        desired = 'exit'

                if desired is not None:
                    if exec_cfg.process_orders_on_close:
                        if desired == 'exit' and pos is not None:
                            _close_position(pos, c, i, ExitReason.SIGNAL)
                            pos = None
                        elif desired == 'enter_long' and pos is None:
                            pos = _open_position(Side.LONG, c, i, atr_arr[i])
                        elif desired == 'enter_short' and pos is None and risk.allow_short:
                            pos = _open_position(Side.SHORT, c, i, atr_arr[i])
                        elif desired == 'reverse_to_long':
                            if pos is not None and pos.side is Side.SHORT:
                                _close_position(pos, c, i, ExitReason.REVERSE)
                                pos = None
                            if pos is None:
                                pos = _open_position(Side.LONG, c, i, atr_arr[i])
                        elif desired == 'reverse_to_short':
                            if pos is not None and pos.side is Side.LONG:
                                _close_position(pos, c, i, ExitReason.REVERSE)
                                pos = None
                            if pos is None and risk.allow_short:
                                pos = _open_position(Side.SHORT, c, i, atr_arr[i])
                    else:
                        pending_action = desired

            # 5. End-of-data close on final bar
            if is_final_bar and pos is not None:
                _close_position(pos, c, i, ExitReason.END_OF_DATA)
                pos = None

            # 6. Mark-to-market equity & position snapshot
            if pos is None:
                equity_arr[i] = realized_equity
                pos_arr[i] = 0.0
            else:
                sign = 1.0 if pos.side is Side.LONG else -1.0
                equity_arr[i] = max(0.0, realized_equity + sign * (c - pos.entry_fill) * pos.qty)
                pos_arr[i] = sign * risk.position_size_pct

        equity_curve = pd.Series(equity_arr, index=timestamps, name='equity', dtype=float)
        ret_arr = np.zeros(n, dtype=float)
        if n > 0:
            ret_arr[0] = (equity_arr[0] / exec_cfg.initial_capital) - 1.0
        if n > 1:
            prev_eq = equity_arr[:-1]
            with np.errstate(divide='ignore', invalid='ignore'):
                ret_arr[1:] = np.where(prev_eq > 0.0, equity_arr[1:] / prev_eq - 1.0, 0.0)
        returns = pd.Series(ret_arr, index=timestamps, name='returns', dtype=float)
        positions = pd.Series(pos_arr, index=timestamps, name='position', dtype=float)

        if benchmark_data is not None:
            bm_df = validate_ohlcv_frame(benchmark_data)
            bm_close = bm_df['close'].reindex(timestamps).ffill().bfill()
        else:
            bm_close = df['close']
        benchmark_equity = (exec_cfg.initial_capital * (bm_close / bm_close.iloc[0])).rename(
            'benchmark_equity'
        )

        summary = compute_performance_summary(
            equity_curve,
            returns,
            positions,
            trades,
            timeframe=tf,
            risk_free_rate=exec_cfg.risk_free_rate,
            benchmark_equity=benchmark_equity,
        )

        return BacktestResult(
            strategy_name=spec.name,
            symbol=symbol,
            timeframe=tf,
            backend=self.name,
            data=df,
            equity_curve=equity_curve,
            returns=returns,
            positions=positions,
            trades=trades,
            summary=summary,
            benchmark_equity=benchmark_equity,
            indicator_values=evaluated.plots,
            metadata={
                'params': evaluated.params,
                'spec_hash': spec.content_hash(),
                'execution': exec_cfg.model_dump(mode='json'),
            },
        )

    @staticmethod
    def _init_risk_levels(
        *,
        side: Side,
        entry_fill: float,
        atr_val: float,
        risk: RiskConfig,
    ) -> tuple[float | None, float | None, float | None, float | None, float | None]:
        atr_valid = math.isfinite(atr_val) and atr_val > 0.0
        stop_price: float | None = None
        tp_price: float | None = None
        trail_pct: float | None = risk.trailing_stop_pct
        trail_atr_dist: float | None = (
            risk.trailing_stop_atr_mult * atr_val
            if (risk.trailing_stop_atr_mult is not None and atr_valid)
            else None
        )
        trail_stop: float | None = None

        if side is Side.LONG:
            if risk.stop_loss_pct is not None:
                stop_price = entry_fill * (1.0 - risk.stop_loss_pct)
            elif risk.stop_loss_atr_mult is not None and atr_valid:
                stop_price = entry_fill - risk.stop_loss_atr_mult * atr_val

            if risk.take_profit_pct is not None:
                tp_price = entry_fill * (1.0 + risk.take_profit_pct)
            elif risk.take_profit_atr_mult is not None and atr_valid:
                tp_price = entry_fill + risk.take_profit_atr_mult * atr_val

            if trail_pct is not None:
                trail_stop = entry_fill * (1.0 - trail_pct)
            elif trail_atr_dist is not None:
                trail_stop = entry_fill - trail_atr_dist
        else:
            if risk.stop_loss_pct is not None:
                stop_price = entry_fill * (1.0 + risk.stop_loss_pct)
            elif risk.stop_loss_atr_mult is not None and atr_valid:
                stop_price = entry_fill + risk.stop_loss_atr_mult * atr_val

            if risk.take_profit_pct is not None:
                tp_price = entry_fill * (1.0 - risk.take_profit_pct)
            elif risk.take_profit_atr_mult is not None and atr_valid:
                tp_price = entry_fill - risk.take_profit_atr_mult * atr_val

            if trail_pct is not None:
                trail_stop = entry_fill * (1.0 + trail_pct)
            elif trail_atr_dist is not None:
                trail_stop = entry_fill + trail_atr_dist

        return stop_price, tp_price, trail_pct, trail_atr_dist, trail_stop

    @staticmethod
    def _effective_stop(pos: _OpenPosition) -> tuple[float | None, ExitReason | None]:
        sl = pos.stop_price
        tsl = pos.trail_stop
        if sl is None and tsl is None:
            return None, None
        if sl is None:
            return tsl, ExitReason.TRAILING_STOP
        if tsl is None:
            return sl, ExitReason.STOP_LOSS
        if pos.side is Side.LONG:
            return (tsl, ExitReason.TRAILING_STOP) if tsl >= sl else (sl, ExitReason.STOP_LOSS)
        return (tsl, ExitReason.TRAILING_STOP) if tsl <= sl else (sl, ExitReason.STOP_LOSS)

    @classmethod
    def _check_intrabar_stops(
        cls,
        *,
        pos: _OpenPosition,
        o: float,
        h: float,
        l: float,
        c: float,
        bar_idx: int,
        policy: str,
    ) -> tuple[float | None, ExitReason | None]:
        eff_stop, stop_reason = cls._effective_stop(pos)
        tp = pos.tp_price
        check_gap = pos.entry_bar < bar_idx

        if pos.side is Side.LONG:
            # 1. Gap-through at bar open
            if check_gap:
                if eff_stop is not None and o <= eff_stop:
                    pos.worst_price = min(pos.worst_price, o)
                    return o, stop_reason
                if tp is not None and o >= tp:
                    pos.best_price = max(pos.best_price, o)
                    return o, ExitReason.TAKE_PROFIT

            # 2. Intrabar hit check against pre-bar stop and TP
            stop_hit = eff_stop is not None and l <= eff_stop
            tp_hit = tp is not None and h >= tp

            if stop_hit and tp_hit:
                if policy == 'optimistic':
                    pos.best_price = max(pos.best_price, tp)
                    return tp, ExitReason.TAKE_PROFIT
                pos.worst_price = min(pos.worst_price, eff_stop)
                return eff_stop, stop_reason
            if stop_hit:
                pos.worst_price = min(pos.worst_price, eff_stop)
                return eff_stop, stop_reason
            if tp_hit:
                pos.best_price = max(pos.best_price, tp)
                return tp, ExitReason.TAKE_PROFIT

            # 3. Update MFE/MAE and ratchet trailing stop from bar high
            if h > pos.best_price:
                pos.best_price = h
            if l < pos.worst_price:
                pos.worst_price = l

            if pos.trail_pct is not None:
                candidate = pos.best_price * (1.0 - pos.trail_pct)
                pos.trail_stop = (
                    candidate if pos.trail_stop is None else max(pos.trail_stop, candidate)
                )
            elif pos.trail_atr_dist is not None:
                candidate = pos.best_price - pos.trail_atr_dist
                pos.trail_stop = (
                    candidate if pos.trail_stop is None else max(pos.trail_stop, candidate)
                )

            # High occurred before Close: if close already breached newly ratcheted trailing stop
            if pos.trail_stop is not None and c <= pos.trail_stop:
                pos.worst_price = min(pos.worst_price, pos.trail_stop)
                return pos.trail_stop, ExitReason.TRAILING_STOP

            return None, None

        # SHORT position
        if check_gap:
            if eff_stop is not None and o >= eff_stop:
                pos.worst_price = max(pos.worst_price, o)
                return o, stop_reason
            if tp is not None and o <= tp:
                pos.best_price = min(pos.best_price, o)
                return o, ExitReason.TAKE_PROFIT

        stop_hit = eff_stop is not None and h >= eff_stop
        tp_hit = tp is not None and l <= tp

        if stop_hit and tp_hit:
            if policy == 'optimistic':
                pos.best_price = min(pos.best_price, tp)
                return tp, ExitReason.TAKE_PROFIT
            pos.worst_price = max(pos.worst_price, eff_stop)
            return eff_stop, stop_reason
        if stop_hit:
            pos.worst_price = max(pos.worst_price, eff_stop)
            return eff_stop, stop_reason
        if tp_hit:
            pos.best_price = min(pos.best_price, tp)
            return tp, ExitReason.TAKE_PROFIT

        if l < pos.best_price:
            pos.best_price = l
        if h > pos.worst_price:
            pos.worst_price = h

        if pos.trail_pct is not None:
            candidate = pos.best_price * (1.0 + pos.trail_pct)
            pos.trail_stop = candidate if pos.trail_stop is None else min(pos.trail_stop, candidate)
        elif pos.trail_atr_dist is not None:
            candidate = pos.best_price + pos.trail_atr_dist
            pos.trail_stop = candidate if pos.trail_stop is None else min(pos.trail_stop, candidate)

        if pos.trail_stop is not None and c >= pos.trail_stop:
            pos.worst_price = max(pos.worst_price, pos.trail_stop)
            return pos.trail_stop, ExitReason.TRAILING_STOP

        return None, None
