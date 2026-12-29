"""Real PyneCore backtesting backend implementing the BacktestEngine protocol."""

from __future__ import annotations

import math
import os
import re
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pynecore.core.ohlcv import OHLCVWriter
from pynecore.core.script_runner import ScriptRunner
from pynecore.core.syminfo import SymInfo
from pynecore.types.ohlcv import OHLCV

from quanteval.dsl.registry import DEFAULT_REGISTRY, ComponentRegistry
from quanteval.dsl.spec import StrategySpec
from quanteval.exceptions import DSLError, ExecutionError
from quanteval.pine.pyne_compiler import PyneCoreCompiler
from quanteval.types import (
    US_EASTERN,
    BacktestResult,
    ExecutionConfig,
    ExitReason,
    PerformanceSummary,
    Side,
    Timeframe,
    Trade,
    validate_ohlcv_frame,
)

_SECURITY_TF_RE = re.compile(
    r"request\.security\s*\(\s*[^,]+,\s*['\"]([^'\"]+)['\"]",
    re.MULTILINE,
)


def _ohlcv_writer_period(tf: Timeframe) -> str:
    """OHLCVWriter v2 requires ``'1D'`` rather than bare ``'D'``."""
    return '1D' if tf is Timeframe.D1 else tf.pynecore_period


def _build_syminfo(symbol: str, period: str, timezone: str = US_EASTERN) -> SymInfo:
    return SymInfo(
        prefix='NASDAQ',
        description=symbol,
        ticker=symbol,
        currency='USD',
        period=period,
        type='stock',
        mintick=0.01,
        pricescale=100,
        minmove=1,
        pointvalue=1.0,
        mincontract=1.0,
        timezone=timezone,
        volumetype='base',
        opening_hours=[],
        session_starts=[],
        session_ends=[],
    )


def _df_to_candles(df: pd.DataFrame) -> list[OHLCV]:
    timestamps_ms = [int(round(ts.timestamp() * 1000)) for ts in df.index]
    opens = df['open'].to_numpy(dtype=float)
    highs = df['high'].to_numpy(dtype=float)
    lows = df['low'].to_numpy(dtype=float)
    closes = df['close'].to_numpy(dtype=float)
    volumes = df['volume'].to_numpy(dtype=float)
    return [
        OHLCV(
            timestamp=ts_ms,
            open=float(o),
            high=float(h),
            low=float(lo),
            close=float(c),
            volume=float(v),
        )
        for ts_ms, o, h, lo, c, v in zip(timestamps_ms, opens, highs, lows, closes, volumes)
    ]


def _resample_rth_bars(df: pd.DataFrame, target_tf: Timeframe) -> pd.DataFrame:
    """Self-contained US/Eastern RTH-anchored OHLCV resampler (zero Wave-1 coupling)."""
    tz_df = df.copy()
    if tz_df.index.tz is None:
        tz_df.index = tz_df.index.tz_localize(US_EASTERN)
    else:
        tz_df.index = tz_df.index.tz_convert(US_EASTERN)

    idx = tz_df.index
    if target_tf is Timeframe.D1:
        keys = pd.DatetimeIndex(
            [ts.replace(hour=9, minute=30, second=0, microsecond=0) for ts in idx]
        )
    elif target_tf is Timeframe.H4:
        mins = idx.hour * 60 + idx.minute
        keys = pd.DatetimeIndex(
            [
                ts.replace(hour=9 if m < 13 * 60 + 30 else 13, minute=30, second=0, microsecond=0)
                for ts, m in zip(idx, mins)
            ]
        )
    elif target_tf is Timeframe.H1:
        mins_since_open = (idx.hour * 60 + idx.minute) - (9 * 60 + 30)
        bucket = np.maximum(0, mins_since_open // 60)
        keys = pd.DatetimeIndex(
            [
                ts.replace(hour=9, minute=30, second=0, microsecond=0) + pd.Timedelta(hours=int(b))
                for ts, b in zip(idx, bucket)
            ]
        )
    else:
        step = target_tf.minutes
        mins_since_open = (idx.hour * 60 + idx.minute) - (9 * 60 + 30)
        bucket = np.maximum(0, mins_since_open // step)
        keys = pd.DatetimeIndex(
            [
                ts.replace(hour=9, minute=30, second=0, microsecond=0)
                + pd.Timedelta(minutes=int(b) * step)
                for ts, b in zip(idx, bucket)
            ]
        )

    grouped = tz_df.groupby(keys, sort=True)
    resampled = pd.DataFrame(
        {
            'open': grouped['open'].first(),
            'high': grouped['high'].max(),
            'low': grouped['low'].min(),
            'close': grouped['close'].last(),
            'volume': grouped['volume'].sum(),
        }
    )
    resampled.index.name = 'timestamp'
    return validate_ohlcv_frame(resampled)


def _map_exit_reason(raw_trade: Any) -> ExitReason:
    comment = str(getattr(raw_trade, 'exit_comment', '') or '').strip().lower()
    exit_id = str(getattr(raw_trade, 'exit_id', '') or '').strip().lower()
    entry_id = str(getattr(raw_trade, 'entry_id', '') or '').strip().lower()

    if 'stop_loss' in comment or comment == 'sl':
        return ExitReason.STOP_LOSS
    if 'take_profit' in comment or comment == 'tp':
        return ExitReason.TAKE_PROFIT
    if 'trailing' in comment:
        return ExitReason.TRAILING_STOP
    if 'eod' in comment or 'flatten' in comment:
        return ExitReason.EOD_FLATTEN
    if exit_id and entry_id and exit_id != entry_id and exit_id in {'long', 'short'}:
        return ExitReason.REVERSE
    if 'exit' in exit_id and not comment:
        # Fallback if a custom escape-hatch strategy.exit omitted comments
        profit = float(getattr(raw_trade, 'profit', 0.0))
        return ExitReason.TAKE_PROFIT if profit > 0 else ExitReason.STOP_LOSS
    return ExitReason.SIGNAL


def _convert_pyne_trade(
    raw_trade: Any, *, trade_id: int, symbol: str, timezone: str = US_EASTERN
) -> Trade:
    sign = float(getattr(raw_trade, 'sign', 1.0))
    side = Side.LONG if sign >= 0 else Side.SHORT
    entry_time = pd.Timestamp(int(raw_trade.entry_time), unit='ms', tz='UTC').tz_convert(timezone)
    exit_time = pd.Timestamp(int(raw_trade.exit_time), unit='ms', tz='UTC').tz_convert(timezone)
    entry_price = float(raw_trade.entry_price)
    exit_price = float(raw_trade.exit_price)
    qty = abs(float(raw_trade.size))
    commission = float(getattr(raw_trade, 'commission', 0.0) or 0.0)
    net_pnl = float(getattr(raw_trade, 'profit', 0.0) or 0.0)
    gross_pnl = net_pnl + commission
    notional = entry_price * qty
    return_pct = (net_pnl / notional) if notional > 0.0 else 0.0
    bars_held = max(0, int(raw_trade.exit_bar_index) - int(raw_trade.entry_bar_index))
    duration_minutes = max(0.0, (exit_time - entry_time).total_seconds() / 60.0)
    mfe_pct = float(getattr(raw_trade, 'max_runup_percent', 0.0) or 0.0) / 100.0
    mae_raw = float(getattr(raw_trade, 'max_drawdown_percent', 0.0) or 0.0)
    mae_pct = -abs(mae_raw) / 100.0

    return Trade(
        trade_id=trade_id,
        symbol=symbol,
        side=side,
        entry_time=entry_time,
        exit_time=exit_time,
        entry_price=entry_price,
        exit_price=exit_price,
        qty=qty,
        gross_pnl=gross_pnl,
        commission=commission,
        slippage=0.0,
        net_pnl=net_pnl,
        return_pct=return_pct,
        bars_held=bars_held,
        duration_minutes=duration_minutes,
        exit_reason=_map_exit_reason(raw_trade),
        mfe_pct=mfe_pct,
        mae_pct=mae_pct,
    )


def _to_float_or_nan(val: Any) -> float:
    if val is None or isinstance(val, str):
        return float('nan')
    if isinstance(val, bool):
        return 1.0 if val else 0.0
    try:
        f = float(val)
        return f if math.isfinite(f) else float('nan')
    except (TypeError, ValueError):
        return float('nan')


def _compute_performance_summary(
    equity_curve: pd.Series,
    returns: pd.Series,
    positions: pd.Series,
    trades: list[Trade],
    *,
    initial_capital: float,
    timeframe: Timeframe,
    risk_free_rate: float = 0.04,
    benchmark_equity: pd.Series | None = None,
) -> PerformanceSummary:
    """Self-contained timeframe-aware PerformanceSummary computation."""
    bars_count = len(equity_curve)
    if bars_count == 0:
        return PerformanceSummary(timeframe=timeframe)

    ann = timeframe.bars_per_year
    final_equity = float(equity_curve.iloc[-1])
    total_return = (final_equity / initial_capital) - 1.0 if initial_capital > 0 else 0.0
    years = bars_count / ann if ann > 0 else 0.0
    if years > 0.0 and final_equity > 0.0 and initial_capital > 0.0:
        cagr = (final_equity / initial_capital) ** (1.0 / years) - 1.0
    else:
        cagr = 0.0

    ret_arr = returns.to_numpy(dtype=float)
    ret_std = float(np.std(ret_arr, ddof=1)) if bars_count > 1 else 0.0
    annual_vol = ret_std * math.sqrt(ann)

    rf_per_bar = risk_free_rate / ann if ann > 0 else 0.0
    excess = ret_arr - rf_per_bar
    excess_mean = float(np.mean(excess)) if bars_count > 0 else 0.0
    sharpe = (excess_mean / ret_std) * math.sqrt(ann) if ret_std > 0.0 else 0.0

    downside = np.minimum(excess, 0.0)
    downside_std = float(np.sqrt(np.mean(downside * downside))) if bars_count > 0 else 0.0
    sortino = (
        (excess_mean / downside_std) * math.sqrt(ann)
        if (ret_std > 1e-12 and downside_std > 1e-12)
        else 0.0
    )

    running_max = equity_curve.cummax()
    drawdown = equity_curve / running_max - 1.0
    max_dd = float(drawdown.min()) if bars_count > 0 else 0.0
    calmar = (cagr / abs(max_dd)) if abs(max_dd) > 0.0 else 0.0

    # Drawdown duration in bars & hours
    max_dd_bars = 0
    max_dd_hours = 0.0
    peak_idx = 0
    peak_val = float(equity_curve.iloc[0])
    idx = equity_curve.index
    for i, eq_val in enumerate(equity_curve.to_numpy(dtype=float)):
        if eq_val >= peak_val:
            peak_val = eq_val
            peak_idx = i
        else:
            dur_bars = i - peak_idx
            if dur_bars > max_dd_bars:
                max_dd_bars = dur_bars
            dur_hours = (idx[i] - idx[peak_idx]).total_seconds() / 3600.0
            if dur_hours > max_dd_hours:
                max_dd_hours = dur_hours

    num_trades = len(trades)
    long_trades = sum(1 for t in trades if t.side is Side.LONG)
    short_trades = sum(1 for t in trades if t.side is Side.SHORT)
    wins = [t for t in trades if t.net_pnl > 0.0]
    losses = [t for t in trades if t.net_pnl < 0.0]
    gross_profit = sum(t.net_pnl for t in wins)
    gross_loss = abs(sum(t.net_pnl for t in losses))
    if gross_loss > 0.0:
        profit_factor = gross_profit / gross_loss
    elif gross_profit > 0.0:
        profit_factor = float('inf')
    else:
        profit_factor = 0.0

    expectancy = (sum(t.net_pnl for t in trades) / num_trades) if num_trades > 0 else 0.0
    win_rate = (len(wins) / num_trades) if num_trades > 0 else 0.0
    avg_win_pct = float(np.mean([t.return_pct for t in wins])) if wins else 0.0
    avg_loss_pct = float(np.mean([t.return_pct for t in losses])) if losses else 0.0
    payoff_ratio = (avg_win_pct / abs(avg_loss_pct)) if avg_loss_pct != 0.0 else 0.0
    avg_bars_held = float(np.mean([t.bars_held for t in trades])) if num_trades > 0 else 0.0
    avg_duration_minutes = (
        float(np.mean([t.duration_minutes for t in trades])) if num_trades > 0 else 0.0
    )
    exposure_pct = float((positions != 0.0).mean()) if bars_count > 0 else 0.0
    total_commission = float(sum(t.commission for t in trades))
    total_slippage = float(sum(t.slippage for t in trades))

    benchmark_return: float | None = None
    alpha: float | None = None
    information_ratio: float | None = None
    if benchmark_equity is not None and len(benchmark_equity) == bars_count:
        b_start = float(benchmark_equity.iloc[0])
        b_end = float(benchmark_equity.iloc[-1])
        if b_start > 0.0:
            benchmark_return = (b_end / b_start) - 1.0
            bench_rets = benchmark_equity.pct_change().fillna(0.0).to_numpy(dtype=float)
            active = ret_arr - bench_rets
            alpha = float(np.mean(active)) * ann
            active_std = float(np.std(active, ddof=1)) if bars_count > 1 else 0.0
            information_ratio = (
                (float(np.mean(active)) / active_std) * math.sqrt(ann) if active_std > 0.0 else 0.0
            )

    return PerformanceSummary(
        total_return=total_return,
        cagr=cagr,
        annual_volatility=annual_vol,
        sharpe_ratio=sharpe,
        sortino_ratio=sortino,
        calmar_ratio=calmar,
        max_drawdown=max_dd,
        max_drawdown_duration_bars=max_dd_bars,
        max_drawdown_duration_hours=max_dd_hours,
        profit_factor=profit_factor if math.isfinite(profit_factor) else 999.0,
        expectancy=expectancy,
        win_rate=win_rate,
        avg_win_pct=avg_win_pct,
        avg_loss_pct=avg_loss_pct,
        payoff_ratio=payoff_ratio,
        num_trades=num_trades,
        long_trades=long_trades,
        short_trades=short_trades,
        avg_bars_held=avg_bars_held,
        avg_duration_minutes=avg_duration_minutes,
        exposure_pct=exposure_pct,
        total_commission=total_commission,
        total_slippage=total_slippage,
        benchmark_return=benchmark_return,
        alpha=alpha,
        information_ratio=information_ratio,
        bars_count=bars_count,
        timeframe=timeframe,
    )


class PyneCoreBackend:
    """Real ``pynesys-pynecore`` execution engine implementing ``BacktestEngine``."""

    name: str = 'pynecore'

    def __init__(self, registry: ComponentRegistry | None = None) -> None:
        self._registry = registry if registry is not None else DEFAULT_REGISTRY
        self._compiler = PyneCoreCompiler(registry=self._registry)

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
    ) -> BacktestResult:
        """Execute a declarative or ``@pyne`` escape-hatch StrategySpec on PyneCore."""
        df = validate_ohlcv_frame(data)
        tf = timeframe if timeframe is not None else spec.timeframe
        exec_cfg = execution or ExecutionConfig(
            costs=spec.costs, session=spec.session, risk=spec.risk
        )

        # Resolve inputs
        resolved_params: dict[str, Any] = {}
        if spec.params:
            resolved_params = spec.resolve_params(params)
        elif params:
            resolved_params = dict(params)

        # Validate transitive MTF timeframes before compiling or executing
        referenced_tfs = spec.referenced_timeframes(registry=self._registry)
        for req_tf in referenced_tfs:
            if req_tf.minutes <= tf.minutes:
                raise DSLError(
                    f"MTF timeframe '{req_tf.value}' must be strictly higher than "
                    f"base timeframe '{tf.value}'"
                )

        is_escape_hatch = spec.escape_hatch is not None
        if is_escape_hatch:
            assert spec.escape_hatch is not None
            if spec.escape_hatch.kind != 'pynecore':
                raise ExecutionError(
                    f"PyneCoreBackend cannot execute escape_hatch kind '{spec.escape_hatch.kind}'"
                )
            if spec.escape_hatch.pyne_code:
                script_source = spec.escape_hatch.pyne_code
            elif spec.escape_hatch.pyne_path:
                src_path = Path(spec.escape_hatch.pyne_path)
                if not src_path.exists():
                    raise ExecutionError(f'Escape-hatch pyne_path does not exist: {src_path}')
                script_source = src_path.read_text(encoding='utf-8')
            else:
                raise ExecutionError('pynecore escape_hatch requires pyne_code or pyne_path')
        else:
            script_source = self._compiler.compile_strategy(
                spec, execution=exec_cfg, median_price=float(df['close'].median())
            )

        # Discover higher timeframes needed for request.security(...)
        needed_tfs: set[Timeframe] = set(referenced_tfs)
        if htf_data:
            needed_tfs.update(htf_data.keys())
        for raw_tf in _SECURITY_TF_RE.findall(script_source):
            try:
                parsed_tf = Timeframe.parse(raw_tf.replace('1D', 'D'))
                if parsed_tf.minutes > tf.minutes:
                    needed_tfs.add(parsed_tf)
            except Exception:
                continue

        candles = _df_to_candles(df)
        syminfo = _build_syminfo(symbol, tf.pynecore_period, timezone=exec_cfg.session.timezone)

        prev_toml_env = os.environ.get('PYNE_SAVE_SCRIPT_TOML')
        os.environ['PYNE_SAVE_SCRIPT_TOML'] = '0'
        try:
            with tempfile.TemporaryDirectory(prefix='quanteval_pyne_') as tmp:
                tmp_dir = Path(tmp)
                script_path = tmp_dir / 'strategy_script.py'
                script_path.write_text(script_source, encoding='utf-8')

                security_data: dict[str, str] = {}
                for htf_tf in sorted(needed_tfs, key=lambda t: t.minutes):
                    if htf_data and htf_tf in htf_data:
                        htf_df = validate_ohlcv_frame(htf_data[htf_tf])
                    else:
                        htf_df = _resample_rth_bars(df, htf_tf)

                    writer_period = _ohlcv_writer_period(htf_tf)
                    htf_path = tmp_dir / f'{symbol}_{writer_period}.ohlcv'
                    with OHLCVWriter(
                        htf_path,
                        writer_period,
                        minmove=1,
                        pricescale=100,
                        timezone=exec_cfg.session.timezone,
                    ) as writer:
                        for c in _df_to_candles(htf_df):
                            writer.write(c)
                    htf_syminfo = _build_syminfo(
                        symbol, writer_period, timezone=exec_cfg.session.timezone
                    )
                    htf_syminfo.save_toml(htf_path.with_suffix('.toml'))

                    path_str = str(htf_path)
                    for key in {
                        htf_tf.pynecore_period,
                        writer_period,
                        f'NASDAQ:{symbol}:{htf_tf.pynecore_period}',
                        f'NASDAQ:{symbol}:{writer_period}',
                    }:
                        security_data[key] = path_str

                runner_settings: dict[str, Any] | None = None
                if is_escape_hatch and execution is not None:
                    runner_settings = {
                        'initial_capital': exec_cfg.initial_capital,
                        'process_orders_on_close': exec_cfg.process_orders_on_close,
                    }

                try:
                    runner = ScriptRunner(
                        script_path,
                        candles,
                        syminfo,
                        inputs=resolved_params or None,
                        settings=runner_settings,
                        security_data=security_data or None,
                    )
                except Exception as exc:
                    raise ExecutionError(
                        f'PyneCore ScriptRunner initialization failed: {exc}'
                    ) from exc

                if runner.script.position is None:
                    raise ExecutionError(
                        'PyneCore script did not register a @script.strategy position'
                    )

                actual_initial_capital = float(
                    getattr(runner.script, 'initial_capital', exec_cfg.initial_capital)
                )

                raw_trades: list[Any] = []
                equity_vals: list[float] = []
                position_vals: list[float] = []
                plot_buffers: dict[str, list[float]] = {}
                bar_idx = 0

                try:
                    for _candle, plot_data, new_trades in runner.run_iter():
                        raw_trades.extend(new_trades)
                        pos = runner.script.position
                        equity_vals.append(float(pos.equity))
                        position_vals.append(float(pos.size))

                        for col in plot_data:
                            if col not in plot_buffers:
                                plot_buffers[col] = [float('nan')] * bar_idx
                        for col, buf in plot_buffers.items():
                            buf.append(_to_float_or_nan(plot_data.get(col)))
                        bar_idx += 1
                except Exception as exc:
                    raise ExecutionError(f'PyneCore execution failed: {exc}') from exc

                open_trades_count = len(runner.script.position.open_trades)
        finally:
            if prev_toml_env is None:
                os.environ.pop('PYNE_SAVE_SCRIPT_TOML', None)
            else:
                os.environ['PYNE_SAVE_SCRIPT_TOML'] = prev_toml_env

        trades = [
            _convert_pyne_trade(
                rt, trade_id=i + 1, symbol=symbol, timezone=exec_cfg.session.timezone
            )
            for i, rt in enumerate(raw_trades)
        ]

        equity_curve = pd.Series(equity_vals, index=df.index, name='equity', dtype=float)
        returns = equity_curve.pct_change().fillna(0.0)
        if len(equity_curve) > 0 and actual_initial_capital > 0.0:
            returns.iloc[0] = (float(equity_curve.iloc[0]) / actual_initial_capital) - 1.0
        returns.name = 'returns'
        positions = pd.Series(position_vals, index=df.index, name='position', dtype=float)

        if benchmark_data is not None:
            bench_df = validate_ohlcv_frame(benchmark_data)
            bench_close = bench_df['close'].reindex(df.index, method='ffill').bfill()
        else:
            bench_close = df['close']
        benchmark_equity = actual_initial_capital * (bench_close / float(bench_close.iloc[0]))
        benchmark_equity.name = 'benchmark_equity'

        indicator_values = {
            col: pd.Series(vals, index=df.index, name=col, dtype=float)
            for col, vals in plot_buffers.items()
        }

        summary = _compute_performance_summary(
            equity_curve,
            returns,
            positions,
            trades,
            initial_capital=actual_initial_capital,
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
            indicator_values=indicator_values,
            metadata={
                'params': resolved_params,
                'escape_hatch': is_escape_hatch,
                'open_trades_at_end': open_trades_count,
                'initial_capital': actual_initial_capital,
            },
        )
