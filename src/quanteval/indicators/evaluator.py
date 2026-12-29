"""Causal DSL expression, indicator, and strategy evaluator with non-repainting MTF."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from quanteval.dsl.builder import ExprBuilder
from quanteval.dsl.expr import (
    BinaryExpr,
    Expr,
    IndicatorCallExpr,
    LiteralExpr,
    MTFExpr,
    ParamRefExpr,
    RefExpr,
    SeriesExpr,
    TernaryExpr,
    UnaryExpr,
)
from quanteval.dsl.registry import DEFAULT_REGISTRY, ComponentRegistry
from quanteval.dsl.spec import IndicatorSpec, StrategySpec
from quanteval.exceptions import DSLError
from quanteval.indicators.primitives import BUILTIN_INDICATORS, call_builtin_indicator
from quanteval.types import US_EASTERN, SessionConfig, Timeframe, validate_ohlcv_frame

_EXPR_TYPES = (
    LiteralExpr,
    ParamRefExpr,
    SeriesExpr,
    RefExpr,
    UnaryExpr,
    BinaryExpr,
    TernaryExpr,
    IndicatorCallExpr,
    MTFExpr,
)

_RTH_ANCHOR_MINUTE = 9 * 60 + 30  # 09:30 ET
_RTH_END_MINUTE = 16 * 60  # 16:00 ET


def _parse_hhmm(hhmm: str) -> int:
    parts = hhmm.strip().split(':')
    if len(parts) != 2:
        raise DSLError(f"Invalid HH:MM time string '{hhmm}'")
    return int(parts[0]) * 60 + int(parts[1])


def _bucket_open_timestamps(index: pd.DatetimeIndex, target_tf: Timeframe) -> pd.DatetimeIndex:
    """Map each US/Eastern timestamp to its RTH-anchored bucket open timestamp.

    Anchoring matches US equity TradingView charts:
    - ``1d``: trading day normalized to ``09:30 ET``.
    - ``4h``: ``09:30`` (09:30-13:30) and ``13:30`` (13:30-16:00).
    - ``1h``: ``09:30, 10:30, 11:30, 12:30, 13:30, 14:30, 15:30``.
    - ``5m`` / ``1m``: anchored to ``09:30`` in steps of 5 / 1 minutes.
    """
    idx_et = index.tz_convert(US_EASTERN) if index.tz is not None else index.tz_localize(US_EASTERN)
    day_start = idx_et.normalize()

    if target_tf is Timeframe.D1:
        return day_start + pd.Timedelta(minutes=_RTH_ANCHOR_MINUTE)

    mod = idx_et.hour.to_numpy() * 60 + idx_et.minute.to_numpy()
    step = target_tf.minutes

    if target_tf in (Timeframe.H1, Timeframe.H4):
        bucket_min = np.empty_like(mod)
        rth_mask = (mod >= _RTH_ANCHOR_MINUTE) & (mod < _RTH_END_MINUTE)
        after_mask = mod >= _RTH_END_MINUTE
        pre_mask = mod < _RTH_ANCHOR_MINUTE

        bucket_min[rth_mask] = (
            _RTH_ANCHOR_MINUTE + ((mod[rth_mask] - _RTH_ANCHOR_MINUTE) // step) * step
        )
        bucket_min[after_mask] = (
            _RTH_END_MINUTE + ((mod[after_mask] - _RTH_END_MINUTE) // step) * step
        )
        bucket_min[pre_mask] = (
            _RTH_ANCHOR_MINUTE + ((mod[pre_mask] - _RTH_ANCHOR_MINUTE) // step) * step
        )
    else:
        bucket_min = _RTH_ANCHOR_MINUTE + ((mod - _RTH_ANCHOR_MINUTE) // step) * step

    return day_start + pd.to_timedelta(bucket_min, unit='m')


def _resample_rth_anchored(data: pd.DataFrame, target_tf: Timeframe) -> pd.DataFrame:
    """Resample canonical US/Eastern OHLCV bars to ``target_tf`` anchored at 09:30 ET."""
    buckets = _bucket_open_timestamps(data.index, target_tf)
    grouped = data.groupby(buckets, sort=True)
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
    return resampled


def _project_htf_causally(
    htf_series: pd.Series,
    ltf_index: pd.DatetimeIndex,
    target_tf: Timeframe,
) -> pd.Series:
    """Project HTF values onto LTF bars strictly causally (zero look-ahead).

    An HTF bar with bucket open ``H`` is ONLY visible on LTF bars whose bucket
    open ``B`` satisfies ``H < B`` (strictly after that HTF bar has closed).
    """
    is_bool = pd.api.types.is_bool_dtype(htf_series.dtype)
    if htf_series.empty:
        fill = False if is_bool else np.nan
        dtype = bool if is_bool else float
        return pd.Series(fill, index=ltf_index, dtype=dtype)

    htf_buckets = _bucket_open_timestamps(htf_series.index, target_tf)
    # Deduplicate bucket labels keeping the last bar if external data has duplicates.
    if htf_buckets.duplicated().any():
        dedup_mask = ~htf_buckets.duplicated(keep='last')
        htf_buckets = htf_buckets[dedup_mask]
        htf_vals = htf_series.to_numpy()[dedup_mask]
    else:
        htf_vals = htf_series.to_numpy()

    order = np.argsort(htf_buckets.asi8)
    htf_ns = htf_buckets.asi8[order]
    htf_vals = htf_vals[order]

    ltf_ns = _bucket_open_timestamps(ltf_index, target_tf).asi8
    # First index with htf_ns[idx] >= ltf_ns -> idx - 1 is the latest strictly earlier HTF bar.
    pos = np.searchsorted(htf_ns, ltf_ns, side='left') - 1
    valid = pos >= 0

    if is_bool:
        out_bool = np.zeros(len(ltf_index), dtype=bool)
        if valid.any():
            out_bool[valid] = htf_vals[pos[valid]].astype(bool)
        return pd.Series(out_bool, index=ltf_index, dtype=bool)

    out_float = np.full(len(ltf_index), np.nan, dtype=float)
    if valid.any():
        out_float[valid] = htf_vals[pos[valid]].astype(float)
    return pd.Series(out_float, index=ltf_index, dtype=float)


@dataclass
class StrategyEvaluation:
    """Evaluated signals, intermediate lets, and plots for a StrategySpec."""

    params: dict[str, int | float | bool]
    lets: dict[str, pd.Series] = field(default_factory=dict)
    long_entry: pd.Series | None = None
    long_exit: pd.Series | None = None
    short_entry: pd.Series | None = None
    short_exit: pd.Series | None = None
    plots: dict[str, pd.Series] = field(default_factory=dict)


class DSLEvaluator:
    """Evaluates DSL Expr, IndicatorSpec, and StrategySpec on canonical OHLCV frames."""

    def __init__(self, registry: ComponentRegistry | None = None) -> None:
        self.registry = registry if registry is not None else DEFAULT_REGISTRY

    def evaluate(
        self,
        target: Expr | ExprBuilder | IndicatorSpec | StrategySpec,
        data: pd.DataFrame,
        *,
        params: dict[str, Any] | None = None,
        env: dict[str, pd.Series] | None = None,
        indicators: dict[str, IndicatorSpec] | None = None,
        htf_data: dict[Timeframe, pd.DataFrame] | None = None,
        base_timeframe: Timeframe | None = None,
        session: SessionConfig | None = None,
    ) -> pd.Series | dict[str, pd.Series] | StrategyEvaluation:
        """Dispatch evaluation for an Expr, IndicatorSpec, or StrategySpec."""
        if isinstance(target, ExprBuilder):
            target = target.node
        if isinstance(target, IndicatorSpec):
            return self.evaluate_indicator(
                target,
                data,
                params=params,
                indicators=indicators,
                htf_data=htf_data,
                base_timeframe=base_timeframe,
                session=session,
            )
        if isinstance(target, StrategySpec):
            return self.evaluate_strategy(
                target,
                data,
                params=params,
                htf_data=htf_data,
                session=session,
            )
        return self.evaluate_expr(
            target,
            data,
            params=params,
            env=env,
            indicators=indicators,
            htf_data=htf_data,
            base_timeframe=base_timeframe,
            session=session,
        )

    def evaluate_expr(
        self,
        expr: Expr | ExprBuilder,
        data: pd.DataFrame,
        *,
        params: dict[str, Any] | None = None,
        env: dict[str, pd.Series] | None = None,
        indicators: dict[str, IndicatorSpec] | None = None,
        htf_data: dict[Timeframe, pd.DataFrame] | None = None,
        base_timeframe: Timeframe | None = None,
        session: SessionConfig | None = None,
    ) -> pd.Series:
        """Evaluate a single DSL expression on ``data``."""
        if isinstance(expr, ExprBuilder):
            expr = expr.node
        df = validate_ohlcv_frame(data)
        return self._eval_node(
            expr,
            df,
            params=params or {},
            env=env or {},
            indicators=indicators or {},
            htf_data=htf_data,
            htf_cache={},
            base_timeframe=base_timeframe,
            session=session or SessionConfig(),
            ind_cache={},
        )

    def evaluate_indicator(
        self,
        spec: IndicatorSpec,
        data: pd.DataFrame,
        *,
        params: dict[str, Any] | None = None,
        indicators: dict[str, IndicatorSpec] | None = None,
        htf_data: dict[Timeframe, pd.DataFrame] | None = None,
        base_timeframe: Timeframe | None = None,
        session: SessionConfig | None = None,
        _call_stack: tuple[str, ...] = (),
        _htf_cache: dict[Timeframe, pd.DataFrame] | None = None,
        _ind_cache: dict[tuple[Any, ...], dict[str, pd.Series]] | None = None,
        _validated: bool = False,
    ) -> dict[str, pd.Series]:
        """Evaluate an ``IndicatorSpec`` returning a mapping of output name -> Series."""
        if spec.name in _call_stack:
            chain = ' -> '.join([*_call_stack, spec.name])
            raise DSLError(f'Circular indicator reference detected: {chain}')
        next_stack = (*_call_stack, spec.name)

        df = data if _validated else validate_ohlcv_frame(data)
        resolved = spec.default_params()
        if params:
            for key, val in params.items():
                if key not in spec.params:
                    raise DSLError(f"Unknown parameter '{key}' for indicator '{spec.name}'")
                resolved[key] = spec.params[key].coerce(val)

        if spec.escape_hatch is not None and spec.escape_hatch.kind == 'python':
            reg_name = spec.escape_hatch.registry_name
            if not reg_name:
                raise DSLError(f"Indicator '{spec.name}' python escape hatch missing registry_name")
            custom = self.registry.get_custom_indicator(reg_name)
            raw = custom.fn(df, resolved)
            if isinstance(raw, pd.Series):
                return {'value': raw.reindex(df.index)}
            return {k: v.reindex(df.index) for k, v in raw.items()}

        sess = session or SessionConfig()
        htf_cache = {} if _htf_cache is None else _htf_cache
        ind_cache = {} if _ind_cache is None else _ind_cache
        active_indicators = indicators or {}
        local_env: dict[str, pd.Series] = {}
        for let_name, let_expr in spec.lets.items():
            local_env[let_name] = self._eval_node(
                let_expr,
                df,
                params=resolved,
                env=local_env,
                indicators=active_indicators,
                htf_data=htf_data,
                htf_cache=htf_cache,
                base_timeframe=base_timeframe,
                session=sess,
                call_stack=next_stack,
                ind_cache=ind_cache,
            )

        outputs: dict[str, pd.Series] = {}
        for out_name, out_expr in spec.outputs.items():
            outputs[out_name] = self._eval_node(
                out_expr,
                df,
                params=resolved,
                env=local_env,
                indicators=active_indicators,
                htf_data=htf_data,
                htf_cache=htf_cache,
                base_timeframe=base_timeframe,
                session=sess,
                call_stack=next_stack,
                ind_cache=ind_cache,
            )
        return outputs

    def evaluate_strategy(
        self,
        spec: StrategySpec,
        data: pd.DataFrame,
        *,
        params: dict[str, Any] | None = None,
        htf_data: dict[Timeframe, pd.DataFrame] | None = None,
        session: SessionConfig | None = None,
    ) -> StrategyEvaluation:
        """Evaluate all lets, entry/exit signals, and plots of a ``StrategySpec``."""
        df = validate_ohlcv_frame(data)
        resolved = spec.resolve_params(params)
        sess = session if session is not None else spec.session
        htf_cache: dict[Timeframe, pd.DataFrame] = {}
        ind_cache: dict[tuple[Any, ...], dict[str, pd.Series]] = {}

        local_env: dict[str, pd.Series] = {}
        for let_name, let_expr in spec.lets.items():
            local_env[let_name] = self._eval_node(
                let_expr,
                df,
                params=resolved,
                env=local_env,
                indicators=spec.indicators,
                htf_data=htf_data,
                htf_cache=htf_cache,
                base_timeframe=spec.timeframe,
                session=sess,
                ind_cache=ind_cache,
            )

        def _eval_bool(expr: Expr | None) -> pd.Series | None:
            if expr is None:
                return None
            s = self._eval_node(
                expr,
                df,
                params=resolved,
                env=local_env,
                indicators=spec.indicators,
                htf_data=htf_data,
                htf_cache=htf_cache,
                base_timeframe=spec.timeframe,
                session=sess,
                ind_cache=ind_cache,
            )
            return s.fillna(False).astype(bool)

        plots: dict[str, pd.Series] = {}
        for plot_name, plot_expr in spec.plots.items():
            plots[plot_name] = self._eval_node(
                plot_expr,
                df,
                params=resolved,
                env=local_env,
                indicators=spec.indicators,
                htf_data=htf_data,
                htf_cache=htf_cache,
                base_timeframe=spec.timeframe,
                session=sess,
                ind_cache=ind_cache,
            )

        return StrategyEvaluation(
            params=resolved,
            lets=local_env,
            long_entry=_eval_bool(spec.long_entry),
            long_exit=_eval_bool(spec.long_exit),
            short_entry=_eval_bool(spec.short_entry),
            short_exit=_eval_bool(spec.short_exit),
            plots=plots,
        )

    def _eval_series_field(
        self,
        field_name: str,
        df: pd.DataFrame,
        *,
        base_timeframe: Timeframe | None,
        session: SessionConfig,
    ) -> pd.Series:
        if field_name in ('open', 'high', 'low', 'close', 'volume'):
            return df[field_name].astype(float)
        if field_name == 'hl2':
            return (df['high'].astype(float) + df['low'].astype(float)) / 2.0
        if field_name == 'hlc3':
            return (
                df['high'].astype(float) + df['low'].astype(float) + df['close'].astype(float)
            ) / 3.0
        if field_name == 'ohlc4':
            return (
                df['open'].astype(float)
                + df['high'].astype(float)
                + df['low'].astype(float)
                + df['close'].astype(float)
            ) / 4.0
        if field_name == 'bar_index':
            return pd.Series(np.arange(len(df), dtype=float), index=df.index, dtype=float)

        idx_et = (
            df.index.tz_convert(US_EASTERN)
            if df.index.tz is not None
            else df.index.tz_localize(US_EASTERN)
        )
        rth_start = _parse_hhmm(session.rth_start)
        rth_end = _parse_hhmm(session.rth_end)
        mod = (
            idx_et.hour.to_numpy() * 60.0
            + idx_et.minute.to_numpy()
            + idx_et.second.to_numpy() / 60.0
        )

        if field_name == 'session_minute':
            return pd.Series(mod - float(rth_start), index=df.index, dtype=float)

        if field_name == 'is_rth':
            if base_timeframe is Timeframe.D1 and np.all(mod == 0.0):
                return pd.Series(True, index=df.index, dtype=bool)
            weekdays = idx_et.day_of_week.to_numpy() < 5
            mask = weekdays & (mod >= rth_start) & (mod < rth_end)
            return pd.Series(mask, index=df.index, dtype=bool)

        dates = pd.Series(idx_et.normalize(), index=df.index)
        if field_name == 'is_first_bar':
            return (dates != dates.shift(1)).fillna(True).astype(bool)
        if field_name == 'is_last_bar':
            if base_timeframe is Timeframe.D1:
                return pd.Series(True, index=df.index, dtype=bool)
            if base_timeframe is not None:
                step_mins = float(base_timeframe.minutes)
            else:
                if len(idx_et) >= 2:
                    same_day = idx_et.date[1:] == idx_et.date[:-1]
                    if not np.any(same_day):
                        return pd.Series(True, index=df.index, dtype=bool)
                    diffs = np.diff(mod)[same_day]
                    pos_diffs = diffs[diffs > 0]
                    step_mins = float(np.median(pos_diffs)) if len(pos_diffs) > 0 else 5.0
                else:
                    step_mins = 5.0
            mask = (mod >= (float(rth_end) - step_mins)) & (mod < float(rth_end))
            return pd.Series(mask, index=df.index, dtype=bool)

        raise DSLError(f"Unsupported series field '{field_name}'")

    def _eval_node(
        self,
        expr: Expr,
        df: pd.DataFrame,
        *,
        params: dict[str, Any],
        env: dict[str, pd.Series],
        indicators: dict[str, IndicatorSpec],
        htf_data: dict[Timeframe, pd.DataFrame] | None,
        htf_cache: dict[Timeframe, pd.DataFrame],
        base_timeframe: Timeframe | None,
        session: SessionConfig,
        call_stack: tuple[str, ...] = (),
        ind_cache: dict[tuple[Any, ...], dict[str, pd.Series]] | None = None,
    ) -> pd.Series:
        if isinstance(expr, LiteralExpr):
            dtype = bool if isinstance(expr.value, bool) else float
            return pd.Series(expr.value, index=df.index, dtype=dtype)

        if isinstance(expr, ParamRefExpr):
            if expr.name not in params:
                raise DSLError(f"Undefined parameter '{expr.name}'")
            val = params[expr.name]
            dtype = bool if isinstance(val, bool) else float
            return pd.Series(val, index=df.index, dtype=dtype)

        if isinstance(expr, SeriesExpr):
            return self._eval_series_field(
                expr.field, df, base_timeframe=base_timeframe, session=session
            )

        if isinstance(expr, RefExpr):
            if expr.name not in env:
                raise DSLError(f"Undefined let reference '{expr.name}'")
            return env[expr.name]

        if isinstance(expr, UnaryExpr):
            operand = self._eval_node(
                expr.operand,
                df,
                params=params,
                env=env,
                indicators=indicators,
                htf_data=htf_data,
                htf_cache=htf_cache,
                base_timeframe=base_timeframe,
                session=session,
                call_stack=call_stack,
                ind_cache=ind_cache,
            )
            if expr.op == '-':
                return -operand.astype(float)
            if expr.op == 'not':
                return ~operand.fillna(False).astype(bool)
            if expr.op == 'abs':
                return operand.astype(float).abs()
            if expr.op == 'log':
                arr = operand.astype(float)
                return np.log(arr.where(arr > 0.0, np.nan))
            if expr.op == 'sqrt':
                arr = operand.astype(float)
                return np.sqrt(arr.where(arr >= 0.0, np.nan))
            raise DSLError(f"Unsupported unary op '{expr.op}'")

        if isinstance(expr, BinaryExpr):
            left = self._eval_node(
                expr.left,
                df,
                params=params,
                env=env,
                indicators=indicators,
                htf_data=htf_data,
                htf_cache=htf_cache,
                base_timeframe=base_timeframe,
                session=session,
                call_stack=call_stack,
                ind_cache=ind_cache,
            )
            right = self._eval_node(
                expr.right,
                df,
                params=params,
                env=env,
                indicators=indicators,
                htf_data=htf_data,
                htf_cache=htf_cache,
                base_timeframe=base_timeframe,
                session=session,
                call_stack=call_stack,
                ind_cache=ind_cache,
            )
            op = expr.op
            if op == '+':
                return left.astype(float) + right.astype(float)
            if op == '-':
                return left.astype(float) - right.astype(float)
            if op == '*':
                return left.astype(float) * right.astype(float)
            if op == '/':
                return left.astype(float) / right.astype(float).replace(0.0, np.nan)
            if op == '>':
                return (left.astype(float) > right.astype(float)).fillna(False).astype(bool)
            if op == '>=':
                return (left.astype(float) >= right.astype(float)).fillna(False).astype(bool)
            if op == '<':
                return (left.astype(float) < right.astype(float)).fillna(False).astype(bool)
            if op == '<=':
                return (left.astype(float) <= right.astype(float)).fillna(False).astype(bool)
            if op == '==':
                return (left == right).fillna(False).astype(bool)
            if op == '!=':
                valid = (~left.isna()) & (~right.isna())
                return ((left != right) & valid).fillna(False).astype(bool)
            if op == 'and':
                return left.fillna(False).astype(bool) & right.fillna(False).astype(bool)
            if op == 'or':
                return left.fillna(False).astype(bool) | right.fillna(False).astype(bool)
            raise DSLError(f"Unsupported binary op '{op}'")

        if isinstance(expr, TernaryExpr):
            cond = (
                self._eval_node(
                    expr.cond,
                    df,
                    params=params,
                    env=env,
                    indicators=indicators,
                    htf_data=htf_data,
                    htf_cache=htf_cache,
                    base_timeframe=base_timeframe,
                    session=session,
                    call_stack=call_stack,
                    ind_cache=ind_cache,
                )
                .fillna(False)
                .astype(bool)
            )
            if_true = self._eval_node(
                expr.if_true,
                df,
                params=params,
                env=env,
                indicators=indicators,
                htf_data=htf_data,
                htf_cache=htf_cache,
                base_timeframe=base_timeframe,
                session=session,
                call_stack=call_stack,
                ind_cache=ind_cache,
            )
            if_false = self._eval_node(
                expr.if_false,
                df,
                params=params,
                env=env,
                indicators=indicators,
                htf_data=htf_data,
                htf_cache=htf_cache,
                base_timeframe=base_timeframe,
                session=session,
                call_stack=call_stack,
                ind_cache=ind_cache,
            )
            both_bool = pd.api.types.is_bool_dtype(if_true.dtype) and pd.api.types.is_bool_dtype(
                if_false.dtype
            )
            dtype = bool if both_bool else float
            return pd.Series(np.where(cond, if_true, if_false), index=df.index, dtype=dtype)

        if isinstance(expr, IndicatorCallExpr):
            return self._eval_indicator_call(
                expr,
                df,
                params=params,
                env=env,
                indicators=indicators,
                htf_data=htf_data,
                htf_cache=htf_cache,
                base_timeframe=base_timeframe,
                session=session,
                call_stack=call_stack,
                ind_cache=ind_cache,
            )

        if isinstance(expr, MTFExpr):
            return self._eval_mtf(
                expr,
                df,
                params=params,
                indicators=indicators,
                htf_data=htf_data,
                htf_cache=htf_cache,
                base_timeframe=base_timeframe,
                session=session,
                call_stack=call_stack,
                ind_cache=ind_cache,
            )

        raise DSLError(f'Unsupported expression node type: {type(expr).__name__}')

    def _eval_indicator_call(
        self,
        expr: IndicatorCallExpr,
        df: pd.DataFrame,
        *,
        params: dict[str, Any],
        env: dict[str, pd.Series],
        indicators: dict[str, IndicatorSpec],
        htf_data: dict[Timeframe, pd.DataFrame] | None,
        htf_cache: dict[Timeframe, pd.DataFrame],
        base_timeframe: Timeframe | None,
        session: SessionConfig,
        call_stack: tuple[str, ...] = (),
        ind_cache: dict[tuple[Any, ...], dict[str, pd.Series]] | None = None,
    ) -> pd.Series:
        resolved_args: dict[str, Any] = {}
        for arg_name, raw_val in expr.args.items():
            if isinstance(raw_val, LiteralExpr):
                resolved_args[arg_name] = raw_val.value
            elif isinstance(raw_val, ParamRefExpr):
                if raw_val.name not in params:
                    raise DSLError(f"Undefined parameter '{raw_val.name}' in call to '{expr.name}'")
                resolved_args[arg_name] = params[raw_val.name]
            elif isinstance(raw_val, _EXPR_TYPES):
                resolved_args[arg_name] = self._eval_node(
                    raw_val,
                    df,
                    params=params,
                    env=env,
                    indicators=indicators,
                    htf_data=htf_data,
                    htf_cache=htf_cache,
                    base_timeframe=base_timeframe,
                    session=session,
                    call_stack=call_stack,
                    ind_cache=ind_cache,
                )
            else:
                resolved_args[arg_name] = raw_val

        def _eval_spec_cached(ind_spec: IndicatorSpec) -> dict[str, pd.Series]:
            cache_key: tuple[Any, ...] | None = None
            if ind_cache is not None and all(
                isinstance(v, (int, float, bool, str, type(None))) for v in resolved_args.values()
            ):
                cache_key = (
                    id(df),
                    id(ind_spec),
                    base_timeframe,
                    session.rth_start,
                    session.rth_end,
                    tuple(sorted((k, type(v).__name__, v) for k, v in resolved_args.items())),
                )
                cached = ind_cache.get(cache_key)
                if cached is not None:
                    return cached
            outputs = self.evaluate_indicator(
                ind_spec,
                df,
                params=resolved_args,
                indicators=indicators,
                htf_data=htf_data,
                base_timeframe=base_timeframe,
                session=session,
                _call_stack=call_stack,
                _htf_cache=htf_cache,
                _ind_cache=ind_cache,
                _validated=True,
            )
            if cache_key is not None and ind_cache is not None:
                ind_cache[cache_key] = outputs
            return outputs

        # 1. Embedded IndicatorSpec on strategy
        if expr.name in indicators:
            outputs = _eval_spec_cached(indicators[expr.name])
            return self._select_output(expr.name, outputs, expr.output)

        # 2. Registered IndicatorSpec in ComponentRegistry
        if self.registry.has_indicator(expr.name):
            outputs = _eval_spec_cached(self.registry.get_indicator(expr.name))
            return self._select_output(expr.name, outputs, expr.output)

        # 3. Registered custom Python escape-hatch indicator
        if self.registry.has_custom_indicator(expr.name):
            custom = self.registry.get_custom_indicator(expr.name)
            result = custom.fn(df, resolved_args)
            if isinstance(result, dict):
                aligned = {k: v.reindex(df.index) for k, v in result.items()}
                return self._select_output(expr.name, aligned, expr.output)
            if expr.output is not None:
                raise DSLError(
                    f"Single-output custom indicator '{expr.name}' does not support "
                    f"output '{expr.output}'"
                )
            return result.reindex(df.index)

        # 4. Built-in Pine-canonical primitive
        if expr.name.strip().lower() in BUILTIN_INDICATORS:
            return call_builtin_indicator(expr.name, df, resolved_args, output=expr.output)

        raise DSLError(f"Unknown indicator '{expr.name}'")

    @staticmethod
    def _select_output(
        name: str,
        outputs: dict[str, pd.Series],
        output: str | None,
    ) -> pd.Series:
        if output is None:
            return next(iter(outputs.values()))
        if output not in outputs:
            available = ', '.join(outputs.keys())
            raise DSLError(
                f"Unknown output '{output}' for indicator '{name}'. Available: {available}"
            )
        return outputs[output]

    def _eval_mtf(
        self,
        expr: MTFExpr,
        df: pd.DataFrame,
        *,
        params: dict[str, Any],
        indicators: dict[str, IndicatorSpec],
        htf_data: dict[Timeframe, pd.DataFrame] | None,
        htf_cache: dict[Timeframe, pd.DataFrame],
        base_timeframe: Timeframe | None,
        session: SessionConfig,
        call_stack: tuple[str, ...] = (),
        ind_cache: dict[tuple[Any, ...], dict[str, pd.Series]] | None = None,
    ) -> pd.Series:
        target_tf = expr.timeframe
        if base_timeframe is not None and target_tf.minutes <= base_timeframe.minutes:
            raise DSLError(
                f"MTF timeframe '{target_tf.value}' must be strictly higher than "
                f"base timeframe '{base_timeframe.value}'"
            )
        if target_tf in htf_cache:
            htf_df = htf_cache[target_tf]
        elif htf_data is not None and target_tf in htf_data:
            htf_df = validate_ohlcv_frame(htf_data[target_tf])
            htf_cache[target_tf] = htf_df
        else:
            htf_df = _resample_rth_anchored(df, target_tf)
            htf_cache[target_tf] = htf_df

        htf_series = self._eval_node(
            expr.expr,
            htf_df,
            params=params,
            env={},
            indicators=indicators,
            htf_data=htf_data,
            htf_cache=htf_cache,
            base_timeframe=target_tf,
            session=session,
            call_stack=call_stack,
            ind_cache=ind_cache,
        )
        return _project_htf_causally(htf_series, df.index, target_tf)
