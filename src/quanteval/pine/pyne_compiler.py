"""Deterministic DSL-to-PyneCore (@pyne Python) compiler."""

from __future__ import annotations

import keyword
import re
from typing import Any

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
    walk_expr,
)
from quanteval.dsl.registry import DEFAULT_REGISTRY, ComponentRegistry
from quanteval.dsl.spec import IndicatorSpec, ParamSpec, StrategySpec
from quanteval.exceptions import CompilationError, DSLError
from quanteval.types import CostConfig, ExecutionConfig, RiskConfig, SessionConfig, Timeframe

_PYNE_RESERVED: frozenset[str] = frozenset(keyword.kwlist) | frozenset(
    {
        'open',
        'high',
        'low',
        'close',
        'volume',
        'hl2',
        'hlc3',
        'ohlc4',
        'bar_index',
        'time',
        'hour',
        'minute',
        'na',
        'nz',
        'ta',
        'math',
        'strategy',
        'script',
        'input',
        'plot',
        'request',
        'syminfo',
        'timeframe',
        'barmerge',
        'barstate',
        'Series',
        'Persistent',
        'in_rth',
        'in_entry_window',
        'is_eod_flatten',
        'long_entry_cond',
        'long_exit_cond',
        'short_entry_cond',
        'short_exit_cond',
    }
)

_BUILTIN_PRICE_SERIES: frozenset[str] = frozenset(
    {'open', 'high', 'low', 'close', 'volume', 'hl2', 'hlc3', 'ohlc4'}
)

_SIMPLE_PYNE_ATOM_RE = re.compile(r'^(?:[A-Za-z_][A-Za-z0-9_]*|-?\d+(?:\.\d+)?|True|False)$')

_STATEFUL_PRIMITIVES: frozenset[str] = frozenset(
    {
        'session_open',
        'session_high',
        'session_low',
        'session_cumsum',
        'opening_range',
        'tod_avg',
    }
)


def _indicator_needs_inline_expansion(
    ind_name: str,
    indicators: dict[str, IndicatorSpec],
    _visiting: set[str] | None = None,
) -> bool:
    visiting = set() if _visiting is None else _visiting
    if ind_name in visiting or ind_name not in indicators:
        return False
    visiting.add(ind_name)
    ind_spec = indicators[ind_name]
    for expr in (*ind_spec.lets.values(), *ind_spec.outputs.values()):
        for node in walk_expr(expr):
            if isinstance(node, MTFExpr):
                return True
            if isinstance(node, IndicatorCallExpr):
                if node.name in _STATEFUL_PRIMITIVES:
                    return True
                if node.name in indicators and _indicator_needs_inline_expansion(
                    node.name, indicators, visiting
                ):
                    return True
    visiting.discard(ind_name)
    return False


def _sanitize_ident(name: str, prefix: str = 'v_') -> str:
    cleaned = re.sub(r'[^A-Za-z0-9_]', '_', name).strip('_')
    if not cleaned or cleaned[0].isdigit():
        cleaned = f'{prefix}{cleaned}'
    if cleaned in _PYNE_RESERVED:
        cleaned = f'{prefix}{cleaned}'
    return cleaned


def _hhmm_to_pine(hhmm: str) -> str:
    parts = hhmm.strip().split(':')
    if len(parts) != 2:
        raise CompilationError(f"Invalid HH:MM session time '{hhmm}'")
    return f'{int(parts[0]):02d}{int(parts[1]):02d}'


def _hhmm_to_minutes(hhmm: str) -> int:
    parts = hhmm.strip().split(':')
    if len(parts) != 2:
        raise CompilationError(f"Invalid HH:MM session time '{hhmm}'")
    return int(parts[0]) * 60 + int(parts[1])


def _pyne_security_tf(tf: Timeframe) -> str:
    """Return the PyneCore canonical timeframe string for ``request.security``."""
    return '1D' if tf is Timeframe.D1 else tf.pynecore_period


def _validate_indicator_call_args(name: str, args: dict[str, Any], ind_spec: IndicatorSpec) -> None:
    unknown = sorted(set(args) - set(ind_spec.params))
    if unknown:
        raise CompilationError(f"Unknown argument(s) {unknown} for indicator '{name}'")
    for arg_name, val in args.items():
        if not isinstance(val, (bool, int, float, LiteralExpr, ParamRefExpr)):
            raise CompilationError(
                f"Scalar parameter '{arg_name}' for indicator '{name}' cannot receive "
                f'dynamic expression ({type(val).__name__})'
            )


class _PyneExprEmitter:
    """Recursive AST-to-@pyne expression emitter with Series/MTF hoisting."""

    def __init__(
        self,
        *,
        param_map: dict[str, str],
        let_map: dict[str, str],
        let_exprs: dict[str, Expr],
        embedded_indicators: dict[str, IndicatorSpec],
        indicator_fn_map: dict[str, tuple[str, list[str], list[str]]],
        helper_defs: list[str],
        counter: list[int],
        inline_indicators: set[str] | None = None,
        inline_cache: dict[tuple[str, tuple[tuple[str, str], ...]], dict[str, str]] | None = None,
        or_cache: dict[str, dict[str, str]] | None = None,
        inline_refs: bool = False,
        timezone: str = 'America/New_York',
        base_timeframe: Timeframe | None = None,
        rth_end: str = '16:00',
    ) -> None:
        self.param_map = param_map
        self.let_map = let_map
        self.let_exprs = let_exprs
        self.embedded_indicators = embedded_indicators
        self.indicator_fn_map = indicator_fn_map
        self.helper_defs = helper_defs
        self.counter = counter
        self.inline_indicators = set() if inline_indicators is None else inline_indicators
        self.inline_cache = {} if inline_cache is None else inline_cache
        self.or_cache = {} if or_cache is None else or_cache
        self.inline_refs = inline_refs
        self.timezone = timezone
        self.base_timeframe = base_timeframe
        self.rth_end = rth_end

    def _next_id(self) -> int:
        idx = self.counter[0]
        self.counter[0] += 1
        return idx

    def emit(self, expr: Expr, stmts: list[str]) -> str:
        if isinstance(expr, LiteralExpr):
            return repr(expr.value)

        if isinstance(expr, ParamRefExpr):
            if expr.name not in self.param_map:
                raise CompilationError(f"Unknown parameter '{expr.name}'")
            return self.param_map[expr.name]

        if isinstance(expr, RefExpr):
            if self.inline_refs and expr.name in self.let_exprs:
                return self.emit(self.let_exprs[expr.name], stmts)
            if expr.name not in self.let_map:
                raise CompilationError(f"Unknown let reference '{expr.name}'")
            return self.let_map[expr.name]

        if isinstance(expr, SeriesExpr):
            return self._emit_series(expr.field)

        if isinstance(expr, UnaryExpr):
            operand = self.emit(expr.operand, stmts)
            if expr.op == '-':
                return f'(-({operand}))'
            if expr.op == 'not':
                return f'(not bool(nz({operand}, False)))'
            if expr.op == 'abs':
                return f'math.abs({operand})'
            if expr.op == 'log':
                return f'math.log({operand})'
            if expr.op == 'sqrt':
                return f'math.sqrt({operand})'
            raise CompilationError(f"Unsupported unary operator '{expr.op}'")

        if isinstance(expr, BinaryExpr):
            left = self.emit(expr.left, stmts)
            right = self.emit(expr.right, stmts)
            if expr.op in {'and', 'or'}:
                # Hoist right side so stateful ta.* calls never get skipped by short-circuiting
                tid = self._next_id()
                lv, rv = f'_lhs_{tid}', f'_rhs_{tid}'
                stmts.append(f'{lv} = bool(nz({left}, False))')
                stmts.append(f'{rv} = bool(nz({right}, False))')
                return f'({lv} {expr.op} {rv})'
            return f'({left} {expr.op} {right})'

        if isinstance(expr, TernaryExpr):
            cond = self.emit(expr.cond, stmts)
            t_val = self.emit(expr.if_true, stmts)
            f_val = self.emit(expr.if_false, stmts)
            tid = self._next_id()
            tv, fv = f'_then_{tid}', f'_else_{tid}'
            stmts.append(f'{tv} = {t_val}')
            stmts.append(f'{fv} = {f_val}')
            return f'({tv} if bool(nz({cond}, False)) else {fv})'

        if isinstance(expr, MTFExpr):
            return self._emit_mtf(expr, stmts)

        if isinstance(expr, IndicatorCallExpr):
            return self._emit_indicator_call(expr, stmts)

        raise CompilationError(f'Unsupported expression node: {type(expr).__name__}')

    def _emit_arg(
        self, args: dict[str, Any], key: str, default: str | None, stmts: list[str]
    ) -> str:
        if key not in args:
            if default is None:
                raise CompilationError(f"Missing required argument '{key}'")
            return default
        val = args[key]
        if isinstance(val, (bool, int, float, str)):
            return repr(val)
        return self.emit(val, stmts)

    def _emit_series(self, field: str) -> str:
        if field in {'open', 'high', 'low', 'close', 'volume', 'hl2', 'hlc3', 'ohlc4', 'bar_index'}:
            return field
        if field == 'session_minute':
            return '((hour - 9) * 60 + (minute - 30))'
        if field == 'is_rth':
            return f"(not na(time(timeframe.period, '0930-1600', {self.timezone!r})))"
        if field == 'is_first_bar':
            return "(barstate.isfirst or bool(nz(timeframe.change('D'), False)))"
        if field == 'is_last_bar':
            if self.base_timeframe is Timeframe.D1:
                return 'True'
            step_mins = self.base_timeframe.minutes if self.base_timeframe is not None else 5
            rth_end_mins = _hhmm_to_minutes(self.rth_end)
            cutoff = rth_end_mins - step_mins
            return (
                f'(((hour * 60 + minute) >= {cutoff}) and ((hour * 60 + minute) < {rth_end_mins}))'
            )
        raise CompilationError(f"Unsupported series field '{field}'")

    def _collect_param_refs(self, expr: Expr) -> list[str]:
        found: list[str] = []
        seen: set[str] = set()

        def _visit(node: Any) -> None:
            if isinstance(node, ParamRefExpr):
                if node.name not in seen:
                    seen.add(node.name)
                    found.append(node.name)
            elif isinstance(node, RefExpr) and node.name in self.let_exprs:
                _visit(self.let_exprs[node.name])
            elif isinstance(node, UnaryExpr):
                _visit(node.operand)
            elif isinstance(node, BinaryExpr):
                _visit(node.left)
                _visit(node.right)
            elif isinstance(node, TernaryExpr):
                _visit(node.cond)
                _visit(node.if_true)
                _visit(node.if_false)
            elif isinstance(node, MTFExpr):
                _visit(node.expr)
            elif isinstance(node, IndicatorCallExpr):
                for v in node.args.values():
                    if not isinstance(v, (int, float, str, bool)):
                        _visit(v)

        _visit(expr)
        return found

    def _emit_mtf(self, expr: MTFExpr, stmts: list[str]) -> str:
        tf_str = repr(_pyne_security_tf(expr.timeframe))
        inner_stmts: list[str] = []
        sub_emitter = _PyneExprEmitter(
            param_map=self.param_map,
            let_map=self.let_map,
            let_exprs=self.let_exprs,
            embedded_indicators=self.embedded_indicators,
            indicator_fn_map=self.indicator_fn_map,
            helper_defs=self.helper_defs,
            counter=self.counter,
            inline_indicators=self.inline_indicators,
            inline_cache={},
            or_cache={},
            inline_refs=True,
            timezone=self.timezone,
            base_timeframe=expr.timeframe,
            rth_end=self.rth_end,
        )
        inner_expr = sub_emitter.emit(expr.expr, inner_stmts)
        if not inner_stmts:
            sec_expr = inner_expr
        else:
            fn_id = self._next_id()
            fn_name = f'_mtf_expr_{fn_id}'
            used_params: list[str] = []
            seen_param_vars: set[str] = set()
            for p in self._collect_param_refs(expr.expr):
                v = self.param_map[p]
                if v.isidentifier() and not keyword.iskeyword(v) and v not in seen_param_vars:
                    seen_param_vars.add(v)
                    used_params.append(v)
            sig = ', '.join(used_params)
            fn_lines = [f'def {fn_name}({sig}):']
            for s in inner_stmts:
                fn_lines.append(f'    {s}')
            fn_lines.append(f'    return {inner_expr}')
            self.helper_defs.append('\n'.join(fn_lines))
            sec_expr = f'{fn_name}({sig})'

        tid = self._next_id()
        var_name = f'_mtf_{tid}'
        if expr.timeframe is Timeframe.D1:
            stmts.append(
                f'{var_name} = request.security('
                f'syminfo.tickerid, {tf_str}, {sec_expr}, '
                f'barmerge.gaps_off, barmerge.lookahead_off)'
            )
            return var_name

        raw_name = f'_mtf_raw_{tid}'
        stmts.append(
            f'{raw_name}: Series = request.security('
            f'syminfo.tickerid, {tf_str}, {sec_expr}, '
            f'barmerge.gaps_off, barmerge.lookahead_off)'
        )
        if expr.timeframe is Timeframe.M5:
            stmts.append(f'{var_name} = {raw_name}[1]')
        else:
            stmts.append(
                f'{var_name} = {raw_name} if '
                f"(barstate.isfirst or bool(nz(timeframe.change('D'), False))) "
                f'else {raw_name}[1]'
            )
        return var_name

    def _emit_inline_indicator(
        self, name: str, args: dict[str, Any], output: str | None, stmts: list[str]
    ) -> str:
        ind_spec = self.embedded_indicators[name]
        _validate_indicator_call_args(name, args, ind_spec)
        if not ind_spec.outputs:
            raise CompilationError(f"Indicator '{name}' has no declarative outputs")
        output_names = list(ind_spec.outputs.keys())
        target_out = output or output_names[0]
        if target_out not in output_names:
            raise CompilationError(
                f"Indicator '{name}' has no output '{target_out}' (available: {output_names})"
            )

        resolved_pairs: list[tuple[str, str]] = []
        for p_name, p_spec in ind_spec.params.items():
            if p_name in args:
                val_str = self._emit_arg(args, p_name, None, stmts)
            else:
                val_str = repr(p_spec.default)
            resolved_pairs.append((p_name, val_str))

        cache_key = (name, tuple(resolved_pairs))
        if cache_key in self.inline_cache:
            return self.inline_cache[cache_key][target_out]

        exp_id = self._next_id()
        prefix = f'_exp_{exp_id}'
        sub_param_map: dict[str, str] = {}
        for p_name, val_str in resolved_pairs:
            if _SIMPLE_PYNE_ATOM_RE.fullmatch(val_str):
                sub_param_map[p_name] = val_str
            else:
                p_var = f'{prefix}_p_{_sanitize_ident(p_name, "p_")}'
                stmts.append(f'{p_var} = {val_str}')
                sub_param_map[p_name] = p_var

        sub_let_map: dict[str, str] = {}
        sub_emitter = _PyneExprEmitter(
            param_map=sub_param_map,
            let_map=sub_let_map,
            let_exprs=ind_spec.lets,
            embedded_indicators=self.embedded_indicators,
            indicator_fn_map=self.indicator_fn_map,
            helper_defs=self.helper_defs,
            counter=self.counter,
            inline_indicators=self.inline_indicators,
            inline_cache=self.inline_cache,
            or_cache=self.or_cache,
            timezone=self.timezone,
            base_timeframe=self.base_timeframe,
            rth_end=self.rth_end,
        )

        for l_name, l_expr in ind_spec.lets.items():
            l_var = f'{prefix}_l_{_sanitize_ident(l_name, "l_")}'
            val = sub_emitter.emit(l_expr, stmts)
            stmts.append(f'{l_var} = {val}')
            sub_let_map[l_name] = l_var

        out_map: dict[str, str] = {}
        for o_name, o_expr in ind_spec.outputs.items():
            o_var = f'{prefix}_o_{_sanitize_ident(o_name, "o_")}'
            val = sub_emitter.emit(o_expr, stmts)
            stmts.append(f'{o_var} = {val}')
            out_map[o_name] = o_var

        self.inline_cache[cache_key] = out_map
        return out_map[target_out]

    def _emit_indicator_call(self, expr: IndicatorCallExpr, stmts: list[str]) -> str:
        name = expr.name
        args = expr.args
        output = expr.output

        # Top-level inline expansion for MTF / stateful IndicatorSpec
        if name in self.inline_indicators:
            return self._emit_inline_indicator(name, args, output, stmts)

        # Embedded IndicatorSpec helper
        if name in self.indicator_fn_map:
            fn_name, param_order, output_names = self.indicator_fn_map[name]
            ind_spec = self.embedded_indicators[name]
            _validate_indicator_call_args(name, args, ind_spec)
            call_args = []
            for p_name in param_order:
                if p_name in args:
                    call_args.append(self._emit_arg(args, p_name, None, stmts))
                else:
                    call_args.append(repr(ind_spec.params[p_name].default))
            call_str = f'{fn_name}({", ".join(call_args)})'
            if len(output_names) == 1:
                if output is not None and output != output_names[0]:
                    raise CompilationError(
                        f"Indicator '{name}' has no output '{output}' (available: {output_names})"
                    )
                return call_str
            target_out = output or output_names[0]
            if target_out not in output_names:
                raise CompilationError(
                    f"Indicator '{name}' has no output '{target_out}' (available: {output_names})"
                )
            tid = self._next_id()
            out_vars = [f'_ind_{tid}_{_sanitize_ident(o, "o_")}' for o in output_names]
            stmts.append(f'{", ".join(out_vars)} = {call_str}')
            return out_vars[output_names.index(target_out)]

        # Built-in ta.* primitives
        if name in {'sma', 'ema', 'wma', 'rma', 'vwma', 'hma', 'roc', 'mom'}:
            src = self._emit_arg(args, 'source', 'close', stmts)
            length = self._emit_arg(args, 'length', None, stmts)
            return f'ta.{name}({src}, {length})'

        if name == 'rsi':
            src = self._emit_arg(args, 'source', 'close', stmts)
            length = self._emit_arg(args, 'length', '14', stmts)
            return f'ta.rsi({src}, {length})'

        if name == 'macd':
            src = self._emit_arg(args, 'source', 'close', stmts)
            fast = self._emit_arg(args, 'fast', '12', stmts)
            slow = self._emit_arg(args, 'slow', '26', stmts)
            sig = self._emit_arg(args, 'signal', '9', stmts)
            tid = self._next_id()
            vm, vs, vh = f'_macd_{tid}', f'_macd_sig_{tid}', f'_macd_hist_{tid}'
            stmts.append(f'{vm}, {vs}, {vh} = ta.macd({src}, {fast}, {slow}, {sig})')
            mapping = {'macd': vm, 'signal': vs, 'hist': vh}
            out_key = output or 'macd'
            if out_key not in mapping:
                raise CompilationError(f"Unknown macd output '{out_key}'")
            return mapping[out_key]

        if name == 'stoch':
            k_len = self._emit_arg(args, 'k_length', '14', stmts)
            d_len = self._emit_arg(args, 'd_length', '3', stmts)
            smooth_k = self._emit_arg(args, 'smooth_k', '1', stmts)
            tid = self._next_id()
            vk, vd = f'_stoch_k_{tid}', f'_stoch_d_{tid}'
            stmts.append(f'{vk} = ta.sma(ta.stoch(close, high, low, {k_len}), {smooth_k})')
            stmts.append(f'{vd} = ta.sma({vk}, {d_len})')
            out_key = output or 'k'
            if out_key == 'k':
                return vk
            if out_key == 'd':
                return vd
            raise CompilationError(f"Unknown stoch output '{out_key}'")

        if name == 'cci':
            src = self._emit_arg(args, 'source', 'hlc3', stmts)
            length = self._emit_arg(args, 'length', '20', stmts)
            return f'ta.cci({src}, {length})'

        if name == 'mfi':
            src = self._emit_arg(args, 'source', 'hlc3', stmts)
            length = self._emit_arg(args, 'length', '14', stmts)
            return f'ta.mfi({src}, {length})'

        if name == 'willr':
            length = self._emit_arg(args, 'length', '14', stmts)
            return f'ta.wpr({length})'

        if name == 'tr':
            return 'ta.tr(True)'

        if name == 'atr':
            length = self._emit_arg(args, 'length', '14', stmts)
            return f'ta.atr({length})'

        if name == 'stdev':
            src = self._emit_arg(args, 'source', 'close', stmts)
            length = self._emit_arg(args, 'length', '20', stmts)
            return f'ta.stdev({src}, {length})'

        if name == 'bbands':
            src = self._emit_arg(args, 'source', 'close', stmts)
            length = self._emit_arg(args, 'length', '20', stmts)
            mult = self._emit_arg(args, 'mult', '2.0', stmts)
            tid = self._next_id()
            vb, vu, vl = f'_bb_basis_{tid}', f'_bb_upper_{tid}', f'_bb_lower_{tid}'
            stmts.append(f'{vb}, {vu}, {vl} = ta.bb({src}, {length}, {mult})')
            out_key = output or 'upper'
            if out_key == 'basis':
                return vb
            if out_key == 'upper':
                return vu
            if out_key == 'lower':
                return vl
            if out_key == 'width':
                return f'(({vu} - {vl}) / {vb} if (not na({vb}) and {vb} != 0.0) else na)'
            if out_key == 'pct_b':
                return (
                    f'((({src}) - {vl}) / ({vu} - {vl}) '
                    f'if (not na({vu}) and ({vu} - {vl}) != 0.0) else na)'
                )
            raise CompilationError(f"Unknown bbands output '{out_key}'")

        if name == 'keltner':
            length = self._emit_arg(args, 'length', '20', stmts)
            mult = self._emit_arg(args, 'mult', '1.5', stmts)
            atr_len = self._emit_arg(args, 'atr_length', '10', stmts)
            tid = self._next_id()
            vb, vr, vu, vl = (
                f'_kc_basis_{tid}',
                f'_kc_rng_{tid}',
                f'_kc_upper_{tid}',
                f'_kc_lower_{tid}',
            )
            stmts.append(f'{vb} = ta.ema(close, {length})')
            stmts.append(f'{vr} = ta.atr({atr_len}) * {mult}')
            stmts.append(f'{vu} = {vb} + {vr}')
            stmts.append(f'{vl} = {vb} - {vr}')
            mapping = {'basis': vb, 'upper': vu, 'lower': vl}
            out_key = output or 'upper'
            if out_key not in mapping:
                raise CompilationError(f"Unknown keltner output '{out_key}'")
            return mapping[out_key]

        if name == 'donchian':
            length = self._emit_arg(args, 'length', '20', stmts)
            tid = self._next_id()
            vu, vl, vm = f'_dc_upper_{tid}', f'_dc_lower_{tid}', f'_dc_mid_{tid}'
            stmts.append(f'{vu} = ta.highest(high, {length})')
            stmts.append(f'{vl} = ta.lowest(low, {length})')
            stmts.append(f'{vm} = ({vu} + {vl}) * 0.5')
            mapping = {'upper': vu, 'lower': vl, 'mid': vm}
            out_key = output or 'upper'
            if out_key not in mapping:
                raise CompilationError(f"Unknown donchian output '{out_key}'")
            return mapping[out_key]

        if name == 'supertrend':
            factor = self._emit_arg(args, 'factor', '3.0', stmts)
            atr_len = self._emit_arg(args, 'atr_length', '10', stmts)
            tid = self._next_id()
            vv, vd = f'_st_val_{tid}', f'_st_dir_{tid}'
            stmts.append(f'{vv}, {vd} = ta.supertrend({factor}, {atr_len})')
            out_key = output or 'value'
            if out_key == 'value':
                return vv
            if out_key == 'direction':
                return vd
            raise CompilationError(f"Unknown supertrend output '{out_key}'")

        if name == 'adx':
            length = self._emit_arg(args, 'length', '14', stmts)
            tid = self._next_id()
            vp, vm, va = f'_di_plus_{tid}', f'_di_minus_{tid}', f'_adx_{tid}'
            stmts.append(f'{vp}, {vm}, {va} = ta.dmi({length}, {length})')
            mapping = {'adx': va, 'plus_di': vp, 'minus_di': vm}
            out_key = output or 'adx'
            if out_key not in mapping:
                raise CompilationError(f"Unknown adx output '{out_key}'")
            return mapping[out_key]

        if name == 'vwap':
            src = self._emit_arg(args, 'source', 'hlc3', stmts)
            return f"ta.vwap({src}, timeframe.change('D'))"

        if name == 'obv':
            return 'ta.obv'

        if name == 'rel_vol':
            length = self._emit_arg(args, 'length', '20', stmts)
            return f'(volume / ta.sma(volume, {length}))'

        if name == 'highest':
            src = self._emit_arg(args, 'source', 'high', stmts)
            length = self._emit_arg(args, 'length', '20', stmts)
            return f'ta.highest({src}, {length})'

        if name == 'lowest':
            src = self._emit_arg(args, 'source', 'low', stmts)
            length = self._emit_arg(args, 'length', '20', stmts)
            return f'ta.lowest({src}, {length})'

        if name == 'change':
            src = self._emit_arg(args, 'source', 'close', stmts)
            length = self._emit_arg(args, 'length', '1', stmts)
            return f'ta.change({src}, {length})'

        if name == 'shift':
            src = self._emit_arg(args, 'source', None, stmts)
            periods = self._emit_arg(args, 'periods', '1', stmts)
            if src in _BUILTIN_PRICE_SERIES:
                return f'{src}[{periods}]'
            tid = self._next_id()
            sv = f'_shift_src_{tid}'
            stmts.append(f'{sv}: Series[float] = {src}')
            return f'{sv}[{periods}]'

        if name in {'crossover', 'crossunder'}:
            a = self._emit_arg(args, 'a', None, stmts)
            b = self._emit_arg(args, 'b', None, stmts)
            return f'ta.{name}({a}, {b})'

        if name in {'rising', 'falling'}:
            src = self._emit_arg(args, 'source', None, stmts)
            length = self._emit_arg(args, 'length', '2', stmts)
            return f'ta.{name}({src}, {length})'

        if name == 'barssince':
            cond = self._emit_arg(args, 'cond', None, stmts)
            return f'ta.barssince(bool(nz({cond}, False)))'

        if name == 'valuewhen':
            cond = self._emit_arg(args, 'cond', None, stmts)
            src = self._emit_arg(args, 'source', None, stmts)
            occ = self._emit_arg(args, 'occurrence', '0', stmts)
            return f'ta.valuewhen(bool(nz({cond}, False)), {src}, {occ})'

        if name == 'zscore':
            src = self._emit_arg(args, 'source', 'close', stmts)
            length = self._emit_arg(args, 'length', '20', stmts)
            tid = self._next_id()
            v_src, v_mean, v_std, v_z = (
                f'_zs_src_{tid}',
                f'_zs_mean_{tid}',
                f'_zs_std_{tid}',
                f'_zs_{tid}',
            )
            stmts.append(f'{v_src} = {src}')
            stmts.append(f'{v_mean} = ta.sma({v_src}, {length})')
            stmts.append(f'{v_std} = ta.stdev({v_src}, {length})')
            stmts.append(
                f'{v_z} = ({v_src} - {v_mean}) / {v_std} '
                f'if (not na({v_std}) and {v_std} != 0.0) else 0.0'
            )
            return v_z

        if name == 'percentile_rank':
            src = self._emit_arg(args, 'source', 'close', stmts)
            length = self._emit_arg(args, 'length', '20', stmts)
            return f'ta.percentrank({src}, {length})'

        if name == 'linreg':
            src = self._emit_arg(args, 'source', 'close', stmts)
            length = self._emit_arg(args, 'length', '20', stmts)
            offset = self._emit_arg(args, 'offset', '0', stmts)
            return f'ta.linreg({src}, {length}, {offset})'

        if name == 'session_open':
            src = self._emit_arg(args, 'source', 'open', stmts)
            tid = self._next_id()
            v_so = f'_so_{tid}'
            v_src = f'_so_src_{tid}'
            stmts.append(f'{v_so}: Persistent[float] = na')
            stmts.append(f'{v_src} = {src}')
            stmts.append("if barstate.isfirst or bool(nz(timeframe.change('D'), False)):")
            stmts.append(f'    {v_so} = {v_src}')
            return v_so

        if name == 'session_high':
            src = self._emit_arg(args, 'source', 'high', stmts)
            tid = self._next_id()
            v_sh = f'_sh_{tid}'
            v_src = f'_sh_src_{tid}'
            stmts.append(f'{v_sh}: Persistent[float] = na')
            stmts.append(f'{v_src} = {src}')
            stmts.append("if barstate.isfirst or bool(nz(timeframe.change('D'), False)):")
            stmts.append(f'    {v_sh} = {v_src}')
            stmts.append(f'elif na({v_sh}):')
            stmts.append(f'    {v_sh} = {v_src}')
            stmts.append(f'elif not na({v_src}):')
            stmts.append(f'    {v_sh} = math.max({v_sh}, {v_src})')
            return v_sh

        if name == 'session_low':
            src = self._emit_arg(args, 'source', 'low', stmts)
            tid = self._next_id()
            v_sl = f'_sl_{tid}'
            v_src = f'_sl_src_{tid}'
            stmts.append(f'{v_sl}: Persistent[float] = na')
            stmts.append(f'{v_src} = {src}')
            stmts.append("if barstate.isfirst or bool(nz(timeframe.change('D'), False)):")
            stmts.append(f'    {v_sl} = {v_src}')
            stmts.append(f'elif na({v_sl}):')
            stmts.append(f'    {v_sl} = {v_src}')
            stmts.append(f'elif not na({v_src}):')
            stmts.append(f'    {v_sl} = math.min({v_sl}, {v_src})')
            return v_sl

        if name == 'session_cumsum':
            src = self._emit_arg(args, 'source', None, stmts)
            tid = self._next_id()
            v_sc = f'_sc_{tid}'
            v_src = f'_sc_src_{tid}'
            stmts.append(f'{v_sc}: Persistent[float] = 0.0')
            stmts.append(f'{v_src} = nz({src}, 0.0)')
            stmts.append(
                f'{v_sc} = {v_src} if (barstate.isfirst or '
                f"bool(nz(timeframe.change('D'), False))) else ({v_sc} + {v_src})"
            )
            return v_sc

        if name == 'opening_range':
            minutes = self._emit_arg(args, 'minutes', '15', stmts)
            out_key = output or 'high'
            if out_key not in {'high', 'low', 'mid', 'width', 'ready'}:
                raise CompilationError(f"Unknown opening_range output '{out_key}'")
            if minutes in self.or_cache:
                return self.or_cache[minutes][out_key]
            tid = self._next_id()
            v_hi = f'_or_hi_{tid}'
            v_lo = f'_or_lo_{tid}'
            v_has = f'_or_has_{tid}'
            v_min = f'_or_min_{tid}'
            v_mid = f'_or_mid_{tid}'
            v_wid = f'_or_wid_{tid}'
            v_rdy = f'_or_rdy_{tid}'
            stmts.append(f'{v_hi}: Persistent[float] = na')
            stmts.append(f'{v_lo}: Persistent[float] = na')
            stmts.append(f'{v_has}: Persistent[bool] = False')
            stmts.append(f'{v_min} = ((hour - 9) * 60 + (minute - 30))')
            stmts.append("if barstate.isfirst or bool(nz(timeframe.change('D'), False)):")
            stmts.append(f'    {v_hi} = na')
            stmts.append(f'    {v_lo} = na')
            stmts.append(f'    {v_has} = False')
            stmts.append(f'if {v_min} >= 0 and {v_min} < {minutes}:')
            stmts.append(f'    if not {v_has}:')
            stmts.append(f'        {v_hi} = high')
            stmts.append(f'        {v_lo} = low')
            stmts.append(f'        {v_has} = True')
            stmts.append('    else:')
            stmts.append('        if not na(high):')
            stmts.append(f'            {v_hi} = high if na({v_hi}) else math.max({v_hi}, high)')
            stmts.append('        if not na(low):')
            stmts.append(f'            {v_lo} = low if na({v_lo}) else math.min({v_lo}, low)')
            stmts.append(f'{v_mid} = ({v_hi} + {v_lo}) * 0.5')
            stmts.append(f'{v_wid} = {v_hi} - {v_lo}')
            stmts.append(f'{v_rdy} = 1.0 if ({v_min} >= {minutes} and {v_has}) else 0.0')
            mapping = {'high': v_hi, 'low': v_lo, 'mid': v_mid, 'width': v_wid, 'ready': v_rdy}
            self.or_cache[minutes] = mapping
            return mapping[out_key]

        if name == 'tod_avg':
            src = self._emit_arg(args, 'source', None, stmts)
            days = self._emit_arg(args, 'days', '14', stmts)
            tid = self._next_id()
            v_buf = f'_tod_buf_{tid}'
            v_min = f'_tod_min_{tid}'
            v_src = f'_tod_src_{tid}'
            v_arr = f'_tod_arr_{tid}'
            v_out = f'_tod_out_{tid}'
            v_val = f'_tod_val_{tid}'
            stmts.append(f'{v_buf}: Persistent[dict] = {{}}')
            stmts.append(f'{v_min} = int(round(((hour - 9) * 60 + (minute - 30))))')
            stmts.append(f'{v_src} = {src}')
            stmts.append(f'{v_arr} = {v_buf}.get({v_min})')
            stmts.append(f'if {v_arr} is None:')
            stmts.append(f'    {v_arr} = []')
            stmts.append(f'    {v_buf}[{v_min}] = {v_arr}')
            stmts.append(
                f'{v_out} = (sum({v_arr}) / len({v_arr})) if len({v_arr}) >= {days} else na'
            )
            stmts.append(f'if not na({v_src}):')
            stmts.append(f'    {v_val} = float({v_src})')
            stmts.append(f'    if ({v_val} - {v_val}) == 0.0:')
            stmts.append(f'        {v_arr}.append({v_val})')
            stmts.append(f'        if len({v_arr}) > {days}:')
            stmts.append(f'            {v_arr}.pop(0)')
            return v_out

        raise CompilationError(f"Unsupported indicator '{name}' for PyneCore compilation")


def _emit_pyne_input(var_name: str, param_name: str, spec: ParamSpec) -> str:
    if spec.type == 'bool':
        return f'{var_name}=input.bool({bool(spec.default)!r}, {param_name!r})'
    fn = 'input.int' if spec.type == 'int' else 'input.float'
    kwargs: list[str] = []
    if spec.min is not None:
        min_v = int(spec.min) if spec.type == 'int' else float(spec.min)
        kwargs.append(f'minval={min_v!r}')
    if spec.max is not None:
        max_v = int(spec.max) if spec.type == 'int' else float(spec.max)
        kwargs.append(f'maxval={max_v!r}')
    if spec.step is not None:
        step_v = int(spec.step) if spec.type == 'int' else float(spec.step)
        kwargs.append(f'step={step_v!r}')
    extra = f', {", ".join(kwargs)}' if kwargs else ''
    return f'{var_name}={fn}({spec.default!r}, {param_name!r}{extra})'


def _pyne_commission_and_slippage(
    costs: CostConfig, *, median_price: float | None = None
) -> list[str]:
    args: list[str] = []
    if costs.commission_per_share > 0.0:
        args.append('commission_type=strategy.commission.cash_per_contract')
        args.append(f'commission_value={costs.commission_per_share!r}')
    elif costs.commission_bps > 0.0:
        args.append('commission_type=strategy.commission.percent')
        args.append(f'commission_value={costs.commission_bps / 100.0!r}')
    else:
        args.append('commission_type=strategy.commission.percent')
        args.append('commission_value=0.0')

    if costs.slippage_bps > 0.0 and median_price is not None and median_price > 0.0:
        ticks = int(round(median_price * (costs.slippage_bps / 10_000.0) / 0.01))
    else:
        ticks = 0
    args.append(f'slippage={max(0, ticks)}')
    return args


def _emit_pyne_session_lines(session: SessionConfig, is_intraday: bool) -> list[str]:
    lines: list[str] = []
    tz = repr(session.timezone)
    if session.rth_only and is_intraday:
        rth_range = f'{_hhmm_to_pine(session.rth_start)}-{_hhmm_to_pine(session.rth_end)}'
        lines.append(f'in_rth = not na(time(timeframe.period, {rth_range!r}, {tz}))')
    else:
        lines.append('in_rth = True')

    if is_intraday and (session.entry_start or session.entry_end):
        start_s = _hhmm_to_pine(session.entry_start or session.rth_start)
        end_s = _hhmm_to_pine(session.entry_end or session.rth_end)
        lines.append(
            f'in_entry_window = in_rth and '
            f'not na(time(timeframe.period, {f"{start_s}-{end_s}"!r}, {tz}))'
        )
    else:
        lines.append('in_entry_window = in_rth')

    if session.flatten_eod and is_intraday:
        cutoff = _hhmm_to_minutes(session.rth_end) - session.flatten_minutes_before_close
        lines.append('_et_mins = hour * 60 + minute')
        lines.append(f'is_eod_flatten = _et_mins >= {cutoff}')
    else:
        lines.append('is_eod_flatten = False')
    return lines


def _pyne_risk_has_controls(risk: RiskConfig) -> bool:
    return any(
        v is not None
        for v in (
            risk.stop_loss_pct,
            risk.take_profit_pct,
            risk.trailing_stop_pct,
            risk.stop_loss_atr_mult,
            risk.take_profit_atr_mult,
            risk.trailing_stop_atr_mult,
        )
    )


def _pyne_risk_uses_atr(risk: RiskConfig) -> bool:
    return any(
        v is not None
        for v in (
            risk.stop_loss_atr_mult,
            risk.take_profit_atr_mult,
            risk.trailing_stop_atr_mult,
        )
    )


def _emit_pyne_entry_bracket_args(risk: RiskConfig, *, is_long: bool) -> list[str]:
    label = "'Long Exit'" if is_long else "'Short Exit'"
    entry_id = "'Long'" if is_long else "'Short'"
    args = [label, f'from_entry={entry_id}']
    if risk.stop_loss_pct is not None:
        args.append(f'loss=math.round((close * {risk.stop_loss_pct!r}) / syminfo.mintick)')
    elif risk.stop_loss_atr_mult is not None:
        args.append(f'loss=math.round((_risk_atr * {risk.stop_loss_atr_mult!r}) / syminfo.mintick)')
    if risk.take_profit_pct is not None:
        args.append(f'profit=math.round((close * {risk.take_profit_pct!r}) / syminfo.mintick)')
    elif risk.take_profit_atr_mult is not None:
        args.append(
            f'profit=math.round((_risk_atr * {risk.take_profit_atr_mult!r}) / syminfo.mintick)'
        )
    if risk.trailing_stop_pct is not None:
        args.append('trail_points=0.0')
        args.append(
            f'trail_offset=math.round((close * {risk.trailing_stop_pct!r}) / syminfo.mintick)'
        )
    elif risk.trailing_stop_atr_mult is not None:
        args.append('trail_points=0.0')
        args.append(
            f'trail_offset=math.round((_risk_atr * {risk.trailing_stop_atr_mult!r}) '
            f'/ syminfo.mintick)'
        )
    args.extend(
        [
            "comment_profit='take_profit'",
            "comment_loss='stop_loss'",
            "comment_trailing='trailing_stop'",
        ]
    )
    return args


def _emit_pyne_risk_lines(risk: RiskConfig, *, emit_atr_decl: bool = True) -> list[str]:
    if not _pyne_risk_has_controls(risk):
        return []

    lines: list[str] = []
    if _pyne_risk_uses_atr(risk):
        if emit_atr_decl:
            lines.append(f'_risk_atr: Series[float] = ta.atr({risk.atr_length})')
        lines.append('_pos_series: Series[float] = strategy.position_size')
        lines.append('_entry_atr: Persistent[float] = 0.0')
        lines.append('if _pos_series != _pos_series[1] and _pos_series != 0:')
        lines.append('    _entry_atr = nz(_risk_atr[1], nz(_risk_atr, 0.0))')

    def _build_exit_args(is_long: bool) -> list[str]:
        label = "'Long Exit'" if is_long else "'Short Exit'"
        entry_id = "'Long'" if is_long else "'Short'"
        args = [label, f'from_entry={entry_id}']
        if risk.stop_loss_pct is not None:
            mult = 1.0 - risk.stop_loss_pct if is_long else 1.0 + risk.stop_loss_pct
            args.append(f'stop=strategy.position_avg_price * {mult!r}')
        elif risk.stop_loss_atr_mult is not None:
            op = '-' if is_long else '+'
            args.append(
                f'stop=strategy.position_avg_price {op} _entry_atr * {risk.stop_loss_atr_mult!r}'
            )
        if risk.take_profit_pct is not None:
            mult = 1.0 + risk.take_profit_pct if is_long else 1.0 - risk.take_profit_pct
            args.append(f'limit=strategy.position_avg_price * {mult!r}')
        elif risk.take_profit_atr_mult is not None:
            op = '+' if is_long else '-'
            args.append(
                f'limit=strategy.position_avg_price {op} _entry_atr * {risk.take_profit_atr_mult!r}'
            )
        if risk.trailing_stop_pct is not None:
            args.append('trail_points=0.0')
            args.append(
                f'trail_offset=math.round((strategy.position_avg_price * '
                f'{risk.trailing_stop_pct!r}) / syminfo.mintick)'
            )
        elif risk.trailing_stop_atr_mult is not None:
            args.append('trail_points=0.0')
            args.append(
                f'trail_offset=math.round((_entry_atr * {risk.trailing_stop_atr_mult!r}) '
                f'/ syminfo.mintick)'
            )
        args.extend(
            [
                "comment_profit='take_profit'",
                "comment_loss='stop_loss'",
                "comment_trailing='trailing_stop'",
            ]
        )
        return args

    lines.append('if strategy.position_size > 0:')
    lines.append(f'    strategy.exit({", ".join(_build_exit_args(True))})')
    if risk.allow_short:
        lines.append('if strategy.position_size < 0:')
        lines.append(f'    strategy.exit({", ".join(_build_exit_args(False))})')
    return lines


_PYNE_IMPORTS = '''"""@pyne"""
from pynecore import Persistent, Series
from pynecore.lib import (
    bar_index,
    barmerge,
    barstate,
    close,
    high,
    hl2,
    hlc3,
    hour,
    input,
    low,
    math,
    minute,
    na,
    nz,
    ohlc4,
    open,
    plot,
    request,
    script,
    strategy,
    syminfo,
    ta,
    time,
    timeframe,
    volume,
)'''


class PyneCoreCompiler:
    """Compile QuantEval IndicatorSpec / StrategySpec into runnable @pyne Python scripts."""

    def __init__(self, registry: ComponentRegistry | None = None) -> None:
        self._registry = registry if registry is not None else DEFAULT_REGISTRY

    def _collect_indicators_from_exprs(
        self,
        root_exprs: list[Expr],
        embedded: dict[str, IndicatorSpec] | None = None,
        *,
        root_name: str | None = None,
    ) -> dict[str, IndicatorSpec]:
        local_embedded = embedded or {}
        collected: dict[str, IndicatorSpec] = {}
        visiting: list[str] = [root_name] if root_name is not None else []
        visited: set[str] = set()

        def _resolve(ind_name: str) -> IndicatorSpec | None:
            if ind_name in local_embedded:
                return local_embedded[ind_name]
            if self._registry is not None and self._registry.has_indicator(ind_name):
                return self._registry.get_indicator(ind_name)
            return None

        def _visit_indicator(ind_name: str, ind_spec: IndicatorSpec) -> None:
            if ind_name in visiting:
                cycle_start = visiting.index(ind_name)
                chain = ' -> '.join([*visiting[cycle_start:], ind_name])
                raise CompilationError(f'Circular indicator reference detected: {chain}')
            if ind_name in visited:
                return
            visiting.append(ind_name)
            _visit_exprs([*ind_spec.lets.values(), *ind_spec.outputs.values()])
            visiting.pop()
            visited.add(ind_name)
            collected[ind_name] = ind_spec

        def _visit_exprs(exprs: list[Expr]) -> None:
            for expr in exprs:
                for node in walk_expr(expr):
                    if isinstance(node, IndicatorCallExpr):
                        ind_name = node.name
                        if ind_name in visiting:
                            cycle_start = visiting.index(ind_name)
                            chain = ' -> '.join([*visiting[cycle_start:], ind_name])
                            raise CompilationError(
                                f'Circular indicator reference detected: {chain}'
                            )
                        dep = _resolve(ind_name)
                        if dep is not None:
                            _visit_indicator(ind_name, dep)

        _visit_exprs(root_exprs)
        for ind_name, ind_spec in local_embedded.items():
            if ind_name not in visited:
                _visit_indicator(ind_name, ind_spec)
        return collected

    def _collect_indicators(self, spec: StrategySpec) -> dict[str, IndicatorSpec]:
        roots = [
            *spec.lets.values(),
            *[
                e
                for e in (
                    spec.long_entry,
                    spec.long_exit,
                    spec.short_entry,
                    spec.short_exit,
                    *spec.plots.values(),
                )
                if e is not None
            ],
        ]
        return self._collect_indicators_from_exprs(roots, spec.indicators)

    @staticmethod
    def _validate_mtf_timeframes(
        indicators: dict[str, IndicatorSpec], base_timeframe: Timeframe
    ) -> None:
        for ind_name, ind_spec in indicators.items():
            for expr in (*ind_spec.lets.values(), *ind_spec.outputs.values()):
                for node in walk_expr(expr):
                    if (
                        isinstance(node, MTFExpr)
                        and node.timeframe.minutes <= base_timeframe.minutes
                    ):
                        raise DSLError(
                            f"Indicator '{ind_name}' MTF timeframe '{node.timeframe.value}' "
                            f'must be strictly higher than base timeframe '
                            f"'{base_timeframe.value}'"
                        )

    def _compile_embedded_indicators(
        self,
        indicators: dict[str, IndicatorSpec],
        helper_defs: list[str],
        counter: list[int],
        timezone: str,
    ) -> tuple[dict[str, tuple[str, list[str], list[str]]], set[str]]:
        fn_map: dict[str, tuple[str, list[str], list[str]]] = {}
        inline_indicators: set[str] = set()
        for ind_name, ind_spec in indicators.items():
            if _indicator_needs_inline_expansion(ind_name, indicators):
                inline_indicators.add(ind_name)
                continue
            fn_name = f'_ind_{_sanitize_ident(ind_name, "fn_")}'
            param_order = list(ind_spec.params.keys())
            param_map = {p: _sanitize_ident(p, 'p_') for p in param_order}
            let_map: dict[str, str] = {}
            stmts: list[str] = []
            emitter = _PyneExprEmitter(
                param_map=param_map,
                let_map=let_map,
                let_exprs=ind_spec.lets,
                embedded_indicators=indicators,
                indicator_fn_map=fn_map,
                helper_defs=helper_defs,
                counter=counter,
                timezone=timezone,
            )
            for l_name, l_expr in ind_spec.lets.items():
                l_var = _sanitize_ident(l_name, 'l_')
                val = emitter.emit(l_expr, stmts)
                stmts.append(f'{l_var} = {val}')
                let_map[l_name] = l_var

            out_names = list(ind_spec.outputs.keys())
            out_vars: list[str] = []
            for o_name, o_expr in ind_spec.outputs.items():
                o_var = _sanitize_ident(o_name, 'o_')
                val = emitter.emit(o_expr, stmts)
                stmts.append(f'{o_var} = {val}')
                out_vars.append(o_var)

            sig = ', '.join(param_map[p] for p in param_order)
            fn_lines = [f'def {fn_name}({sig}):']
            for s in stmts:
                fn_lines.append(f'    {s}')
            ret_expr = out_vars[0] if len(out_vars) == 1 else f'({", ".join(out_vars)})'
            fn_lines.append(f'    return {ret_expr}')
            helper_defs.append('\n'.join(fn_lines))
            fn_map[ind_name] = (fn_name, param_order, out_names)
        return fn_map, inline_indicators

    def compile_indicator(self, spec: IndicatorSpec) -> str:
        """Compile an IndicatorSpec into a runnable ``@pyne`` indicator script."""
        if spec.escape_hatch is not None and spec.escape_hatch.pyne_code:
            return spec.escape_hatch.pyne_code
        if spec.escape_hatch is not None and not spec.outputs:
            raise CompilationError(
                f"IndicatorSpec '{spec.name}' uses an escape_hatch without pyne_code"
            )

        counter = [0]
        helper_defs: list[str] = []
        active_indicators = self._collect_indicators_from_exprs(
            [*spec.lets.values(), *spec.outputs.values()],
            root_name=spec.name,
        )
        fn_map, inline_indicators = self._compile_embedded_indicators(
            active_indicators, helper_defs, counter, 'America/New_York'
        )
        param_map = {k: _sanitize_ident(k, 'p_') for k in spec.params}
        let_map: dict[str, str] = {}
        body_stmts: list[str] = []
        emitter = _PyneExprEmitter(
            param_map=param_map,
            let_map=let_map,
            let_exprs=spec.lets,
            embedded_indicators=active_indicators,
            indicator_fn_map=fn_map,
            helper_defs=helper_defs,
            counter=counter,
            inline_indicators=inline_indicators,
        )

        for l_name, l_expr in spec.lets.items():
            l_var = _sanitize_ident(l_name, 'l_')
            val = emitter.emit(l_expr, body_stmts)
            body_stmts.append(f'{l_var} = {val}')
            let_map[l_name] = l_var

        output_vars: list[tuple[str, str]] = []
        for o_name, o_expr in spec.outputs.items():
            o_var = _sanitize_ident(o_name, 'out_')
            val = emitter.emit(o_expr, body_stmts)
            body_stmts.append(f'{o_var} = {val}')
            output_vars.append((o_name, o_var))

        lines: list[str] = [_PYNE_IMPORTS, '']
        if helper_defs:
            lines.extend(helper_defs)
            lines.append('')
        lines.append(f'@script.indicator({spec.name!r}, overlay={spec.overlay!r})')
        if spec.params:
            lines.append('def main(')
            for p_name, p_spec in spec.params.items():
                lines.append(f'    {_emit_pyne_input(param_map[p_name], p_name, p_spec)},')
            lines.append('):')
        else:
            lines.append('def main():')
        for s in body_stmts:
            lines.append(f'    {s}')
        for o_name, o_var in output_vars:
            lines.append(f'    plot({o_var}, {o_name!r})')
        return '\n'.join(lines) + '\n'

    def compile_strategy(
        self,
        spec: StrategySpec,
        *,
        mode: str = 'strategy',
        execution: ExecutionConfig | None = None,
        median_price: float | None = None,
    ) -> str:
        """Compile a StrategySpec into a runnable ``@pyne`` strategy script."""
        if mode != 'strategy':
            raise CompilationError(f"PyneCoreCompiler only supports mode='strategy', got '{mode}'")

        if spec.escape_hatch is not None and spec.escape_hatch.kind == 'pynecore':
            if spec.escape_hatch.pyne_code:
                return spec.escape_hatch.pyne_code
            raise CompilationError(
                f"StrategySpec '{spec.name}' uses pyne_path; load from disk in PyneCoreBackend"
            )
        if spec.escape_hatch is not None and spec.long_entry is None and spec.short_entry is None:
            raise CompilationError(
                f"StrategySpec '{spec.name}' uses an unsupported escape_hatch kind "
                f"'{spec.escape_hatch.kind}' for PyneCore compilation"
            )

        exec_cfg = execution or ExecutionConfig(
            costs=spec.costs, session=spec.session, risk=spec.risk
        )
        costs = exec_cfg.costs
        session = exec_cfg.session
        risk = exec_cfg.risk

        counter = [0]
        helper_defs: list[str] = []
        active_indicators = self._collect_indicators(spec)
        self._validate_mtf_timeframes(active_indicators, spec.timeframe)
        fn_map, inline_indicators = self._compile_embedded_indicators(
            active_indicators, helper_defs, counter, session.timezone
        )

        # Keep parameter names exact in main(...) so ScriptRunner(inputs=params) binds directly
        param_map = {k: k for k in spec.params}
        for k in spec.params:
            if not k.isidentifier() or k in _PYNE_RESERVED:
                param_map[k] = _sanitize_ident(k, 'p_')

        let_map: dict[str, str] = {}
        body_stmts: list[str] = []
        emitter = _PyneExprEmitter(
            param_map=param_map,
            let_map=let_map,
            let_exprs=spec.lets,
            embedded_indicators=active_indicators,
            indicator_fn_map=fn_map,
            helper_defs=helper_defs,
            counter=counter,
            inline_indicators=inline_indicators,
            timezone=session.timezone,
            base_timeframe=spec.timeframe,
            rth_end=session.rth_end,
        )

        for l_name, l_expr in spec.lets.items():
            l_var = _sanitize_ident(l_name, 'l_')
            val = emitter.emit(l_expr, body_stmts)
            body_stmts.append(f'{l_var} = {val}')
            let_map[l_name] = l_var

        raw_long_entry = (
            emitter.emit(spec.long_entry, body_stmts) if spec.long_entry is not None else 'False'
        )
        raw_long_exit = (
            emitter.emit(spec.long_exit, body_stmts) if spec.long_exit is not None else 'False'
        )
        raw_short_entry = (
            emitter.emit(spec.short_entry, body_stmts)
            if (spec.short_entry is not None and risk.allow_short)
            else 'False'
        )
        raw_short_exit = (
            emitter.emit(spec.short_exit, body_stmts) if spec.short_exit is not None else 'False'
        )

        plot_vars: list[tuple[str, str]] = []
        for p_title, p_expr in spec.plots.items():
            p_val = emitter.emit(p_expr, body_stmts)
            plot_vars.append((p_title, p_val))

        qty_pct = risk.position_size_pct * 100.0
        decorator_args = [
            repr(spec.name),
            'overlay=True',
            f'initial_capital={exec_cfg.initial_capital!r}',
            'default_qty_type=strategy.percent_of_equity',
            f'default_qty_value={qty_pct!r}',
            *_pyne_commission_and_slippage(costs, median_price=median_price),
            'margin_long=0',
            'margin_short=0',
            f'process_orders_on_close={exec_cfg.process_orders_on_close!r}',
        ]

        lines: list[str] = [_PYNE_IMPORTS, '']
        if helper_defs:
            lines.extend(helper_defs)
            lines.append('')
        lines.append('@script.strategy(')
        for arg in decorator_args:
            lines.append(f'    {arg},')
        lines.append(')')
        if spec.params:
            lines.append('def main(')
            for p_name, p_spec in spec.params.items():
                lines.append(f'    {_emit_pyne_input(param_map[p_name], p_name, p_spec)},')
            lines.append('):')
        else:
            lines.append('def main():')

        for s in body_stmts:
            lines.append(f'    {s}')
        for s in _emit_pyne_session_lines(session, spec.timeframe.is_intraday):
            lines.append(f'    {s}')

        lines.append(
            f'    long_entry_cond = bool(nz({raw_long_entry}, False)) '
            f'and in_entry_window and (not is_eod_flatten)'
        )
        lines.append(f'    long_exit_cond = bool(nz({raw_long_exit}, False)) and in_rth')
        lines.append(
            f'    short_entry_cond = bool(nz({raw_short_entry}, False)) '
            f'and in_entry_window and (not is_eod_flatten)'
        )
        lines.append(f'    short_exit_cond = bool(nz({raw_short_exit}, False)) and in_rth')

        has_risk = _pyne_risk_has_controls(risk)
        if _pyne_risk_uses_atr(risk):
            lines.append(f'    _risk_atr: Series[float] = ta.atr({risk.atr_length})')
        long_guard = (
            'long_entry_cond'
            if risk.reverse_on_opposite
            else 'long_entry_cond and strategy.position_size == 0'
        )
        short_guard = (
            'short_entry_cond'
            if risk.reverse_on_opposite
            else 'short_entry_cond and strategy.position_size == 0'
        )
        if spec.long_entry is not None:
            lines.append(f'    if {long_guard}:')
            lines.append("        strategy.entry('Long', strategy.long)")
            if has_risk:
                b_args = ', '.join(_emit_pyne_entry_bracket_args(risk, is_long=True))
                lines.append('        if strategy.position_size <= 0:')
                lines.append(f'            strategy.exit({b_args})')
        if spec.long_exit is not None:
            lines.append('    if long_exit_cond and strategy.position_size > 0:')
            lines.append("        strategy.close('Long', comment='signal')")
        if spec.short_entry is not None and risk.allow_short:
            lines.append(f'    if {short_guard}:')
            lines.append("        strategy.entry('Short', strategy.short)")
            if has_risk:
                b_args = ', '.join(_emit_pyne_entry_bracket_args(risk, is_long=False))
                lines.append('        if strategy.position_size >= 0:')
                lines.append(f'            strategy.exit({b_args})')
        if spec.short_exit is not None and risk.allow_short:
            lines.append('    if short_exit_cond and strategy.position_size < 0:')
            lines.append("        strategy.close('Short', comment='signal')")

        for r_line in _emit_pyne_risk_lines(risk, emit_atr_decl=False):
            lines.append(f'    {r_line}')

        if session.flatten_eod and spec.timeframe.is_intraday:
            lines.append('    if is_eod_flatten and strategy.position_size != 0:')
            lines.append("        strategy.close_all(comment='eod_flatten')")

        for p_title, p_val in plot_vars:
            lines.append(f'    plot({p_val}, {p_title!r})')

        return '\n'.join(lines) + '\n'
