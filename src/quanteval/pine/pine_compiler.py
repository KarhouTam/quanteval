"""Deterministic DSL-to-TradingView Pine Script v6 compiler."""

from __future__ import annotations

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
from quanteval.types import CostConfig, RiskConfig, SessionConfig, Timeframe

_PINE_RESERVED: frozenset[str] = frozenset(
    {
        'open',
        'high',
        'low',
        'close',
        'volume',
        'hl2',
        'hlc3',
        'ohlc4',
        'hlcc4',
        'bar_index',
        'time',
        'hour',
        'minute',
        'second',
        'year',
        'month',
        'dayofweek',
        'na',
        'nz',
        'ta',
        'math',
        'str',
        'strategy',
        'indicator',
        'library',
        'input',
        'plot',
        'plotshape',
        'alert',
        'alertcondition',
        'request',
        'syminfo',
        'timeframe',
        'barmerge',
        'barstate',
        'color',
        'shape',
        'location',
        'size',
        'true',
        'false',
        'and',
        'or',
        'not',
        'if',
        'else',
        'for',
        'while',
        'var',
        'varip',
        'int',
        'float',
        'bool',
        'string',
        'series',
        'simple',
        'const',
        'in_rth',
        'in_entry_window',
        'is_eod_flatten',
        'long_entry_cond',
        'long_exit_cond',
        'short_entry_cond',
        'short_exit_cond',
    }
)

_PINE_VERSION_RE = re.compile(r'^\s*//@version=(\d+)\s*$')
_SIMPLE_PINE_ATOM_RE = re.compile(r'^(?:[A-Za-z_][A-Za-z0-9_]*|-?\d+(?:\.\d+)?|true|false)$')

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
    if cleaned in _PINE_RESERVED:
        cleaned = f'{prefix}{cleaned}'
    return cleaned


def _pine_str(text: str) -> str:
    escaped = text.replace('\\', '\\\\').replace('"', '\\"')
    return f'"{escaped}"'


def _pine_bool(value: bool) -> str:
    return 'true' if value else 'false'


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


def _emit_escape_hatch_pine(pine_code: str) -> str:
    """Validate/normalize custom escape-hatch Pine v6 source."""
    text = pine_code.strip()
    if not text:
        raise CompilationError('Escape-hatch pine_code is empty')
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        match = _PINE_VERSION_RE.match(stripped)
        if match:
            ver = int(match.group(1))
            if ver != 6:
                raise CompilationError(
                    f'Escape-hatch pine_code declares //@version={ver}, expected //@version=6'
                )
            return text + '\n'
        if not stripped.startswith('//'):
            break
    return f'//@version=6\n{text}\n'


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


class _PineExprEmitter:
    """Recursive AST-to-Pine-v6 expression emitter with statement hoisting."""

    def __init__(
        self,
        *,
        param_map: dict[str, str],
        let_map: dict[str, str],
        let_exprs: dict[str, Expr],
        embedded_indicators: dict[str, IndicatorSpec],
        indicator_fn_map: dict[str, tuple[str, list[str], list[str]]],
        registry: ComponentRegistry | None,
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
        self.registry = registry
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
            if isinstance(expr.value, bool):
                return _pine_bool(expr.value)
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
                return f'(not ({operand}))'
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
            return f'({left} {expr.op} {right})'

        if isinstance(expr, TernaryExpr):
            cond = self.emit(expr.cond, stmts)
            t_val = self.emit(expr.if_true, stmts)
            f_val = self.emit(expr.if_false, stmts)
            return f'({cond} ? {t_val} : {f_val})'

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
        if isinstance(val, bool):
            return _pine_bool(val)
        if isinstance(val, (int, float)):
            return repr(val)
        if isinstance(val, str):
            return _pine_str(val)
        return self.emit(val, stmts)

    def _emit_series(self, field: str) -> str:
        if field in {'open', 'high', 'low', 'close', 'volume', 'hl2', 'hlc3', 'ohlc4', 'bar_index'}:
            return field
        tz = _pine_str(self.timezone)
        if field == 'session_minute':
            return f'((hour(time, {tz}) - 9) * 60 + (minute(time, {tz}) - 30))'
        if field == 'is_rth':
            return f'(not na(time(timeframe.period, "0930-1600", {tz})))'
        if field == 'is_first_bar':
            return '(barstate.isfirst or timeframe.change("D"))'
        if field == 'is_last_bar':
            if self.base_timeframe is Timeframe.D1:
                return 'true'
            rth_end_mins = _hhmm_to_minutes(self.rth_end)
            bar_mins_expr = f'(hour(time, {tz}) * 60 + minute(time, {tz}))'
            if self.base_timeframe is not None:
                cutoff = rth_end_mins - self.base_timeframe.minutes
                return f'(({bar_mins_expr} >= {cutoff}) and ({bar_mins_expr} < {rth_end_mins}))'
            return (
                f'(timeframe.isdaily ? true : (({bar_mins_expr} >= '
                f'({rth_end_mins} - int(timeframe.in_seconds() / 60))) '
                f'and ({bar_mins_expr} < {rth_end_mins})))'
            )
        raise CompilationError(f"Unsupported series field '{field}'")

    def _emit_mtf(self, expr: MTFExpr, stmts: list[str]) -> str:
        tf_str = _pine_str(expr.timeframe.pine_timeframe)
        inner_stmts: list[str] = []
        sub_emitter = _PineExprEmitter(
            param_map=self.param_map,
            let_map=self.let_map,
            let_exprs=self.let_exprs,
            embedded_indicators=self.embedded_indicators,
            indicator_fn_map=self.indicator_fn_map,
            registry=self.registry,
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
            wrapped = inner_expr if inner_expr.startswith('(') else f'({inner_expr})'
            sec_expr = f'{wrapped}[1]'
        else:
            fn_id = self._next_id()
            fn_name = f'_mtf_expr_{fn_id}'
            fn_lines = [f'{fn_name}() =>']
            for s in inner_stmts:
                fn_lines.append(f'    {s}')
            fn_lines.append(f'    {inner_expr}')
            self.helper_defs.append('\n'.join(fn_lines))
            sec_expr = f'{fn_name}()[1]'

        tmp_id = self._next_id()
        var_name = f'_mtf_{tmp_id}'
        stmts.append(
            f'{var_name} = request.security('
            f'syminfo.tickerid, {tf_str}, {sec_expr}, '
            f'barmerge.gaps_off, barmerge.lookahead_on)'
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
                default_v = p_spec.default
                val_str = _pine_bool(default_v) if isinstance(default_v, bool) else repr(default_v)
            resolved_pairs.append((p_name, val_str))

        cache_key = (name, tuple(resolved_pairs))
        if cache_key in self.inline_cache:
            return self.inline_cache[cache_key][target_out]

        exp_id = self._next_id()
        prefix = f'_exp_{exp_id}'
        sub_param_map: dict[str, str] = {}
        for p_name, val_str in resolved_pairs:
            if _SIMPLE_PINE_ATOM_RE.fullmatch(val_str):
                sub_param_map[p_name] = val_str
            else:
                p_var = f'{prefix}_p_{_sanitize_ident(p_name, "p_")}'
                stmts.append(f'{p_var} = {val_str}')
                sub_param_map[p_name] = p_var

        sub_let_map: dict[str, str] = {}
        sub_emitter = _PineExprEmitter(
            param_map=sub_param_map,
            let_map=sub_let_map,
            let_exprs=ind_spec.lets,
            embedded_indicators=self.embedded_indicators,
            indicator_fn_map=self.indicator_fn_map,
            registry=self.registry,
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

        # Embedded or registered library IndicatorSpec
        if name in self.indicator_fn_map:
            fn_name, param_order, output_names = self.indicator_fn_map[name]
            ind_spec = self.embedded_indicators[name]
            _validate_indicator_call_args(name, args, ind_spec)
            call_args = []
            for p_name in param_order:
                if p_name in args:
                    call_args.append(self._emit_arg(args, p_name, None, stmts))
                else:
                    default_v = ind_spec.params[p_name].default
                    call_args.append(
                        _pine_bool(default_v) if isinstance(default_v, bool) else repr(default_v)
                    )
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
            stmts.append(f'[{", ".join(out_vars)}] = {call_str}')
            return out_vars[output_names.index(target_out)]

        # Custom indicator with pine_template in registry
        if self.registry is not None and self.registry.has_custom_indicator(name):
            custom = self.registry.get_custom_indicator(name)
            if custom.pine_template:
                rendered_args = {k: self._emit_arg(args, k, None, stmts) for k in args}
                try:
                    return custom.pine_template.format(**rendered_args)
                except KeyError as exc:
                    raise CompilationError(
                        f"Custom indicator '{name}' pine_template missing placeholder {exc}"
                    ) from exc

        # Built-in Pine-canonical ta.* primitives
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
            v_m, v_s, v_h = f'_macd_{tid}', f'_macd_sig_{tid}', f'_macd_hist_{tid}'
            stmts.append(f'[{v_m}, {v_s}, {v_h}] = ta.macd({src}, {fast}, {slow}, {sig})')
            mapping = {'macd': v_m, 'signal': v_s, 'hist': v_h}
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
            return 'ta.tr(true)'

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
            stmts.append(f'[{vb}, {vu}, {vl}] = ta.bb({src}, {length}, {mult})')
            out_key = output or 'upper'
            if out_key == 'basis':
                return vb
            if out_key == 'upper':
                return vu
            if out_key == 'lower':
                return vl
            if out_key == 'width':
                return f'({vb} != 0.0 ? ({vu} - {vl}) / {vb} : na)'
            if out_key == 'pct_b':
                return f'(({vu} - {vl}) != 0.0 ? (({src}) - {vl}) / ({vu} - {vl}) : na)'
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
            stmts.append(f'[{vv}, {vd}] = ta.supertrend({factor}, {atr_len})')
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
            stmts.append(f'[{vp}, {vm}, {va}] = ta.dmi({length}, {length})')
            mapping = {'adx': va, 'plus_di': vp, 'minus_di': vm}
            out_key = output or 'adx'
            if out_key not in mapping:
                raise CompilationError(f"Unknown adx output '{out_key}'")
            return mapping[out_key]

        if name == 'vwap':
            src = self._emit_arg(args, 'source', 'hlc3', stmts)
            return f'ta.vwap({src})'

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
            if re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', src):
                return f'{src}[{periods}]'
            tid = self._next_id()
            sv = f'_shift_src_{tid}'
            stmts.append(f'{sv} = {src}')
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
            return f'ta.barssince({cond})'

        if name == 'valuewhen':
            cond = self._emit_arg(args, 'cond', None, stmts)
            src = self._emit_arg(args, 'source', None, stmts)
            occ = self._emit_arg(args, 'occurrence', '0', stmts)
            return f'ta.valuewhen({cond}, {src}, {occ})'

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
            stmts.append(f'{v_z} = {v_std} != 0.0 ? ({v_src} - {v_mean}) / {v_std} : 0.0')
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
            stmts.append(f'var float {v_so} = na')
            stmts.append(f'{v_src} = {src}')
            stmts.append('if barstate.isfirst or timeframe.change("D")')
            stmts.append(f'    {v_so} := {v_src}')
            return v_so

        if name == 'session_high':
            src = self._emit_arg(args, 'source', 'high', stmts)
            tid = self._next_id()
            v_sh = f'_sh_{tid}'
            v_src = f'_sh_src_{tid}'
            stmts.append(f'var float {v_sh} = na')
            stmts.append(f'{v_src} = {src}')
            stmts.append(
                f'{v_sh} := (barstate.isfirst or timeframe.change("D")) ? {v_src} : '
                f'(na({v_sh}) ? {v_src} : (na({v_src}) ? {v_sh} : math.max({v_sh}, {v_src})))'
            )
            return v_sh

        if name == 'session_low':
            src = self._emit_arg(args, 'source', 'low', stmts)
            tid = self._next_id()
            v_sl = f'_sl_{tid}'
            v_src = f'_sl_src_{tid}'
            stmts.append(f'var float {v_sl} = na')
            stmts.append(f'{v_src} = {src}')
            stmts.append(
                f'{v_sl} := (barstate.isfirst or timeframe.change("D")) ? {v_src} : '
                f'(na({v_sl}) ? {v_src} : (na({v_src}) ? {v_sl} : math.min({v_sl}, {v_src})))'
            )
            return v_sl

        if name == 'session_cumsum':
            src = self._emit_arg(args, 'source', None, stmts)
            tid = self._next_id()
            v_sc = f'_sc_{tid}'
            v_src = f'_sc_src_{tid}'
            stmts.append(f'var float {v_sc} = 0.0')
            stmts.append(f'{v_src} = nz({src}, 0.0)')
            stmts.append(
                f'{v_sc} := (barstate.isfirst or timeframe.change("D")) ? {v_src} : '
                f'({v_sc} + {v_src})'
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
            tz = _pine_str(self.timezone)
            v_hi = f'_or_hi_{tid}'
            v_lo = f'_or_lo_{tid}'
            v_has = f'_or_has_{tid}'
            v_min = f'_or_min_{tid}'
            v_mid = f'_or_mid_{tid}'
            v_wid = f'_or_wid_{tid}'
            v_rdy = f'_or_rdy_{tid}'
            stmts.append(f'var float {v_hi} = na')
            stmts.append(f'var float {v_lo} = na')
            stmts.append(f'var bool {v_has} = false')
            stmts.append(f'{v_min} = ((hour(time, {tz}) - 9) * 60 + (minute(time, {tz}) - 30))')
            stmts.append('if barstate.isfirst or timeframe.change("D")')
            stmts.append(f'    {v_hi} := na')
            stmts.append(f'    {v_lo} := na')
            stmts.append(f'    {v_has} := false')
            stmts.append(f'if {v_min} >= 0 and {v_min} < {minutes}')
            stmts.append(f'    {v_hi} := {v_has} ? math.max({v_hi}, high) : high')
            stmts.append(f'    {v_lo} := {v_has} ? math.min({v_lo}, low) : low')
            stmts.append(f'    {v_has} := true')
            stmts.append(f'{v_mid} = ({v_hi} + {v_lo}) * 0.5')
            stmts.append(f'{v_wid} = {v_hi} - {v_lo}')
            stmts.append(f'{v_rdy} = ({v_min} >= {minutes} and {v_has}) ? 1.0 : 0.0')
            mapping = {'high': v_hi, 'low': v_lo, 'mid': v_mid, 'width': v_wid, 'ready': v_rdy}
            self.or_cache[minutes] = mapping
            return mapping[out_key]

        if name == 'tod_avg':
            src = self._emit_arg(args, 'source', None, stmts)
            days = self._emit_arg(args, 'days', '14', stmts)
            tid = self._next_id()
            tz = _pine_str(self.timezone)
            v_buf = f'_tod_buf_{tid}'
            v_min = f'_tod_min_{tid}'
            v_src = f'_tod_src_{tid}'
            v_arr = f'_tod_arr_{tid}'
            v_out = f'_tod_out_{tid}'
            stmts.append(f'var map<int, array<float>> {v_buf} = map.new<int, array<float>>()')
            stmts.append(
                f'{v_min} = int(math.round(((hour(time, {tz}) - 9) * 60 + (minute(time, {tz}) - 30))))'
            )
            stmts.append(f'{v_src} = {src}')
            stmts.append(f'array<float> {v_arr} = map.get({v_buf}, {v_min})')
            stmts.append(f'if na({v_arr})')
            stmts.append(f'    {v_arr} := array.new_float()')
            stmts.append(f'    map.put({v_buf}, {v_min}, {v_arr})')
            stmts.append(f'float {v_out} = array.size({v_arr}) >= {days} ? array.avg({v_arr}) : na')
            stmts.append(f'if not na({v_src})')
            stmts.append(f'    array.push({v_arr}, {v_src})')
            stmts.append(f'    if array.size({v_arr}) > {days}')
            stmts.append(f'        array.shift({v_arr})')
            return v_out

        raise CompilationError(f"Unsupported indicator '{name}' for Pine Script v6 compilation")


def _emit_param_input(var_name: str, param_name: str, spec: ParamSpec) -> str:
    title = _pine_str(param_name)
    kwargs: list[str] = [f'title={title}']
    if spec.type == 'bool':
        if spec.description:
            kwargs.append(f'tooltip={_pine_str(spec.description)}')
        return f'{var_name} = input.bool({_pine_bool(bool(spec.default))}, {", ".join(kwargs)})'
    fn = 'input.int' if spec.type == 'int' else 'input.float'
    if spec.min is not None:
        min_v = int(spec.min) if spec.type == 'int' else spec.min
        kwargs.append(f'minval={min_v!r}')
    if spec.max is not None:
        max_v = int(spec.max) if spec.type == 'int' else spec.max
        kwargs.append(f'maxval={max_v!r}')
    if spec.step is not None:
        step_v = int(spec.step) if spec.type == 'int' else spec.step
        kwargs.append(f'step={step_v!r}')
    if spec.description:
        kwargs.append(f'tooltip={_pine_str(spec.description)}')
    return f'{var_name} = {fn}({spec.default!r}, {", ".join(kwargs)})'


def _emit_commission_kwargs(
    costs: CostConfig, *, reference_price: float | None = None
) -> list[str]:
    kwargs: list[str] = []
    if costs.commission_per_share > 0.0:
        kwargs.append('commission_type=strategy.commission.cash_per_contract')
        kwargs.append(f'commission_value={costs.commission_per_share!r}')
    elif costs.commission_bps > 0.0:
        kwargs.append('commission_type=strategy.commission.percent')
        kwargs.append(f'commission_value={costs.commission_bps / 100.0!r}')
    else:
        kwargs.append('commission_type=strategy.commission.percent')
        kwargs.append('commission_value=0.0')
    if costs.slippage_bps > 0.0 and reference_price is not None and reference_price > 0.0:
        ticks = int(round(reference_price * (costs.slippage_bps / 10_000.0) / 0.01))
    else:
        ticks = int(round(costs.slippage_bps))
    kwargs.append(f'slippage={max(0, ticks)}')
    return kwargs


def _emit_session_lines(session: SessionConfig, is_intraday: bool) -> list[str]:
    lines: list[str] = []
    tz = _pine_str(session.timezone)
    if session.rth_only and is_intraday:
        rth_range = f'{_hhmm_to_pine(session.rth_start)}-{_hhmm_to_pine(session.rth_end)}'
        lines.append(f'in_rth = not na(time(timeframe.period, {_pine_str(rth_range)}, {tz}))')
    else:
        lines.append('in_rth = true')

    if is_intraday and (session.entry_start or session.entry_end):
        start_s = _hhmm_to_pine(session.entry_start or session.rth_start)
        end_s = _hhmm_to_pine(session.entry_end or session.rth_end)
        lines.append(
            f'in_entry_window = in_rth and '
            f'not na(time(timeframe.period, {_pine_str(f"{start_s}-{end_s}")}, {tz}))'
        )
    else:
        lines.append('in_entry_window = in_rth')

    if session.flatten_eod and is_intraday:
        cutoff = _hhmm_to_minutes(session.rth_end) - session.flatten_minutes_before_close
        lines.append(f'_et_mins = hour(time, {tz}) * 60 + minute(time, {tz})')
        lines.append(f'is_eod_flatten = _et_mins >= {cutoff}')
    else:
        lines.append('is_eod_flatten = false')
    return lines


def _risk_has_controls(risk: RiskConfig) -> bool:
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


def _risk_uses_atr(risk: RiskConfig) -> bool:
    return any(
        v is not None
        for v in (
            risk.stop_loss_atr_mult,
            risk.take_profit_atr_mult,
            risk.trailing_stop_atr_mult,
        )
    )


def _emit_pine_entry_bracket_args(risk: RiskConfig, *, is_long: bool) -> list[str]:
    label = '"Long Exit"' if is_long else '"Short Exit"'
    entry_id = '"Long"' if is_long else '"Short"'
    args: list[str] = [label, f'from_entry={entry_id}']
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
        args.append('trail_points=0')
        args.append(
            f'trail_offset=math.round((close * {risk.trailing_stop_pct!r}) / syminfo.mintick)'
        )
    elif risk.trailing_stop_atr_mult is not None:
        args.append('trail_points=0')
        args.append(
            f'trail_offset=math.round((_risk_atr * {risk.trailing_stop_atr_mult!r}) '
            f'/ syminfo.mintick)'
        )
    args.extend(
        [
            'comment_profit="take_profit"',
            'comment_loss="stop_loss"',
            'comment_trailing="trailing_stop"',
        ]
    )
    return args


def _emit_risk_exit_lines(risk: RiskConfig, *, emit_atr_decl: bool = True) -> list[str]:
    if not _risk_has_controls(risk):
        return []

    lines: list[str] = []
    if _risk_uses_atr(risk):
        if emit_atr_decl:
            lines.append(f'_risk_atr = ta.atr({risk.atr_length})')
        lines.append('var float _entry_atr = na')
        lines.append(
            'if strategy.position_size != strategy.position_size[1] and strategy.position_size != 0'
        )
        lines.append('    _entry_atr := nz(_risk_atr[1], _risk_atr)')

    # Long exits
    long_args: list[str] = ['"Long Exit"', 'from_entry="Long"']
    if risk.stop_loss_pct is not None:
        long_args.append(f'stop=strategy.position_avg_price * {1.0 - risk.stop_loss_pct!r}')
    elif risk.stop_loss_atr_mult is not None:
        long_args.append(
            f'stop=strategy.position_avg_price - _entry_atr * {risk.stop_loss_atr_mult!r}'
        )
    if risk.take_profit_pct is not None:
        long_args.append(f'limit=strategy.position_avg_price * {1.0 + risk.take_profit_pct!r}')
    elif risk.take_profit_atr_mult is not None:
        long_args.append(
            f'limit=strategy.position_avg_price + _entry_atr * {risk.take_profit_atr_mult!r}'
        )
    if risk.trailing_stop_pct is not None:
        long_args.append('trail_points=0')
        long_args.append(
            f'trail_offset=math.round((strategy.position_avg_price * {risk.trailing_stop_pct!r}) '
            f'/ syminfo.mintick)'
        )
    elif risk.trailing_stop_atr_mult is not None:
        long_args.append('trail_points=0')
        long_args.append(
            f'trail_offset=math.round((_entry_atr * {risk.trailing_stop_atr_mult!r}) '
            f'/ syminfo.mintick)'
        )
    long_args.extend(
        [
            'comment_profit="take_profit"',
            'comment_loss="stop_loss"',
            'comment_trailing="trailing_stop"',
        ]
    )
    lines.append('if strategy.position_size > 0')
    lines.append(f'    strategy.exit({", ".join(long_args)})')

    if risk.allow_short:
        short_args: list[str] = ['"Short Exit"', 'from_entry="Short"']
        if risk.stop_loss_pct is not None:
            short_args.append(f'stop=strategy.position_avg_price * {1.0 + risk.stop_loss_pct!r}')
        elif risk.stop_loss_atr_mult is not None:
            short_args.append(
                f'stop=strategy.position_avg_price + _entry_atr * {risk.stop_loss_atr_mult!r}'
            )
        if risk.take_profit_pct is not None:
            short_args.append(f'limit=strategy.position_avg_price * {1.0 - risk.take_profit_pct!r}')
        elif risk.take_profit_atr_mult is not None:
            short_args.append(
                f'limit=strategy.position_avg_price - _entry_atr * {risk.take_profit_atr_mult!r}'
            )
        if risk.trailing_stop_pct is not None:
            short_args.append('trail_points=0')
            short_args.append(
                f'trail_offset=math.round((strategy.position_avg_price * {risk.trailing_stop_pct!r}) '
                f'/ syminfo.mintick)'
            )
        elif risk.trailing_stop_atr_mult is not None:
            short_args.append('trail_points=0')
            short_args.append(
                f'trail_offset=math.round((_entry_atr * {risk.trailing_stop_atr_mult!r}) '
                f'/ syminfo.mintick)'
            )
        short_args.extend(
            [
                'comment_profit="take_profit"',
                'comment_loss="stop_loss"',
                'comment_trailing="trailing_stop"',
            ]
        )
        lines.append('if strategy.position_size < 0')
        lines.append(f'    strategy.exit({", ".join(short_args)})')

    return lines


class PineV6Compiler:
    """Compile QuantEval IndicatorSpec and StrategySpec objects to Pine Script v6."""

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
            emitter = _PineExprEmitter(
                param_map=param_map,
                let_map=let_map,
                let_exprs=ind_spec.lets,
                embedded_indicators=indicators,
                indicator_fn_map=fn_map,
                registry=self._registry,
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

            sig_params = ', '.join(param_map[p] for p in param_order)
            fn_lines = [f'{fn_name}({sig_params}) =>']
            for s in stmts:
                fn_lines.append(f'    {s}')
            ret_expr = out_vars[0] if len(out_vars) == 1 else f'[{", ".join(out_vars)}]'
            fn_lines.append(f'    {ret_expr}')
            helper_defs.append('\n'.join(fn_lines))
            fn_map[ind_name] = (fn_name, param_order, out_names)
        return fn_map, inline_indicators

    def compile_indicator(self, spec: IndicatorSpec) -> str:
        """Compile an IndicatorSpec into a valid Pine Script v6 ``indicator(...)`` script."""
        if spec.escape_hatch is not None and spec.escape_hatch.pine_code:
            return _emit_escape_hatch_pine(spec.escape_hatch.pine_code)
        if spec.escape_hatch is not None and not spec.outputs:
            raise CompilationError(
                f"IndicatorSpec '{spec.name}' uses an escape_hatch without pine_code"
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
        emitter = _PineExprEmitter(
            param_map=param_map,
            let_map=let_map,
            let_exprs=spec.lets,
            embedded_indicators=active_indicators,
            indicator_fn_map=fn_map,
            registry=self._registry,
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

        lines: list[str] = [
            '//@version=6',
            f'indicator({_pine_str(spec.name)}, overlay={_pine_bool(spec.overlay)})',
            '',
        ]
        if spec.params:
            lines.append('// Inputs')
            for p_name, p_spec in spec.params.items():
                lines.append(_emit_param_input(param_map[p_name], p_name, p_spec))
            lines.append('')
        if helper_defs:
            lines.append('// Helpers')
            lines.extend(helper_defs)
            lines.append('')
        lines.append('// Calculations')
        lines.extend(body_stmts)
        lines.append('')
        lines.append('// Plots')
        for o_name, o_var in output_vars:
            lines.append(f'plot({o_var}, title={_pine_str(o_name)})')
        return '\n'.join(lines) + '\n'

    def compile_strategy(
        self,
        spec: StrategySpec,
        *,
        mode: str = 'strategy',
        reference_price: float | None = None,
    ) -> str:
        """Compile a StrategySpec into Pine Script v6 (``strategy`` or ``indicator`` mode)."""
        if mode not in {'strategy', 'indicator'}:
            raise CompilationError(
                f"Unsupported compile mode '{mode}'. Expected 'strategy' or 'indicator'."
            )

        if spec.escape_hatch is not None and spec.escape_hatch.pine_code:
            return _emit_escape_hatch_pine(spec.escape_hatch.pine_code)
        if spec.escape_hatch is not None and spec.long_entry is None and spec.short_entry is None:
            raise CompilationError(
                f"StrategySpec '{spec.name}' uses an escape_hatch without pine_code"
            )

        counter = [0]
        helper_defs: list[str] = []
        active_indicators = self._collect_indicators(spec)
        self._validate_mtf_timeframes(active_indicators, spec.timeframe)
        fn_map, inline_indicators = self._compile_embedded_indicators(
            active_indicators, helper_defs, counter, spec.session.timezone
        )

        param_map = {k: _sanitize_ident(k, 'p_') for k in spec.params}
        let_map: dict[str, str] = {}
        body_stmts: list[str] = []
        emitter = _PineExprEmitter(
            param_map=param_map,
            let_map=let_map,
            let_exprs=spec.lets,
            embedded_indicators=active_indicators,
            indicator_fn_map=fn_map,
            registry=self._registry,
            helper_defs=helper_defs,
            counter=counter,
            inline_indicators=inline_indicators,
            timezone=spec.session.timezone,
            base_timeframe=spec.timeframe,
            rth_end=spec.session.rth_end,
        )

        for l_name, l_expr in spec.lets.items():
            l_var = _sanitize_ident(l_name, 'l_')
            val = emitter.emit(l_expr, body_stmts)
            body_stmts.append(f'{l_var} = {val}')
            let_map[l_name] = l_var

        raw_long_entry = (
            emitter.emit(spec.long_entry, body_stmts) if spec.long_entry is not None else 'false'
        )
        raw_long_exit = (
            emitter.emit(spec.long_exit, body_stmts) if spec.long_exit is not None else 'false'
        )
        raw_short_entry = (
            emitter.emit(spec.short_entry, body_stmts)
            if (spec.short_entry is not None and spec.risk.allow_short)
            else 'false'
        )
        raw_short_exit = (
            emitter.emit(spec.short_exit, body_stmts) if spec.short_exit is not None else 'false'
        )

        plot_vars: list[tuple[str, str]] = []
        for p_title, p_expr in spec.plots.items():
            p_val = emitter.emit(p_expr, body_stmts)
            plot_vars.append((p_title, p_val))

        lines: list[str] = ['//@version=6']
        if mode == 'strategy':
            qty_pct = spec.risk.position_size_pct * 100.0
            strat_args = [
                _pine_str(spec.name),
                'overlay=true',
                'initial_capital=100000.0',
                'default_qty_type=strategy.percent_of_equity',
                f'default_qty_value={qty_pct!r}',
                *_emit_commission_kwargs(spec.costs, reference_price=reference_price),
                'margin_long=0',
                'margin_short=0',
                'process_orders_on_close=false',
            ]
            lines.append(f'strategy({", ".join(strat_args)})')
        else:
            lines.append(f'indicator({_pine_str(f"{spec.name} [Signals]")}, overlay=true)')
        lines.append('')

        if spec.params:
            lines.append('// Inputs')
            for p_name, p_spec in spec.params.items():
                lines.append(_emit_param_input(param_map[p_name], p_name, p_spec))
            lines.append('')

        if helper_defs:
            lines.append('// Helpers')
            lines.extend(helper_defs)
            lines.append('')

        lines.append('// Indicators & Signals')
        lines.extend(body_stmts)
        lines.append('')

        lines.append('// Session & Entry Window')
        lines.extend(_emit_session_lines(spec.session, spec.timeframe.is_intraday))
        lines.append(
            f'long_entry_cond = ({raw_long_entry}) and in_entry_window and not is_eod_flatten'
        )
        lines.append(f'long_exit_cond = ({raw_long_exit}) and in_rth')
        lines.append(
            f'short_entry_cond = ({raw_short_entry}) and in_entry_window and not is_eod_flatten'
        )
        lines.append(f'short_exit_cond = ({raw_short_exit}) and in_rth')
        lines.append('')

        if mode == 'strategy':
            lines.append('// Execution')
            has_risk = _risk_has_controls(spec.risk)
            uses_atr = _risk_uses_atr(spec.risk)
            if uses_atr:
                lines.append(f'_risk_atr = ta.atr({spec.risk.atr_length})')
            long_guard = (
                'long_entry_cond'
                if spec.risk.reverse_on_opposite
                else 'long_entry_cond and strategy.position_size == 0'
            )
            short_guard = (
                'short_entry_cond'
                if spec.risk.reverse_on_opposite
                else 'short_entry_cond and strategy.position_size == 0'
            )
            if spec.long_entry is not None:
                lines.append(f'if {long_guard}')
                lines.append('    strategy.entry("Long", strategy.long)')
                if has_risk:
                    b_args = ', '.join(_emit_pine_entry_bracket_args(spec.risk, is_long=True))
                    lines.append('    if strategy.position_size <= 0')
                    lines.append(f'        strategy.exit({b_args})')
            if spec.long_exit is not None:
                lines.append('if long_exit_cond and strategy.position_size > 0')
                lines.append('    strategy.close("Long", comment="signal")')
            if spec.short_entry is not None and spec.risk.allow_short:
                lines.append(f'if {short_guard}')
                lines.append('    strategy.entry("Short", strategy.short)')
                if has_risk:
                    b_args = ', '.join(_emit_pine_entry_bracket_args(spec.risk, is_long=False))
                    lines.append('    if strategy.position_size >= 0')
                    lines.append(f'        strategy.exit({b_args})')
            if spec.short_exit is not None and spec.risk.allow_short:
                lines.append('if short_exit_cond and strategy.position_size < 0')
                lines.append('    strategy.close("Short", comment="signal")')

            risk_lines = _emit_risk_exit_lines(spec.risk, emit_atr_decl=False)
            if risk_lines:
                lines.append('')
                lines.append('// Risk Controls')
                lines.extend(risk_lines)

            if spec.session.flatten_eod and spec.timeframe.is_intraday:
                lines.append('')
                lines.append('// End-of-Day Flatten')
                lines.append('if is_eod_flatten and strategy.position_size != 0')
                lines.append('    strategy.close_all(comment="eod_flatten")')
        else:
            lines.append('// Signal Markers')
            lines.append(
                'plotshape(long_entry_cond, title="Long Entry", style=shape.triangleup, '
                'location=location.belowbar, color=color.new(color.green, 0), '
                'size=size.small, text="LONG")'
            )
            lines.append(
                'plotshape(short_entry_cond, title="Short Entry", style=shape.triangledown, '
                'location=location.abovebar, color=color.new(color.red, 0), '
                'size=size.small, text="SHORT")'
            )
            if spec.long_exit is not None:
                lines.append(
                    'plotshape(long_exit_cond, title="Long Exit", style=shape.xcross, '
                    'location=location.abovebar, color=color.new(color.orange, 0), '
                    'size=size.tiny)'
                )
            if spec.short_exit is not None:
                lines.append(
                    'plotshape(short_exit_cond, title="Short Exit", style=shape.xcross, '
                    'location=location.belowbar, color=color.new(color.orange, 0), '
                    'size=size.tiny)'
                )
            lines.append('')
            lines.append('// Webhook JSON Alerts')
            safe_name = spec.name.replace('"', '\\"')
            lines.append('if long_entry_cond')
            lines.append(
                f'    alert(\'{{"strategy":"{safe_name}","action":"buy","side":"long",'
                '"ticker":"\' + syminfo.ticker + \'","timeframe":"\' + timeframe.period + '
                "'\",\"price\":' + str.tostring(close) + ',\"time\":' + str.tostring(time) + '}', "
                'alert.freq_once_per_bar_close)'
            )
            lines.append('if short_entry_cond')
            lines.append(
                f'    alert(\'{{"strategy":"{safe_name}","action":"sell","side":"short",'
                '"ticker":"\' + syminfo.ticker + \'","timeframe":"\' + timeframe.period + '
                "'\",\"price\":' + str.tostring(close) + ',\"time\":' + str.tostring(time) + '}', "
                'alert.freq_once_per_bar_close)'
            )
            lines.append(
                f'alertcondition(long_entry_cond, title="Long Entry", '
                f'message=\'{{"strategy":"{safe_name}","action":"buy","side":"long",'
                '"ticker":"{{ticker}}","price":{{close}},"time":"{{timenow}}"}\')'
            )
            lines.append(
                f'alertcondition(short_entry_cond, title="Short Entry", '
                f'message=\'{{"strategy":"{safe_name}","action":"sell","side":"short",'
                '"ticker":"{{ticker}}","price":{{close}},"time":"{{timenow}}"}\')'
            )
            if spec.long_exit is not None:
                lines.append(
                    f'alertcondition(long_exit_cond, title="Long Exit", '
                    f'message=\'{{"strategy":"{safe_name}","action":"close_long",'
                    '"ticker":"{{ticker}}","price":{{close}},"time":"{{timenow}}"}\')'
                )
            if spec.short_exit is not None:
                lines.append(
                    f'alertcondition(short_exit_cond, title="Short Exit", '
                    f'message=\'{{"strategy":"{safe_name}","action":"close_short",'
                    '"ticker":"{{ticker}}","price":{{close}},"time":"{{timenow}}"}\')'
                )

        if plot_vars:
            lines.append('')
            lines.append('// Plots')
            for p_title, p_val in plot_vars:
                lines.append(f'plot({p_val}, title={_pine_str(p_title)})')

        return '\n'.join(lines) + '\n'
