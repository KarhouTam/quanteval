"""Fluent Python builder for composing typed DSL expressions and specs."""

from __future__ import annotations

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
    SeriesField,
    TernaryExpr,
    UnaryExpr,
)
from quanteval.types import Timeframe

ExprLike = 'ExprBuilder | Expr | int | float | bool'


def to_expr(value: Any) -> Expr:
    """Convert a Python scalar, ExprBuilder, or AST node into an Expr."""
    if isinstance(value, ExprBuilder):
        return value.node
    if isinstance(value, (bool, int, float)):
        return LiteralExpr(value=value)
    return value


def _arg_val(value: Any) -> Expr | int | float | str | bool:
    if isinstance(value, ExprBuilder):
        return value.node
    return value


class ExprBuilder:
    """Ergonomic wrapper around a DSL Expr supporting Python operators and chaining."""

    __slots__ = ('node',)

    def __init__(self, node: Expr):
        self.node = node

    def __add__(self, other: Any) -> ExprBuilder:
        return ExprBuilder(BinaryExpr(op='+', left=self.node, right=to_expr(other)))

    def __radd__(self, other: Any) -> ExprBuilder:
        return ExprBuilder(BinaryExpr(op='+', left=to_expr(other), right=self.node))

    def __sub__(self, other: Any) -> ExprBuilder:
        return ExprBuilder(BinaryExpr(op='-', left=self.node, right=to_expr(other)))

    def __rsub__(self, other: Any) -> ExprBuilder:
        return ExprBuilder(BinaryExpr(op='-', left=to_expr(other), right=self.node))

    def __mul__(self, other: Any) -> ExprBuilder:
        return ExprBuilder(BinaryExpr(op='*', left=self.node, right=to_expr(other)))

    def __rmul__(self, other: Any) -> ExprBuilder:
        return ExprBuilder(BinaryExpr(op='*', left=to_expr(other), right=self.node))

    def __truediv__(self, other: Any) -> ExprBuilder:
        return ExprBuilder(BinaryExpr(op='/', left=self.node, right=to_expr(other)))

    def __rtruediv__(self, other: Any) -> ExprBuilder:
        return ExprBuilder(BinaryExpr(op='/', left=to_expr(other), right=self.node))

    def __neg__(self) -> ExprBuilder:
        return ExprBuilder(UnaryExpr(op='-', operand=self.node))

    def __invert__(self) -> ExprBuilder:
        return ExprBuilder(UnaryExpr(op='not', operand=self.node))

    def __abs__(self) -> ExprBuilder:
        return ExprBuilder(UnaryExpr(op='abs', operand=self.node))

    def __gt__(self, other: Any) -> ExprBuilder:
        return ExprBuilder(BinaryExpr(op='>', left=self.node, right=to_expr(other)))

    def __ge__(self, other: Any) -> ExprBuilder:
        return ExprBuilder(BinaryExpr(op='>=', left=self.node, right=to_expr(other)))

    def __lt__(self, other: Any) -> ExprBuilder:
        return ExprBuilder(BinaryExpr(op='<', left=self.node, right=to_expr(other)))

    def __le__(self, other: Any) -> ExprBuilder:
        return ExprBuilder(BinaryExpr(op='<=', left=self.node, right=to_expr(other)))

    def eq(self, other: Any) -> ExprBuilder:
        return ExprBuilder(BinaryExpr(op='==', left=self.node, right=to_expr(other)))

    def ne(self, other: Any) -> ExprBuilder:
        return ExprBuilder(BinaryExpr(op='!=', left=self.node, right=to_expr(other)))

    def __eq__(self, other: Any) -> ExprBuilder:  # type: ignore[override]
        return self.eq(other)

    def __ne__(self, other: Any) -> ExprBuilder:  # type: ignore[override]
        return self.ne(other)

    def __and__(self, other: Any) -> ExprBuilder:
        return ExprBuilder(BinaryExpr(op='and', left=self.node, right=to_expr(other)))

    def __or__(self, other: Any) -> ExprBuilder:
        return ExprBuilder(BinaryExpr(op='or', left=self.node, right=to_expr(other)))

    def shift(self, periods: Any = 1) -> ExprBuilder:
        return ta.shift(self, periods)

    def crosses_above(self, other: Any) -> ExprBuilder:
        return ta.crossover(self, other)

    def crosses_below(self, other: Any) -> ExprBuilder:
        return ta.crossunder(self, other)

    def sma(self, length: Any) -> ExprBuilder:
        return ta.sma(self, length)

    def ema(self, length: Any) -> ExprBuilder:
        return ta.ema(self, length)

    def rma(self, length: Any) -> ExprBuilder:
        return ta.rma(self, length)

    def rsi(self, length: Any = 14) -> ExprBuilder:
        return ta.rsi(self, length)

    def stdev(self, length: Any = 20) -> ExprBuilder:
        return ta.stdev(self, length)

    def highest(self, length: Any = 20) -> ExprBuilder:
        return ta.highest(self, length)

    def lowest(self, length: Any = 20) -> ExprBuilder:
        return ta.lowest(self, length)

    def build(self) -> Expr:
        return self.node


def series(field: SeriesField) -> ExprBuilder:
    return ExprBuilder(SeriesExpr(field=field))


def param(name: str) -> ExprBuilder:
    return ExprBuilder(ParamRefExpr(name=name))


def ref(name: str) -> ExprBuilder:
    return ExprBuilder(RefExpr(name=name))


def lit(value: int | float | bool) -> ExprBuilder:
    return ExprBuilder(LiteralExpr(value=value))


def log(operand: Any) -> ExprBuilder:
    return ExprBuilder(UnaryExpr(op='log', operand=to_expr(operand)))


def sqrt(operand: Any) -> ExprBuilder:
    return ExprBuilder(UnaryExpr(op='sqrt', operand=to_expr(operand)))


def iff(cond: Any, if_true: Any, if_false: Any) -> ExprBuilder:
    return ExprBuilder(
        TernaryExpr(cond=to_expr(cond), if_true=to_expr(if_true), if_false=to_expr(if_false))
    )


def mtf(timeframe: str | Timeframe, expr: Any) -> ExprBuilder:
    return ExprBuilder(MTFExpr(timeframe=Timeframe.parse(timeframe), expr=to_expr(expr)))


def indicator_call(name: str, *, output: str | None = None, **kwargs: Any) -> ExprBuilder:
    args = {k: _arg_val(v) for k, v in kwargs.items()}
    return ExprBuilder(IndicatorCallExpr(name=name, args=args, output=output))


class _TABuilder:
    """Pine-canonical ta.* builder namespace."""

    def sma(self, source: Any, length: Any) -> ExprBuilder:
        return indicator_call('sma', source=source, length=length)

    def ema(self, source: Any, length: Any) -> ExprBuilder:
        return indicator_call('ema', source=source, length=length)

    def wma(self, source: Any, length: Any) -> ExprBuilder:
        return indicator_call('wma', source=source, length=length)

    def rma(self, source: Any, length: Any) -> ExprBuilder:
        return indicator_call('rma', source=source, length=length)

    def vwma(self, source: Any, length: Any) -> ExprBuilder:
        return indicator_call('vwma', source=source, length=length)

    def hma(self, source: Any, length: Any) -> ExprBuilder:
        return indicator_call('hma', source=source, length=length)

    def rsi(self, source: Any = None, length: Any = 14) -> ExprBuilder:
        return indicator_call('rsi', source=close if source is None else source, length=length)

    def macd(
        self,
        source: Any = None,
        fast: Any = 12,
        slow: Any = 26,
        signal: Any = 9,
        *,
        output: str = 'macd',
    ) -> ExprBuilder:
        return indicator_call(
            'macd',
            output=output,
            source=close if source is None else source,
            fast=fast,
            slow=slow,
            signal=signal,
        )

    def stoch(
        self, k_length: Any = 14, d_length: Any = 3, smooth_k: Any = 1, *, output: str = 'k'
    ) -> ExprBuilder:
        return indicator_call(
            'stoch', output=output, k_length=k_length, d_length=d_length, smooth_k=smooth_k
        )

    def roc(self, source: Any = None, length: Any = 12) -> ExprBuilder:
        return indicator_call('roc', source=close if source is None else source, length=length)

    def mom(self, source: Any = None, length: Any = 10) -> ExprBuilder:
        return indicator_call('mom', source=close if source is None else source, length=length)

    def cci(self, length: Any = 20) -> ExprBuilder:
        return indicator_call('cci', length=length)

    def mfi(self, length: Any = 14) -> ExprBuilder:
        return indicator_call('mfi', length=length)

    def willr(self, length: Any = 14) -> ExprBuilder:
        return indicator_call('willr', length=length)

    def tr(self) -> ExprBuilder:
        return indicator_call('tr')

    def atr(self, length: Any = 14) -> ExprBuilder:
        return indicator_call('atr', length=length)

    def stdev(self, source: Any = None, length: Any = 20) -> ExprBuilder:
        return indicator_call('stdev', source=close if source is None else source, length=length)

    def bbands(
        self,
        source: Any = None,
        length: Any = 20,
        mult: Any = 2.0,
        *,
        output: str = 'upper',
    ) -> ExprBuilder:
        return indicator_call(
            'bbands',
            output=output,
            source=close if source is None else source,
            length=length,
            mult=mult,
        )

    def keltner(
        self, length: Any = 20, mult: Any = 1.5, atr_length: Any = 10, *, output: str = 'upper'
    ) -> ExprBuilder:
        return indicator_call(
            'keltner', output=output, length=length, mult=mult, atr_length=atr_length
        )

    def donchian(self, length: Any = 20, *, output: str = 'upper') -> ExprBuilder:
        return indicator_call('donchian', output=output, length=length)

    def supertrend(
        self, factor: Any = 3.0, atr_length: Any = 10, *, output: str = 'value'
    ) -> ExprBuilder:
        return indicator_call('supertrend', output=output, factor=factor, atr_length=atr_length)

    def adx(self, length: Any = 14, *, output: str = 'adx') -> ExprBuilder:
        return indicator_call('adx', output=output, length=length)

    def vwap(self, source: Any = None) -> ExprBuilder:
        return indicator_call('vwap', source=hlc3 if source is None else source)

    def obv(self) -> ExprBuilder:
        return indicator_call('obv')

    def rel_vol(self, length: Any = 20) -> ExprBuilder:
        return indicator_call('rel_vol', length=length)

    def highest(self, source: Any = None, length: Any = 20) -> ExprBuilder:
        return indicator_call('highest', source=high if source is None else source, length=length)

    def lowest(self, source: Any = None, length: Any = 20) -> ExprBuilder:
        return indicator_call('lowest', source=low if source is None else source, length=length)

    def change(self, source: Any = None, length: Any = 1) -> ExprBuilder:
        return indicator_call('change', source=close if source is None else source, length=length)

    def shift(self, source: Any, periods: Any = 1) -> ExprBuilder:
        return indicator_call('shift', source=source, periods=periods)

    def crossover(self, a: Any, b: Any) -> ExprBuilder:
        return indicator_call('crossover', a=a, b=b)

    def crossunder(self, a: Any, b: Any) -> ExprBuilder:
        return indicator_call('crossunder', a=a, b=b)

    def rising(self, source: Any, length: Any = 2) -> ExprBuilder:
        return indicator_call('rising', source=source, length=length)

    def falling(self, source: Any, length: Any = 2) -> ExprBuilder:
        return indicator_call('falling', source=source, length=length)

    def barssince(self, cond: Any) -> ExprBuilder:
        return indicator_call('barssince', cond=cond)

    def valuewhen(self, cond: Any, source: Any, occurrence: Any = 0) -> ExprBuilder:
        return indicator_call('valuewhen', cond=cond, source=source, occurrence=occurrence)

    def zscore(self, source: Any = None, length: Any = 20) -> ExprBuilder:
        return indicator_call('zscore', source=close if source is None else source, length=length)

    def percentile_rank(self, source: Any = None, length: Any = 20) -> ExprBuilder:
        return indicator_call(
            'percentile_rank', source=close if source is None else source, length=length
        )

    def linreg(self, source: Any = None, length: Any = 20, offset: Any = 0) -> ExprBuilder:
        return indicator_call(
            'linreg', source=close if source is None else source, length=length, offset=offset
        )

    def session_open(self, source: Any = None) -> ExprBuilder:
        return indicator_call('session_open', source=open_ if source is None else source)

    def session_high(self, source: Any = None) -> ExprBuilder:
        return indicator_call('session_high', source=high if source is None else source)

    def session_low(self, source: Any = None) -> ExprBuilder:
        return indicator_call('session_low', source=low if source is None else source)

    def session_cumsum(self, source: Any) -> ExprBuilder:
        return indicator_call('session_cumsum', source=source)

    def opening_range(self, minutes: Any = 15, *, output: str = 'high') -> ExprBuilder:
        return indicator_call('opening_range', output=output, minutes=minutes)

    def tod_avg(self, source: Any, days: Any = 14) -> ExprBuilder:
        return indicator_call('tod_avg', source=source, days=days)


ta = _TABuilder()

open_ = series('open')
high = series('high')
low = series('low')
close = series('close')
volume = series('volume')
hl2 = series('hl2')
hlc3 = series('hlc3')
ohlc4 = series('ohlc4')
bar_index = series('bar_index')
session_minute = series('session_minute')
is_rth = series('is_rth')
is_first_bar = series('is_first_bar')
is_last_bar = series('is_last_bar')
