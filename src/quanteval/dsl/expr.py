"""Typed Expression AST for QuantEval's Pine-compatible composable DSL."""

from __future__ import annotations

from typing import Annotated, Literal, Union

from pydantic import BaseModel, ConfigDict, Field

from quanteval.types import Timeframe

SeriesField = Literal[
    'open',
    'high',
    'low',
    'close',
    'volume',
    'hl2',
    'hlc3',
    'ohlc4',
    'bar_index',
    'session_minute',
    'is_rth',
    'is_first_bar',
    'is_last_bar',
]

BinaryOp = Literal['+', '-', '*', '/', '>', '>=', '<', '<=', '==', '!=', 'and', 'or']
UnaryOp = Literal['-', 'not', 'abs', 'log', 'sqrt']


class LiteralExpr(BaseModel):
    """Constant scalar literal."""

    model_config = ConfigDict(extra='forbid')

    kind: Literal['literal'] = 'literal'
    value: float | int | bool


class ParamRefExpr(BaseModel):
    """Reference to a tunable parameter declared in spec.params."""

    model_config = ConfigDict(extra='forbid')

    kind: Literal['param'] = 'param'
    name: str = Field(min_length=1)


class SeriesExpr(BaseModel):
    """Built-in market bar or session series."""

    model_config = ConfigDict(extra='forbid')

    kind: Literal['series'] = 'series'
    field: SeriesField


class RefExpr(BaseModel):
    """Reference to a named intermediate binding declared in spec.lets."""

    model_config = ConfigDict(extra='forbid')

    kind: Literal['ref'] = 'ref'
    name: str = Field(min_length=1)


class UnaryExpr(BaseModel):
    """Unary numeric or boolean operation."""

    model_config = ConfigDict(extra='forbid')

    kind: Literal['unary'] = 'unary'
    op: UnaryOp
    operand: Expr


class BinaryExpr(BaseModel):
    """Binary numeric, comparison, or boolean operation."""

    model_config = ConfigDict(extra='forbid')

    kind: Literal['binary'] = 'binary'
    op: BinaryOp
    left: Expr
    right: Expr


class TernaryExpr(BaseModel):
    """Conditional expression: cond ? if_true : if_false."""

    model_config = ConfigDict(extra='forbid')

    kind: Literal['ternary'] = 'ternary'
    cond: Expr
    if_true: Expr
    if_false: Expr


class IndicatorCallExpr(BaseModel):
    """Call to a built-in Pine-canonical ta.* primitive, library IndicatorSpec, or escape hatch."""

    model_config = ConfigDict(extra='forbid')

    kind: Literal['indicator'] = 'indicator'
    name: str = Field(min_length=1)
    args: dict[str, Expr | int | float | str | bool] = Field(default_factory=dict)
    output: str | None = None


class MTFExpr(BaseModel):
    """Causal non-repainting higher-timeframe evaluation of an expression."""

    model_config = ConfigDict(extra='forbid')

    kind: Literal['mtf'] = 'mtf'
    timeframe: Timeframe
    expr: Expr


Expr = Annotated[
    Union[
        LiteralExpr,
        ParamRefExpr,
        SeriesExpr,
        RefExpr,
        UnaryExpr,
        BinaryExpr,
        TernaryExpr,
        IndicatorCallExpr,
        MTFExpr,
    ],
    Field(discriminator='kind'),
]

UnaryExpr.model_rebuild()
BinaryExpr.model_rebuild()
TernaryExpr.model_rebuild()
IndicatorCallExpr.model_rebuild()
MTFExpr.model_rebuild()


def walk_expr(expr: Expr):
    """Yield every AST node in pre-order traversal."""
    yield expr
    if isinstance(expr, UnaryExpr):
        yield from walk_expr(expr.operand)
    elif isinstance(expr, BinaryExpr):
        yield from walk_expr(expr.left)
        yield from walk_expr(expr.right)
    elif isinstance(expr, TernaryExpr):
        yield from walk_expr(expr.cond)
        yield from walk_expr(expr.if_true)
        yield from walk_expr(expr.if_false)
    elif isinstance(expr, MTFExpr):
        yield from walk_expr(expr.expr)
    elif isinstance(expr, IndicatorCallExpr):
        for val in expr.args.values():
            if isinstance(
                val,
                (
                    LiteralExpr,
                    ParamRefExpr,
                    SeriesExpr,
                    RefExpr,
                    UnaryExpr,
                    BinaryExpr,
                    TernaryExpr,
                    IndicatorCallExpr,
                    MTFExpr,
                ),
            ):
                yield from walk_expr(val)
