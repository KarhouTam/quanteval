"""Typed DSL AST mutators and ledger-backed parameter / evolutionary search."""

from __future__ import annotations

import itertools
import math
import random
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

from quanteval.contracts import BacktestEngine
from quanteval.dsl.builder import close, mtf, ref, ta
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
from quanteval.dsl.spec import ParamSpec, StrategySpec
from quanteval.rsi.ledger import ExperimentLedger, LedgerEntry
from quanteval.types import ExecutionConfig, PerformanceSummary, RiskConfig, Timeframe

MA_TYPES: tuple[str, ...] = ('sma', 'ema', 'wma', 'hma')
MUTATION_OPS: tuple[str, ...] = (
    'jitter_param',
    'swap_ma_type',
    'mutate_risk_stops',
    'toggle_mtf_filter',
    'toggle_eod_flatten',
    'add_confirmation_filter',
)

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


@dataclass
class MutationResult:
    """Output of a single typed DSL / spec mutation."""

    spec: StrategySpec
    mutation_op: str
    description: str
    parent_hash: str


@dataclass
class SearchCandidate:
    """Evaluated strategy candidate produced by ``SearchEngine``."""

    spec: StrategySpec
    params: dict[str, Any]
    score: float
    summary: PerformanceSummary
    mutation_op: str | None = None
    description: str = ''
    parent_hash: str = ''
    run_id: str | None = None


def _transform_expr(expr: Expr, fn: Callable[[Expr], Expr]) -> Expr:
    """Recursively rebuild an expression tree bottom-up, applying ``fn`` to each node."""
    if isinstance(expr, UnaryExpr):
        rebuilt: Expr = UnaryExpr(op=expr.op, operand=_transform_expr(expr.operand, fn))
    elif isinstance(expr, BinaryExpr):
        rebuilt = BinaryExpr(
            op=expr.op,
            left=_transform_expr(expr.left, fn),
            right=_transform_expr(expr.right, fn),
        )
    elif isinstance(expr, TernaryExpr):
        rebuilt = TernaryExpr(
            cond=_transform_expr(expr.cond, fn),
            if_true=_transform_expr(expr.if_true, fn),
            if_false=_transform_expr(expr.if_false, fn),
        )
    elif isinstance(expr, MTFExpr):
        rebuilt = MTFExpr(timeframe=expr.timeframe, expr=_transform_expr(expr.expr, fn))
    elif isinstance(expr, IndicatorCallExpr):
        new_args = {
            k: _transform_expr(v, fn) if isinstance(v, _EXPR_TYPES) else v
            for k, v in expr.args.items()
        }
        rebuilt = IndicatorCallExpr(name=expr.name, args=new_args, output=expr.output)
    else:
        rebuilt = expr
    return fn(rebuilt)


def _all_spec_exprs(spec: StrategySpec) -> list[Expr]:
    exprs: list[Expr] = list(spec.lets.values())
    for expr in (spec.long_entry, spec.long_exit, spec.short_entry, spec.short_exit):
        if expr is not None:
            exprs.append(expr)
    exprs.extend(spec.plots.values())
    return exprs


def _map_spec_exprs(spec: StrategySpec, fn: Callable[[Expr], Expr]) -> StrategySpec:
    data = spec.model_dump(mode='python')
    data['lets'] = {k: _transform_expr(v, fn) for k, v in spec.lets.items()}
    for slot in ('long_entry', 'long_exit', 'short_entry', 'short_exit'):
        node = getattr(spec, slot)
        data[slot] = _transform_expr(node, fn) if node is not None else None
    data['plots'] = {k: _transform_expr(v, fn) for k, v in spec.plots.items()}
    return StrategySpec.model_validate(data)


def _unique_let_name(existing: dict[str, Expr], base: str) -> str:
    if base not in existing:
        return base
    idx = 2
    while f'{base}_{idx}' in existing:
        idx += 1
    return f'{base}_{idx}'


def _jitter_param_value(pspec: ParamSpec, rng: random.Random) -> int | float | bool:
    if pspec.type == 'bool':
        return not bool(pspec.default)

    if pspec.type == 'int':
        current = int(pspec.default)
        step = int(pspec.step) if pspec.step is not None and pspec.step >= 1 else 1
        lo = (
            int(pspec.min)
            if pspec.min is not None
            else (current - 5 * step if current <= 0 else max(1, current - 5 * step))
        )
        hi = int(pspec.max) if pspec.max is not None else current + 5 * step
        deltas = [-3, -2, -1, 1, 2, 3]
        candidates = sorted(
            {
                max(lo, min(hi, current + d * step))
                for d in deltas
                if max(lo, min(hi, current + d * step)) != current
            }
        )
        if not candidates:
            grid = [v for v in range(lo, hi + 1, step) if v != current]
            return rng.choice(grid) if grid else current
        return rng.choice(candidates)

    current_f = float(pspec.default)
    lo_f = float(pspec.min) if pspec.min is not None else current_f * 0.5 - 1.0
    hi_f = float(pspec.max) if pspec.max is not None else current_f * 1.5 + 1.0
    if pspec.step is not None and pspec.step > 0:
        step_f = float(pspec.step)
        raw_cands = [current_f + d * step_f for d in (-3, -2, -1, 1, 2, 3)]
    elif abs(current_f) > 1e-12:
        raw_cands = [current_f * mult for mult in (0.8, 0.9, 1.1, 1.2)]
    else:
        raw_cands = [-0.2, -0.1, 0.1, 0.2]

    candidates_f = sorted(
        {
            round(max(lo_f, min(hi_f, val)), 8)
            for val in raw_cands
            if not math.isclose(max(lo_f, min(hi_f, val)), current_f, rel_tol=1e-9, abs_tol=1e-9)
        }
    )
    return rng.choice(candidates_f) if candidates_f else current_f


def _mutate_jitter_param(spec: StrategySpec, rng: random.Random) -> MutationResult:
    parent_hash = spec.content_hash()
    if not spec.params:
        return MutationResult(
            spec=StrategySpec.model_validate(spec.model_dump(mode='python')),
            mutation_op='jitter_param',
            description='No tunable parameters available to jitter',
            parent_hash=parent_hash,
        )

    movable = [
        name
        for name, pspec in sorted(spec.params.items())
        if pspec.type == 'bool' or pspec.min is None or pspec.max is None or pspec.min < pspec.max
    ]
    param_name = rng.choice(movable or sorted(spec.params))
    pspec = spec.params[param_name]
    old_val = pspec.default
    new_val = _jitter_param_value(pspec, rng)
    mutated = spec.with_params(**{param_name: new_val})
    return MutationResult(
        spec=mutated,
        mutation_op='jitter_param',
        description=f'Jittered param {param_name}: {old_val} -> {new_val}',
        parent_hash=parent_hash,
    )


def _mutate_swap_ma_type(spec: StrategySpec, rng: random.Random) -> MutationResult:
    parent_hash = spec.content_hash()
    present = sorted(
        {
            node.name
            for expr in _all_spec_exprs(spec)
            for node in walk_expr(expr)
            if isinstance(node, IndicatorCallExpr) and node.name in MA_TYPES
        }
    )
    if not present:
        return MutationResult(
            spec=StrategySpec.model_validate(spec.model_dump(mode='python')),
            mutation_op='swap_ma_type',
            description='No moving average indicator nodes found to swap',
            parent_hash=parent_hash,
        )

    old_ma = rng.choice(present)
    new_ma = rng.choice([ma for ma in MA_TYPES if ma != old_ma])

    def _swap(node: Expr) -> Expr:
        if isinstance(node, IndicatorCallExpr) and node.name == old_ma:
            return IndicatorCallExpr(name=new_ma, args=dict(node.args), output=node.output)
        return node

    mutated = _map_spec_exprs(spec, _swap)
    return MutationResult(
        spec=mutated,
        mutation_op='swap_ma_type',
        description=f'Swapped moving average {old_ma} -> {new_ma}',
        parent_hash=parent_hash,
    )


def _mutate_risk_stops(spec: StrategySpec, rng: random.Random) -> MutationResult:
    parent_hash = spec.content_hash()
    risk_data = spec.risk.model_dump(mode='python')

    control = rng.choice(('stop_loss', 'take_profit', 'trailing_stop'))
    mode = rng.choice(('pct', 'atr'))

    pct_grids = {
        'stop_loss': [0.005, 0.0075, 0.01, 0.015, 0.02, 0.03],
        'take_profit': [0.01, 0.015, 0.02, 0.03, 0.04, 0.05],
        'trailing_stop': [0.005, 0.01, 0.015, 0.02, 0.03],
    }
    atr_grids = {
        'stop_loss': [1.0, 1.5, 2.0, 2.5, 3.0],
        'take_profit': [1.5, 2.0, 3.0, 4.0, 5.0],
        'trailing_stop': [1.0, 1.5, 2.0, 2.5, 3.0],
    }

    pct_key = f'{control}_pct'
    atr_key = f'{control}_atr_mult'

    if mode == 'pct':
        current = risk_data[pct_key]
        choices = [v for v in pct_grids[control] if v != current]
        new_val = rng.choice(choices)
        risk_data[pct_key] = new_val
        risk_data[atr_key] = None
        desc = f'Set {pct_key}={new_val} (cleared {atr_key})'
    else:
        current = risk_data[atr_key]
        choices = [v for v in atr_grids[control] if v != current]
        new_val = rng.choice(choices)
        risk_data[atr_key] = new_val
        risk_data[pct_key] = None
        desc = f'Set {atr_key}={new_val} (cleared {pct_key})'

    data = spec.model_dump(mode='python')
    data['risk'] = RiskConfig.model_validate(risk_data).model_dump(mode='python')
    mutated = StrategySpec.model_validate(data)
    return MutationResult(
        spec=mutated,
        mutation_op='mutate_risk_stops',
        description=desc,
        parent_hash=parent_hash,
    )


def _mutate_toggle_mtf_filter(spec: StrategySpec, rng: random.Random) -> MutationResult:
    parent_hash = spec.content_hash()
    higher_tfs = [tf for tf in Timeframe if tf.minutes > spec.timeframe.minutes]
    if not higher_tfs:
        return MutationResult(
            spec=StrategySpec.model_validate(spec.model_dump(mode='python')),
            mutation_op='toggle_mtf_filter',
            description=f'Timeframe {spec.timeframe.value} has no higher timeframe for MTF filter',
            parent_hash=parent_hash,
        )

    existing_tfs = spec.referenced_timeframes()
    if existing_tfs:
        # Adjust existing MTF filter: change timeframe or inner indicator length.
        can_change_tf = len(higher_tfs) > 1
        action = rng.choice(['timeframe', 'length']) if can_change_tf else 'length'

        if action == 'timeframe':
            old_tf = rng.choice(existing_tfs)
            new_tf = rng.choice([tf for tf in higher_tfs if tf != old_tf])

            def _swap_tf(node: Expr) -> Expr:
                if isinstance(node, MTFExpr) and node.timeframe == old_tf:
                    return MTFExpr(timeframe=new_tf, expr=node.expr)
                return node

            mutated = _map_spec_exprs(spec, _swap_tf)
            return MutationResult(
                spec=mutated,
                mutation_op='toggle_mtf_filter',
                description=f'Adjusted MTF timeframe {old_tf.value} -> {new_tf.value}',
                parent_hash=parent_hash,
            )

        # Try adjusting length parameter or literal inside an MTFExpr.
        mtf_param_names: list[str] = []
        for expr in _all_spec_exprs(spec):
            for node in walk_expr(expr):
                if isinstance(node, MTFExpr):
                    for inner in walk_expr(node.expr):
                        if isinstance(inner, IndicatorCallExpr):
                            length_arg = inner.args.get('length')
                            if (
                                isinstance(length_arg, ParamRefExpr)
                                and length_arg.name in spec.params
                            ):
                                mtf_param_names.append(length_arg.name)

        if mtf_param_names:
            pname = rng.choice(sorted(set(mtf_param_names)))
            old_val = spec.params[pname].default
            new_val = _jitter_param_value(spec.params[pname], rng)
            mutated = spec.with_params(**{pname: new_val})
            return MutationResult(
                spec=mutated,
                mutation_op='toggle_mtf_filter',
                description=f'Adjusted MTF param {pname}: {old_val} -> {new_val}',
                parent_hash=parent_hash,
            )

        changed = False
        new_length_choices = [10, 20, 30, 50]

        def _adjust_mtf_len(node: Expr) -> Expr:
            nonlocal changed
            if isinstance(node, MTFExpr):

                def _inner_len(inner: Expr) -> Expr:
                    nonlocal changed
                    if isinstance(inner, IndicatorCallExpr) and 'length' in inner.args:
                        cur = inner.args['length']
                        cur_int = cur.value if isinstance(cur, LiteralExpr) else cur
                        if isinstance(cur_int, (int, float)) and not isinstance(cur_int, bool):
                            alts = [v for v in new_length_choices if v != int(cur_int)]
                            picked = rng.choice(alts)
                            new_args = dict(inner.args)
                            new_args['length'] = (
                                LiteralExpr(value=picked)
                                if isinstance(cur, LiteralExpr)
                                else picked
                            )
                            changed = True
                            return IndicatorCallExpr(
                                name=inner.name, args=new_args, output=inner.output
                            )
                    return inner

                return MTFExpr(
                    timeframe=node.timeframe, expr=_transform_expr(node.expr, _inner_len)
                )
            return node

        mutated = _map_spec_exprs(spec, _adjust_mtf_len)
        if changed:
            return MutationResult(
                spec=mutated,
                mutation_op='toggle_mtf_filter',
                description='Adjusted MTF indicator length',
                parent_hash=parent_hash,
            )

    # No MTF filter exists yet (or could not adjust inner length): add causal HTF EMA filter.
    htf = rng.choice(higher_tfs)
    htf_len = rng.choice([10, 20, 30, 50])
    data = spec.model_dump(mode='python')
    let_name = _unique_let_name(spec.lets, 'mtf_trend_bull')

    lets_dict = dict(spec.lets)
    lets_dict[let_name] = mtf(htf, close > ta.ema(close, htf_len)).build()
    data['lets'] = lets_dict
    if spec.long_entry is not None:
        data['long_entry'] = BinaryExpr(op='and', left=spec.long_entry, right=ref(let_name).build())
    if spec.short_entry is not None:
        data['short_entry'] = BinaryExpr(
            op='and',
            left=spec.short_entry,
            right=UnaryExpr(op='not', operand=ref(let_name).build()),
        )
    mutated = StrategySpec.model_validate(data)
    return MutationResult(
        spec=mutated,
        mutation_op='toggle_mtf_filter',
        description=f'Added causal {htf.value} EMA({htf_len}) trend filter ({let_name})',
        parent_hash=parent_hash,
    )


def _mutate_toggle_eod_flatten(spec: StrategySpec, rng: random.Random) -> MutationResult:
    del rng
    parent_hash = spec.content_hash()
    if not spec.timeframe.is_intraday:
        return MutationResult(
            spec=StrategySpec.model_validate(spec.model_dump(mode='python')),
            mutation_op='toggle_eod_flatten',
            description='EOD flatten toggle skipped for non-intraday strategy',
            parent_hash=parent_hash,
        )

    data = spec.model_dump(mode='python')
    new_val = not spec.session.flatten_eod
    data['session']['flatten_eod'] = new_val
    mutated = StrategySpec.model_validate(data)
    return MutationResult(
        spec=mutated,
        mutation_op='toggle_eod_flatten',
        description=f'Toggled session.flatten_eod: {spec.session.flatten_eod} -> {new_val}',
        parent_hash=parent_hash,
    )


def _mutate_add_confirmation_filter(spec: StrategySpec, rng: random.Random) -> MutationResult:
    parent_hash = spec.content_hash()
    if spec.long_entry is None and spec.short_entry is None:
        return MutationResult(
            spec=StrategySpec.model_validate(spec.model_dump(mode='python')),
            mutation_op='add_confirmation_filter',
            description='No declarative entry expressions to compose confirmation filter onto',
            parent_hash=parent_hash,
        )

    filter_kind = rng.choice(('rsi', 'rel_vol'))
    data = spec.model_dump(mode='python')
    lets_dict = dict(spec.lets)

    if filter_kind == 'rsi':
        rsi_len = rng.choice([7, 10, 14, 21])
        thresh = rng.choice([45.0, 50.0, 55.0])
        let_name = _unique_let_name(spec.lets, 'conf_rsi')
        lets_dict[let_name] = ta.rsi(close, rsi_len).build()
        long_pred = (ref(let_name) > thresh).build()
        short_pred = (ref(let_name) < (100.0 - thresh)).build()
        desc = f'Added RSI({rsi_len}) confirmation filter (>{thresh} / <{100.0 - thresh})'
    else:
        rv_len = rng.choice([10, 20, 30])
        rv_mult = rng.choice([1.0, 1.2, 1.5])
        let_name = _unique_let_name(spec.lets, 'conf_rel_vol')
        lets_dict[let_name] = ta.rel_vol(rv_len).build()
        long_pred = (ref(let_name) >= rv_mult).build()
        short_pred = (ref(let_name) >= rv_mult).build()
        desc = f'Added rel_vol({rv_len}) >= {rv_mult} confirmation filter'

    data['lets'] = lets_dict
    if spec.long_entry is not None:
        data['long_entry'] = BinaryExpr(op='and', left=spec.long_entry, right=long_pred)
    if spec.short_entry is not None:
        data['short_entry'] = BinaryExpr(op='and', left=spec.short_entry, right=short_pred)

    mutated = StrategySpec.model_validate(data)
    return MutationResult(
        spec=mutated,
        mutation_op='add_confirmation_filter',
        description=desc,
        parent_hash=parent_hash,
    )


_MUTATOR_DISPATCH: dict[str, Callable[[StrategySpec, random.Random], MutationResult]] = {
    'jitter_param': _mutate_jitter_param,
    'swap_ma_type': _mutate_swap_ma_type,
    'mutate_risk_stops': _mutate_risk_stops,
    'toggle_mtf_filter': _mutate_toggle_mtf_filter,
    'toggle_eod_flatten': _mutate_toggle_eod_flatten,
    'add_confirmation_filter': _mutate_add_confirmation_filter,
}


def mutate_spec(
    spec: StrategySpec,
    rng: random.Random | None = None,
    op: str | None = None,
) -> MutationResult:
    """Apply a typed AST or configuration mutation to ``spec``, returning a schema-valid spec."""
    local_rng = rng if rng is not None else random.Random()
    if op is not None:
        if op not in _MUTATOR_DISPATCH:
            supported = ', '.join(MUTATION_OPS)
            raise ValueError(f"Unknown mutation op '{op}'. Supported: {supported}")
        return _MUTATOR_DISPATCH[op](spec, local_rng)

    applicable: list[str] = ['mutate_risk_stops']
    if spec.params:
        applicable.append('jitter_param')
    if any(
        isinstance(node, IndicatorCallExpr) and node.name in MA_TYPES
        for expr in _all_spec_exprs(spec)
        for node in walk_expr(expr)
    ):
        applicable.append('swap_ma_type')
    if spec.timeframe.is_intraday:
        applicable.append('toggle_mtf_filter')
        applicable.append('toggle_eod_flatten')
    if spec.long_entry is not None or spec.short_entry is not None:
        applicable.append('add_confirmation_filter')

    chosen = local_rng.choice(applicable)
    return _MUTATOR_DISPATCH[chosen](spec, local_rng)


def _param_grid_values(pspec: ParamSpec) -> list[int | float | bool]:
    if pspec.type == 'bool':
        return [False, True]
    if pspec.type == 'int':
        lo = int(pspec.min) if pspec.min is not None else int(pspec.default)
        hi = int(pspec.max) if pspec.max is not None else int(pspec.default)
        step = (
            int(pspec.step)
            if pspec.step is not None and pspec.step >= 1
            else max(1, (hi - lo) // 4 or 1)
        )
        vals = list(range(lo, hi + 1, step))
        if int(pspec.default) not in vals:
            vals.append(int(pspec.default))
            vals.sort()
        return vals

    lo_f = float(pspec.min) if pspec.min is not None else float(pspec.default)
    hi_f = float(pspec.max) if pspec.max is not None else float(pspec.default)
    if math.isclose(lo_f, hi_f):
        return [float(pspec.default)]
    if pspec.step is not None and pspec.step > 0:
        n_steps = int(math.floor((hi_f - lo_f) / pspec.step)) + 1
        vals_f = [round(lo_f + i * pspec.step, 8) for i in range(min(n_steps, 50))]
    else:
        vals_f = [round(float(v), 8) for v in np.linspace(lo_f, hi_f, 5)]
    if not any(math.isclose(v, float(pspec.default), abs_tol=1e-9) for v in vals_f):
        vals_f.append(float(pspec.default))
        vals_f.sort()
    return vals_f


def _sample_random_param_value(pspec: ParamSpec, rng: random.Random) -> int | float | bool:
    if pspec.type == 'bool':
        return rng.choice([False, True])
    if pspec.type == 'int':
        vals = _param_grid_values(pspec)
        return rng.choice(vals)
    lo_f = float(pspec.min) if pspec.min is not None else float(pspec.default)
    hi_f = float(pspec.max) if pspec.max is not None else float(pspec.default)
    if math.isclose(lo_f, hi_f):
        return float(pspec.default)
    if pspec.step is not None and pspec.step > 0:
        return rng.choice(_param_grid_values(pspec))
    return round(rng.uniform(lo_f, hi_f), 8)


def _extract_score(summary: PerformanceSummary, metric: str) -> float:
    if not hasattr(summary, metric):
        raise ValueError(f"Unknown PerformanceSummary metric '{metric}'")
    val = getattr(summary, metric)
    if val is None or not isinstance(val, (int, float)) or isinstance(val, bool):
        return -float('inf')
    fval = float(val)
    return fval if math.isfinite(fval) else -float('inf')


class SearchEngine:
    """Ledger-integrated parameter search and evolutionary AST mutation search."""

    def __init__(
        self,
        engine: BacktestEngine,
        *,
        ledger: ExperimentLedger | None = None,
    ) -> None:
        self.engine = engine
        self.ledger = ledger

    def _evaluate_candidate(
        self,
        spec: StrategySpec,
        data: pd.DataFrame,
        *,
        params: dict[str, Any],
        metric: str,
        symbol: str,
        timeframe: Timeframe,
        execution: ExecutionConfig | None,
        mutation_op: str | None,
        description: str,
        parent_hash: str,
        parent_run_id: str | None = None,
    ) -> SearchCandidate:
        exec_cfg = (
            execution
            if execution is not None
            else ExecutionConfig(costs=spec.costs, session=spec.session, risk=spec.risk)
        )
        result = self.engine.run(
            spec,
            data,
            symbol=symbol,
            timeframe=timeframe,
            params=params or None,
            execution=exec_cfg,
        )
        score = _extract_score(result.summary, metric)

        run_id: str | None = None
        if self.ledger is not None:
            entry = LedgerEntry(
                parent_id=parent_run_id,
                strategy_name=spec.name,
                spec_hash=spec.content_hash(),
                hypothesis=description,
                mutation_op=mutation_op,
                symbol=symbol,
                timeframe=timeframe.value,
                stage='backtest',
                verdict='RECORDED',
                params=dict(params),
                is_summary=result.summary.model_dump(mode='json'),
                spec_yaml=spec.to_yaml(),
            )
            run_id = self.ledger.record(entry).run_id

        return SearchCandidate(
            spec=spec,
            params=dict(params),
            score=score,
            summary=result.summary,
            mutation_op=mutation_op,
            description=description,
            parent_hash=parent_hash,
            run_id=run_id,
        )

    def param_search(
        self,
        spec: StrategySpec,
        data: pd.DataFrame,
        *,
        mode: Literal['grid', 'random'] = 'grid',
        budget: int = 20,
        metric: str = 'sharpe_ratio',
        symbol: str = 'QQQ',
        timeframe: Timeframe | None = None,
        execution: ExecutionConfig | None = None,
        seed: int = 42,
    ) -> list[SearchCandidate]:
        """Search parameter combinations via grid or random sampling, sorted best-first."""
        if mode not in ('grid', 'random'):
            raise ValueError(f"Unsupported param_search mode '{mode}'. Expected 'grid' or 'random'")
        if budget < 1:
            raise ValueError(f'budget must be >= 1, got {budget}')

        tf = timeframe or spec.timeframe
        parent_hash = spec.content_hash()
        rng = random.Random(seed)

        param_names = sorted(spec.params)
        default_params = spec.default_params()
        param_combos: list[dict[str, Any]] = []

        if not param_names:
            param_combos = [{}]
        elif mode == 'grid':
            per_param = [_param_grid_values(spec.params[name]) for name in param_names]
            # Keep grid product manageable before striding to budget.
            total = 1
            for vals in per_param:
                total *= len(vals)
            if total <= budget:
                raw_combos = [
                    dict(zip(param_names, values)) for values in itertools.product(*per_param)
                ]
            else:
                # Subsample each axis evenly if product is huge, then stride to exact budget.
                max_axis = max(2, int(round(budget ** (1.0 / len(param_names)))) + 1)
                trimmed = []
                for vals in per_param:
                    if len(vals) <= max_axis:
                        trimmed.append(vals)
                    else:
                        idxs = np.linspace(0, len(vals) - 1, max_axis, dtype=int)
                        trimmed.append([vals[i] for i in sorted(set(idxs.tolist()))])
                full = [dict(zip(param_names, values)) for values in itertools.product(*trimmed)]
                if len(full) > budget:
                    idxs = np.linspace(0, len(full) - 1, budget, dtype=int)
                    raw_combos = [full[i] for i in sorted(set(idxs.tolist()))]
                else:
                    raw_combos = full

            param_combos.append(default_params)
            seen = {tuple(sorted(default_params.items()))}
            for combo in raw_combos:
                key = tuple(sorted(combo.items()))
                if key not in seen and len(param_combos) < budget:
                    seen.add(key)
                    param_combos.append(combo)
        else:
            param_combos.append(default_params)
            seen = {tuple(sorted(default_params.items()))}
            max_attempts = budget * 10
            attempts = 0
            while len(param_combos) < budget and attempts < max_attempts:
                attempts += 1
                combo = {
                    name: _sample_random_param_value(spec.params[name], rng) for name in param_names
                }
                key = tuple(sorted(combo.items()))
                if key not in seen:
                    seen.add(key)
                    param_combos.append(combo)

        candidates: list[SearchCandidate] = []
        for combo in param_combos:
            cand_spec = spec.with_params(**combo) if combo else spec
            candidate = self._evaluate_candidate(
                cand_spec,
                data,
                params=combo,
                metric=metric,
                symbol=symbol,
                timeframe=tf,
                execution=execution,
                mutation_op=f'param_search:{mode}',
                description=f'{mode} parameter candidate {combo}',
                parent_hash=parent_hash,
            )
            candidates.append(candidate)

        candidates.sort(key=lambda c: c.score, reverse=True)
        return candidates

    def mutate_search(
        self,
        spec: StrategySpec,
        data: pd.DataFrame,
        *,
        budget: int = 15,
        generations: int = 3,
        elite_k: int = 3,
        metric: str = 'sharpe_ratio',
        symbol: str = 'QQQ',
        timeframe: Timeframe | None = None,
        execution: ExecutionConfig | None = None,
        seed: int = 42,
    ) -> list[SearchCandidate]:
        """Run multi-generation evolutionary mutation search over DSL specs, sorted best-first."""
        if budget < 1:
            raise ValueError(f'budget must be >= 1, got {budget}')
        if generations < 1:
            raise ValueError(f'generations must be >= 1, got {generations}')
        if elite_k < 1:
            raise ValueError(f'elite_k must be >= 1, got {elite_k}')

        tf = timeframe or spec.timeframe
        rng = random.Random(seed)
        seen_hashes: set[str] = {spec.content_hash()}

        seed_candidate = self._evaluate_candidate(
            spec,
            data,
            params=spec.default_params(),
            metric=metric,
            symbol=symbol,
            timeframe=tf,
            execution=execution,
            mutation_op='seed',
            description='Initial seed strategy',
            parent_hash=spec.content_hash(),
        )
        all_candidates: list[SearchCandidate] = [seed_candidate]
        elites: list[SearchCandidate] = [seed_candidate]

        for gen in range(generations):
            remaining = budget - len(all_candidates)
            if remaining <= 0:
                break
            gens_left = generations - gen
            gen_quota = max(1, math.ceil(remaining / gens_left))

            for _ in range(min(gen_quota, remaining)):
                parent = rng.choice(elites)
                mutated: MutationResult | None = None
                for _attempt in range(5):
                    proposal = mutate_spec(parent.spec, rng=rng)
                    mutated = proposal
                    if proposal.spec.content_hash() not in seen_hashes:
                        break
                assert mutated is not None
                seen_hashes.add(mutated.spec.content_hash())

                candidate = self._evaluate_candidate(
                    mutated.spec,
                    data,
                    params=mutated.spec.default_params(),
                    metric=metric,
                    symbol=symbol,
                    timeframe=tf,
                    execution=execution,
                    mutation_op=mutated.mutation_op,
                    description=mutated.description,
                    parent_hash=mutated.parent_hash,
                    parent_run_id=parent.run_id,
                )
                all_candidates.append(candidate)

            elites = sorted(all_candidates, key=lambda c: c.score, reverse=True)[:elite_k]

        all_candidates.sort(key=lambda c: c.score, reverse=True)
        return all_candidates
