"""Pydantic v2 specifications for composable indicators and strategies."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from quanteval.dsl.expr import Expr, IndicatorCallExpr, MTFExpr, ParamRefExpr, RefExpr, walk_expr
from quanteval.exceptions import DSLError
from quanteval.types import CostConfig, RiskConfig, SessionConfig, Timeframe

if TYPE_CHECKING:
    from quanteval.dsl.registry import ComponentRegistry


class ParamSpec(BaseModel):
    """Typed tunable parameter declaration (maps to Pine input.* and PyneCore inputs)."""

    model_config = ConfigDict(extra='forbid')

    type: Literal['int', 'float', 'bool']
    default: int | float | bool
    min: float | None = None
    max: float | None = None
    step: float | None = None
    description: str = ''

    @model_validator(mode='after')
    def _validate_bounds(self) -> ParamSpec:
        if self.type == 'bool':
            if not isinstance(self.default, bool):
                raise ValueError('bool ParamSpec default must be a bool')
            return self
        if isinstance(self.default, bool):
            raise ValueError(f'{self.type} ParamSpec default cannot be a bool')
        if self.type == 'int' and not isinstance(self.default, int):
            raise ValueError('int ParamSpec default must be an int')
        if self.min is not None and self.default < self.min:
            raise ValueError(f'default {self.default} < min {self.min}')
        if self.max is not None and self.default > self.max:
            raise ValueError(f'default {self.default} > max {self.max}')
        if self.min is not None and self.max is not None and self.min > self.max:
            raise ValueError(f'min {self.min} > max {self.max}')
        return self

    def coerce(self, value: Any) -> int | float | bool:
        """Coerce and validate a runtime override value."""
        if self.type == 'bool':
            if not isinstance(value, bool):
                raise DSLError(f'Expected bool, got {type(value).__name__}')
            return value
        if isinstance(value, bool):
            raise DSLError(f'Expected {self.type}, got bool')
        try:
            coerced: int | float = int(value) if self.type == 'int' else float(value)
        except (TypeError, ValueError) as exc:
            raise DSLError(
                f'Expected scalar {self.type} parameter value, got {type(value).__name__}'
            ) from exc
        if self.min is not None and coerced < self.min:
            raise DSLError(f'Parameter value {coerced} < min {self.min}')
        if self.max is not None and coerced > self.max:
            raise DSLError(f'Parameter value {coerced} > max {self.max}')
        return coerced


class EscapeHatchSpec(BaseModel):
    """Custom code escape hatch for ideas beyond the declarative DSL.

    Supports either:
    - ``kind='pynecore'``: a `@pyne` Python script executed directly by PyneCoreBackend
      plus an optional paired Pine Script v6 snippet.
    - ``kind='python'``: a registered custom Python callable + paired Pine v6 template.
    """

    model_config = ConfigDict(extra='forbid')

    kind: Literal['pynecore', 'python']
    registry_name: str | None = None
    pyne_code: str | None = None
    pyne_path: str | None = None
    pine_code: str | None = None
    description: str = ''

    @model_validator(mode='after')
    def _validate_payload(self) -> EscapeHatchSpec:
        if self.kind == 'pynecore' and not (self.pyne_code or self.pyne_path):
            raise ValueError('pynecore escape hatch requires pyne_code or pyne_path')
        if self.kind == 'python' and not self.registry_name:
            raise ValueError('python escape hatch requires registry_name')
        return self


def _validate_expr_references(
    *,
    params: dict[str, ParamSpec],
    lets: dict[str, Expr],
    root_exprs: list[Expr],
    base_timeframe: Timeframe | None = None,
) -> None:
    """Validate param references, acyclic ordered let bindings, and strictly higher MTFs."""
    defined_lets: set[str] = set()
    for let_name, let_expr in lets.items():
        for node in walk_expr(let_expr):
            if isinstance(node, ParamRefExpr) and node.name not in params:
                raise DSLError(f"Unknown parameter '{node.name}' referenced in let '{let_name}'")
            if isinstance(node, RefExpr) and node.name not in defined_lets:
                raise DSLError(
                    f"Let '{let_name}' references undefined or forward let '{node.name}'"
                )
            if isinstance(node, MTFExpr):
                for inner in walk_expr(node.expr):
                    if (
                        isinstance(inner, IndicatorCallExpr)
                        and inner.name.strip().lower() == 'tod_avg'
                    ):
                        raise DSLError(
                            "Intraday primitive 'tod_avg' is not supported inside MTFExpr"
                        )
                if base_timeframe is not None and node.timeframe.minutes <= base_timeframe.minutes:
                    raise DSLError(
                        f"MTF timeframe '{node.timeframe.value}' must be strictly higher than "
                        f"base timeframe '{base_timeframe.value}'"
                    )
        defined_lets.add(let_name)

    for expr in root_exprs:
        for node in walk_expr(expr):
            if isinstance(node, ParamRefExpr) and node.name not in params:
                raise DSLError(f"Unknown parameter '{node.name}' referenced in expression")
            if isinstance(node, RefExpr) and node.name not in defined_lets:
                raise DSLError(f"Expression references undefined let '{node.name}'")
            if isinstance(node, MTFExpr):
                for inner in walk_expr(node.expr):
                    if (
                        isinstance(inner, IndicatorCallExpr)
                        and inner.name.strip().lower() == 'tod_avg'
                    ):
                        raise DSLError(
                            "Intraday primitive 'tod_avg' is not supported inside MTFExpr"
                        )
                if base_timeframe is not None and node.timeframe.minutes <= base_timeframe.minutes:
                    raise DSLError(
                        f"MTF timeframe '{node.timeframe.value}' must be strictly higher than "
                        f"base timeframe '{base_timeframe.value}'"
                    )


class IndicatorSpec(BaseModel):
    """Serializable specification for a reusable composable indicator."""

    model_config = ConfigDict(extra='forbid')

    schema_version: Literal['2.0'] = '2.0'
    kind: Literal['indicator'] = 'indicator'
    name: str = Field(min_length=1, pattern=r'^[A-Za-z_][A-Za-z0-9_\- ]*$')
    description: str = ''
    overlay: bool = True
    params: dict[str, ParamSpec] = Field(default_factory=dict)
    lets: dict[str, Expr] = Field(default_factory=dict)
    outputs: dict[str, Expr] = Field(default_factory=dict)
    escape_hatch: EscapeHatchSpec | None = None
    tags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode='after')
    def _validate_indicator(self) -> IndicatorSpec:
        if not self.outputs and self.escape_hatch is None:
            raise ValueError('IndicatorSpec requires at least one output or an escape_hatch')
        try:
            _validate_expr_references(
                params=self.params,
                lets=self.lets,
                root_exprs=list(self.outputs.values()),
            )
        except DSLError as exc:
            raise ValueError(str(exc)) from exc
        return self

    def default_params(self) -> dict[str, int | float | bool]:
        return {k: v.default for k, v in self.params.items()}

    def content_hash(self) -> str:
        payload = json.dumps(self.model_dump(mode='json'), sort_keys=True, separators=(',', ':'))
        return hashlib.sha256(payload.encode('utf-8')).hexdigest()[:16]

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.model_dump(mode='json', exclude_none=True), sort_keys=False)

    def to_json(self, indent: int = 2) -> str:
        return self.model_dump_json(indent=indent, exclude_none=True)

    @classmethod
    def from_yaml(cls, text: str) -> IndicatorSpec:
        raw = yaml.safe_load(text)
        if not isinstance(raw, dict):
            raise DSLError('IndicatorSpec YAML must deserialize to a mapping')
        return cls.model_validate(raw)

    @classmethod
    def from_json(cls, text: str) -> IndicatorSpec:
        return cls.model_validate_json(text)

    @classmethod
    def load(cls, path: str | Path) -> IndicatorSpec:
        file_path = Path(path)
        text = file_path.read_text(encoding='utf-8')
        if file_path.suffix.lower() == '.json':
            return cls.from_json(text)
        return cls.from_yaml(text)

    def save(self, path: str | Path) -> Path:
        file_path = Path(path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        content = self.to_json() if file_path.suffix.lower() == '.json' else self.to_yaml()
        file_path.write_text(content, encoding='utf-8')
        return file_path


class StrategySpec(BaseModel):
    """Serializable specification for a composable TradingView-compatible strategy."""

    model_config = ConfigDict(extra='forbid')

    schema_version: Literal['2.0'] = '2.0'
    kind: Literal['strategy'] = 'strategy'
    name: str = Field(min_length=1, pattern=r'^[A-Za-z_][A-Za-z0-9_\- ]*$')
    description: str = ''
    symbols: list[str] = Field(default_factory=lambda: ['QQQ', 'SPY'])
    timeframe: Timeframe = Timeframe.M5
    params: dict[str, ParamSpec] = Field(default_factory=dict)
    indicators: dict[str, IndicatorSpec] = Field(default_factory=dict)
    lets: dict[str, Expr] = Field(default_factory=dict)
    long_entry: Expr | None = None
    long_exit: Expr | None = None
    short_entry: Expr | None = None
    short_exit: Expr | None = None
    plots: dict[str, Expr] = Field(default_factory=dict)
    risk: RiskConfig = Field(default_factory=RiskConfig)
    session: SessionConfig = Field(default_factory=SessionConfig)
    costs: CostConfig = Field(default_factory=CostConfig)
    escape_hatch: EscapeHatchSpec | None = None
    tags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode='after')
    def _validate_strategy(self) -> StrategySpec:
        if self.escape_hatch is None and self.long_entry is None and self.short_entry is None:
            raise ValueError('StrategySpec requires long_entry, short_entry, or an escape_hatch')
        roots = [
            expr
            for expr in (
                self.long_entry,
                self.long_exit,
                self.short_entry,
                self.short_exit,
                *self.plots.values(),
            )
            if expr is not None
        ]
        try:
            _validate_expr_references(
                params=self.params,
                lets=self.lets,
                root_exprs=roots,
                base_timeframe=self.timeframe,
            )
        except DSLError as exc:
            raise ValueError(str(exc)) from exc
        return self

    def default_params(self) -> dict[str, int | float | bool]:
        return {k: v.default for k, v in self.params.items()}

    def resolve_params(
        self, overrides: dict[str, Any] | None = None
    ) -> dict[str, int | float | bool]:
        """Merge runtime parameter overrides with validated defaults."""
        resolved = self.default_params()
        if not overrides:
            return resolved
        for key, value in overrides.items():
            if key not in self.params:
                raise DSLError(f"Unknown parameter override '{key}' for strategy '{self.name}'")
            resolved[key] = self.params[key].coerce(value)
        return resolved

    def with_params(self, **overrides: Any) -> StrategySpec:
        """Return a deep copy with parameter defaults updated to ``overrides``."""
        data = self.model_dump(mode='python')
        for key, value in overrides.items():
            if key not in self.params:
                raise DSLError(f"Unknown parameter '{key}' for strategy '{self.name}'")
            coerced = self.params[key].coerce(value)
            data['params'][key]['default'] = coerced
        return StrategySpec.model_validate(data)

    def referenced_timeframes(self, registry: ComponentRegistry | None = None) -> list[Timeframe]:
        """Return sorted unique higher timeframes referenced directly or via indicators."""
        if registry is None:
            from quanteval.dsl.registry import DEFAULT_REGISTRY

            active_registry: ComponentRegistry | None = DEFAULT_REGISTRY
        else:
            active_registry = registry

        tfs: set[Timeframe] = set()
        visited_indicators: set[str] = set()

        def _scan_exprs(exprs: list[Expr]) -> None:
            for expr in exprs:
                for node in walk_expr(expr):
                    if isinstance(node, MTFExpr):
                        tfs.add(node.timeframe)
                    elif isinstance(node, IndicatorCallExpr):
                        ind_name = node.name
                        if ind_name in visited_indicators:
                            continue
                        ind_spec: IndicatorSpec | None = None
                        if ind_name in self.indicators:
                            ind_spec = self.indicators[ind_name]
                        elif active_registry is not None and active_registry.has_indicator(
                            ind_name
                        ):
                            ind_spec = active_registry.get_indicator(ind_name)
                        if ind_spec is not None:
                            visited_indicators.add(ind_name)
                            _scan_exprs([*ind_spec.lets.values(), *ind_spec.outputs.values()])

        all_exprs = [
            *self.lets.values(),
            *[
                e
                for e in (
                    self.long_entry,
                    self.long_exit,
                    self.short_entry,
                    self.short_exit,
                    *self.plots.values(),
                )
                if e is not None
            ],
        ]
        _scan_exprs(all_exprs)
        return sorted(tfs, key=lambda tf: tf.minutes)

    def content_hash(self) -> str:
        payload = json.dumps(self.model_dump(mode='json'), sort_keys=True, separators=(',', ':'))
        return hashlib.sha256(payload.encode('utf-8')).hexdigest()[:16]

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.model_dump(mode='json', exclude_none=True), sort_keys=False)

    def to_json(self, indent: int = 2) -> str:
        return self.model_dump_json(indent=indent, exclude_none=True)

    @classmethod
    def from_yaml(cls, text: str) -> StrategySpec:
        raw = yaml.safe_load(text)
        if not isinstance(raw, dict):
            raise DSLError('StrategySpec YAML must deserialize to a mapping')
        return cls.model_validate(raw)

    @classmethod
    def from_json(cls, text: str) -> StrategySpec:
        return cls.model_validate_json(text)

    @classmethod
    def load(cls, path: str | Path) -> StrategySpec:
        file_path = Path(path)
        text = file_path.read_text(encoding='utf-8')
        if file_path.suffix.lower() == '.json':
            return cls.from_json(text)
        return cls.from_yaml(text)

    def save(self, path: str | Path) -> Path:
        file_path = Path(path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        content = self.to_json() if file_path.suffix.lower() == '.json' else self.to_yaml()
        file_path.write_text(content, encoding='utf-8')
        return file_path
