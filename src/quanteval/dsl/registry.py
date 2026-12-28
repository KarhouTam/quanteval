"""Registry for library specs and custom Python/PyneCore escape-hatch components."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from quanteval.dsl.spec import IndicatorSpec, StrategySpec
from quanteval.exceptions import DSLError

CustomIndicatorFn = Callable[[pd.DataFrame, dict[str, Any]], pd.Series | dict[str, pd.Series]]


@dataclass(frozen=True)
class RegisteredCustomIndicator:
    """Custom Python indicator paired with an optional Pine Script v6 snippet."""

    name: str
    fn: CustomIndicatorFn
    pine_template: str | None = None
    description: str = ''


class ComponentRegistry:
    """Central registry for YAML IndicatorSpecs, StrategySpecs, and custom indicators."""

    def __init__(self) -> None:
        self._indicators: dict[str, IndicatorSpec] = {}
        self._strategies: dict[str, StrategySpec] = {}
        self._custom_indicators: dict[str, RegisteredCustomIndicator] = {}

    def register_indicator(self, spec: IndicatorSpec) -> None:
        self._indicators[spec.name] = spec

    def register_strategy(self, spec: StrategySpec) -> None:
        self._strategies[spec.name] = spec

    def register_custom_indicator(
        self,
        name: str,
        fn: CustomIndicatorFn,
        *,
        pine_template: str | None = None,
        description: str = '',
    ) -> None:
        self._custom_indicators[name] = RegisteredCustomIndicator(
            name=name, fn=fn, pine_template=pine_template, description=description
        )

    def get_indicator(self, name: str) -> IndicatorSpec:
        if name not in self._indicators:
            raise DSLError(f"IndicatorSpec '{name}' is not registered")
        return self._indicators[name]

    def get_strategy(self, name: str) -> StrategySpec:
        if name not in self._strategies:
            raise DSLError(f"StrategySpec '{name}' is not registered")
        return self._strategies[name]

    def get_custom_indicator(self, name: str) -> RegisteredCustomIndicator:
        if name not in self._custom_indicators:
            raise DSLError(f"Custom indicator '{name}' is not registered")
        return self._custom_indicators[name]

    def has_indicator(self, name: str) -> bool:
        return name in self._indicators

    def has_custom_indicator(self, name: str) -> bool:
        return name in self._custom_indicators

    def list_indicators(self) -> list[str]:
        return sorted(self._indicators.keys())

    def list_strategies(self) -> list[str]:
        return sorted(self._strategies.keys())

    def list_custom_indicators(self) -> list[str]:
        return sorted(self._custom_indicators.keys())

    def load_directory(self, directory: str | Path) -> dict[str, int]:
        """Load all *.yaml / *.yml / *.json indicator and strategy specs from a directory."""
        root = Path(directory)
        counts = {'indicators': 0, 'strategies': 0}
        if not root.exists():
            return counts
        for path in sorted(root.rglob('*')):
            if path.suffix.lower() not in {'.yaml', '.yml', '.json'} or not path.is_file():
                continue
            text = path.read_text(encoding='utf-8')
            if '"kind": "indicator"' in text or 'kind: indicator' in text:
                self.register_indicator(IndicatorSpec.load(path))
                counts['indicators'] += 1
            elif '"kind": "strategy"' in text or 'kind: strategy' in text:
                self.register_strategy(StrategySpec.load(path))
                counts['strategies'] += 1
        return counts


DEFAULT_REGISTRY = ComponentRegistry()


def register_custom_indicator(
    name: str, *, pine_template: str | None = None, description: str = ''
) -> Callable[[CustomIndicatorFn], CustomIndicatorFn]:
    """Decorator to register a custom Python indicator in DEFAULT_REGISTRY."""

    def _decorator(fn: CustomIndicatorFn) -> CustomIndicatorFn:
        DEFAULT_REGISTRY.register_custom_indicator(
            name, fn, pine_template=pine_template, description=description
        )
        return fn

    return _decorator
