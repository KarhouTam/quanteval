"""Registry for library specs and custom Python/PyneCore escape-hatch components."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import pandas as pd
import yaml

from quanteval.dsl.spec import IndicatorSpec, StrategySpec
from quanteval.exceptions import DSLError

CustomIndicatorFn = Callable[[pd.DataFrame, dict[str, Any]], pd.Series | dict[str, pd.Series]]


def default_library_dir() -> Path | None:
    """Resolve QuantEval's built-in ``library/`` directory if available."""
    env_dir = os.environ.get('QUANTEVAL_LIBRARY_DIR')
    if env_dir:
        candidate = Path(env_dir).expanduser()
        if candidate.is_dir():
            return candidate
    repo_candidate = Path(__file__).resolve().parents[3] / 'library'
    if repo_candidate.is_dir():
        return repo_candidate
    return None


@dataclass(frozen=True)
class RegisteredCustomIndicator:
    """Custom Python indicator paired with an optional Pine Script v6 snippet."""

    name: str
    fn: CustomIndicatorFn
    pine_template: str | None = None
    description: str = ''


class ComponentRegistry:
    """Central registry for YAML IndicatorSpecs, StrategySpecs, and custom indicators."""

    def __init__(self, *, auto_load_builtin: bool = False) -> None:
        self._indicators: dict[str, IndicatorSpec] = {}
        self._strategies: dict[str, StrategySpec] = {}
        self._custom_indicators: dict[str, RegisteredCustomIndicator] = {}
        self._indicator_paths: dict[str, Path] = {}
        self._strategy_paths: dict[str, Path] = {}
        self._auto_load_builtin = auto_load_builtin
        self._builtin_loaded = False

    def _ensure_loaded(self) -> None:
        if self._auto_load_builtin and not self._builtin_loaded:
            self._builtin_loaded = True
            lib_dir = default_library_dir()
            if lib_dir is not None:
                self.load_directory(lib_dir, overwrite=False)

    def register_indicator(self, spec: IndicatorSpec, *, path: str | Path | None = None) -> None:
        from quanteval.indicators.primitives import BUILTIN_INDICATORS

        if spec.name.strip().lower() in BUILTIN_INDICATORS:
            raise DSLError(f"IndicatorSpec name '{spec.name}' collides with a built-in primitive")
        self._indicators[spec.name] = spec
        if path is not None:
            self._indicator_paths[spec.name] = Path(path)
        else:
            self._indicator_paths.pop(spec.name, None)

    def register_strategy(self, spec: StrategySpec, *, path: str | Path | None = None) -> None:
        self._strategies[spec.name] = spec
        if path is not None:
            self._strategy_paths[spec.name] = Path(path)
        else:
            self._strategy_paths.pop(spec.name, None)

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
        self._ensure_loaded()
        if name not in self._indicators:
            raise DSLError(f"IndicatorSpec '{name}' is not registered")
        return self._indicators[name]

    def get_strategy(self, name: str) -> StrategySpec:
        self._ensure_loaded()
        if name not in self._strategies:
            raise DSLError(f"StrategySpec '{name}' is not registered")
        return self._strategies[name]

    def get_indicator_path(self, name: str) -> Path | None:
        self._ensure_loaded()
        return self._indicator_paths.get(name)

    def get_strategy_path(self, name: str) -> Path | None:
        self._ensure_loaded()
        return self._strategy_paths.get(name)

    def get_custom_indicator(self, name: str) -> RegisteredCustomIndicator:
        if name not in self._custom_indicators:
            raise DSLError(f"Custom indicator '{name}' is not registered")
        return self._custom_indicators[name]

    def has_indicator(self, name: str) -> bool:
        self._ensure_loaded()
        return name in self._indicators

    def has_strategy(self, name: str) -> bool:
        self._ensure_loaded()
        return name in self._strategies

    def has_custom_indicator(self, name: str) -> bool:
        return name in self._custom_indicators

    def list_indicators(self) -> list[str]:
        self._ensure_loaded()
        return sorted(self._indicators.keys())

    def list_strategies(self) -> list[str]:
        self._ensure_loaded()
        return sorted(self._strategies.keys())

    def list_custom_indicators(self) -> list[str]:
        return sorted(self._custom_indicators.keys())

    def load_directory(self, directory: str | Path, *, overwrite: bool = True) -> dict[str, int]:
        """Load all *.yaml / *.yml / *.json indicator and strategy specs from a directory."""
        root = Path(directory)
        counts = {'indicators': 0, 'strategies': 0}
        if not root.exists():
            return counts
        for path in sorted(root.rglob('*')):
            if path.suffix.lower() not in {'.yaml', '.yml', '.json'} or not path.is_file():
                continue
            text = path.read_text(encoding='utf-8')
            raw = json.loads(text) if path.suffix.lower() == '.json' else yaml.safe_load(text)
            if not isinstance(raw, dict):
                continue
            kind = raw.get('kind')
            if kind is None:
                if 'outputs' in raw:
                    kind = 'indicator'
                elif 'long_entry' in raw or 'short_entry' in raw:
                    kind = 'strategy'
                elif 'escape_hatch' in raw:
                    kind = 'strategy' if ('timeframe' in raw or 'symbols' in raw) else 'indicator'
            if kind == 'indicator':
                spec = IndicatorSpec.model_validate(raw)
                if overwrite or spec.name not in self._indicators:
                    self.register_indicator(spec, path=path)
                    counts['indicators'] += 1
            elif kind == 'strategy':
                spec = StrategySpec.model_validate(raw)
                if overwrite or spec.name not in self._strategies:
                    self.register_strategy(spec, path=path)
                    counts['strategies'] += 1
        return counts


DEFAULT_REGISTRY = ComponentRegistry(auto_load_builtin=True)


def load_builtin_library(
    registry: ComponentRegistry | None = None,
    directory: str | Path | None = None,
) -> dict[str, int]:
    """Load built-in library specs without overwriting already-registered specs."""
    target = registry if registry is not None else DEFAULT_REGISTRY
    lib_dir = Path(directory) if directory is not None else default_library_dir()
    if lib_dir is None:
        return {'indicators': 0, 'strategies': 0}
    counts = target.load_directory(lib_dir, overwrite=False)
    if directory is None:
        target._builtin_loaded = True
    return counts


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
