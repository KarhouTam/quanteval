"""QuantEval v2.0 — US equities & options RSI research and TradingView Pine v6 toolkit."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

__version__ = '2.0.0'

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    'DataCatalog': ('quanteval.data', 'DataCatalog'),
    'IndicatorSpec': ('quanteval.dsl', 'IndicatorSpec'),
    'ParamSpec': ('quanteval.dsl', 'ParamSpec'),
    'StrategySpec': ('quanteval.dsl', 'StrategySpec'),
    'FastBacktestEngine': ('quanteval.engine', 'FastBacktestEngine'),
    'BlackScholesOptionOverlay': ('quanteval.options', 'BlackScholesOptionOverlay'),
    'PineV6Compiler': ('quanteval.pine', 'PineV6Compiler'),
    'PineV6Validator': ('quanteval.pine', 'PineV6Validator'),
    'PyneCoreBackend': ('quanteval.pine', 'PyneCoreBackend'),
    'PyneCoreCompiler': ('quanteval.pine', 'PyneCoreCompiler'),
    'TradingViewParityChecker': ('quanteval.pine', 'TradingViewParityChecker'),
    'generate_html_report': ('quanteval.reporting', 'generate_html_report'),
    'save_html_report': ('quanteval.reporting', 'save_html_report'),
    'ExperimentLedger': ('quanteval.rsi', 'ExperimentLedger'),
    'GateConfig': ('quanteval.rsi', 'GateConfig'),
    'PromotionPipeline': ('quanteval.rsi', 'PromotionPipeline'),
    'SearchEngine': ('quanteval.rsi', 'SearchEngine'),
    'BacktestResult': ('quanteval.types', 'BacktestResult'),
    'CostConfig': ('quanteval.types', 'CostConfig'),
    'ExecutionConfig': ('quanteval.types', 'ExecutionConfig'),
    'ExitReason': ('quanteval.types', 'ExitReason'),
    'OptionOverlayConfig': ('quanteval.types', 'OptionOverlayConfig'),
    'OptionOverlayResult': ('quanteval.types', 'OptionOverlayResult'),
    'ParityReport': ('quanteval.types', 'ParityReport'),
    'PerformanceSummary': ('quanteval.types', 'PerformanceSummary'),
    'RiskConfig': ('quanteval.types', 'RiskConfig'),
    'SessionConfig': ('quanteval.types', 'SessionConfig'),
    'Side': ('quanteval.types', 'Side'),
    'Timeframe': ('quanteval.types', 'Timeframe'),
    'Trade': ('quanteval.types', 'Trade'),
}

if TYPE_CHECKING:
    from quanteval.data import DataCatalog
    from quanteval.dsl import IndicatorSpec, ParamSpec, StrategySpec
    from quanteval.engine import FastBacktestEngine
    from quanteval.options import BlackScholesOptionOverlay
    from quanteval.pine import (
        PineV6Compiler,
        PineV6Validator,
        PyneCoreBackend,
        PyneCoreCompiler,
        TradingViewParityChecker,
    )
    from quanteval.reporting import generate_html_report, save_html_report
    from quanteval.rsi import ExperimentLedger, GateConfig, PromotionPipeline, SearchEngine
    from quanteval.types import (
        BacktestResult,
        CostConfig,
        ExecutionConfig,
        ExitReason,
        OptionOverlayConfig,
        OptionOverlayResult,
        ParityReport,
        PerformanceSummary,
        RiskConfig,
        SessionConfig,
        Side,
        Timeframe,
        Trade,
    )

__all__ = [
    '__version__',
    'BacktestResult',
    'BlackScholesOptionOverlay',
    'CostConfig',
    'DataCatalog',
    'ExecutionConfig',
    'ExitReason',
    'ExperimentLedger',
    'FastBacktestEngine',
    'GateConfig',
    'IndicatorSpec',
    'OptionOverlayConfig',
    'OptionOverlayResult',
    'ParamSpec',
    'ParityReport',
    'PerformanceSummary',
    'PineV6Compiler',
    'PineV6Validator',
    'PromotionPipeline',
    'PyneCoreBackend',
    'PyneCoreCompiler',
    'RiskConfig',
    'SearchEngine',
    'SessionConfig',
    'Side',
    'StrategySpec',
    'Timeframe',
    'Trade',
    'TradingViewParityChecker',
    'generate_html_report',
    'save_html_report',
]


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
    mod_name, attr_name = target
    value = getattr(importlib.import_module(mod_name), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
