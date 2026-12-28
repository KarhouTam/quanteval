"""QuantEval v2.0 — US equities & options RSI research and TradingView Pine v6 toolkit."""

__version__ = '2.0.0'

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
