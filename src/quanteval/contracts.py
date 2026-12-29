"""Shared interface contracts (Protocols) decoupling QuantEval v2.0 subsystems."""

from __future__ import annotations

from datetime import date
from typing import Any, Protocol, runtime_checkable

import pandas as pd

from quanteval.dsl.spec import IndicatorSpec, StrategySpec
from quanteval.types import (
    BacktestResult,
    ExecutionConfig,
    OptionOverlayConfig,
    OptionOverlayResult,
    ParityReport,
    Timeframe,
)


@runtime_checkable
class MarketCalendarProvider(Protocol):
    """Protocol for US market early-close session calendars."""

    name: str

    def early_closes(self, start: date, end: date) -> dict[date, str]:
        """Return ``{date: 'HH:MM'}`` ET close times for early-close sessions in ``[start, end]``."""
        ...


@runtime_checkable
class MarketDataProvider(Protocol):
    """Protocol for pluggable US market OHLCV data providers."""

    name: str

    def fetch(
        self,
        symbol: str,
        timeframe: Timeframe,
        start: str | pd.Timestamp | None = None,
        end: str | pd.Timestamp | None = None,
    ) -> pd.DataFrame:
        """Fetch canonical US/Eastern OHLCV DataFrame for ``symbol`` and ``timeframe``."""
        ...


@runtime_checkable
class BacktestEngine(Protocol):
    """Protocol for strategy backtest execution backends (FastEngine, PyneCoreBackend)."""

    name: str

    def run(
        self,
        spec: StrategySpec,
        data: pd.DataFrame,
        *,
        symbol: str = 'QQQ',
        timeframe: Timeframe | None = None,
        params: dict[str, Any] | None = None,
        execution: ExecutionConfig | None = None,
        htf_data: dict[Timeframe, pd.DataFrame] | None = None,
        benchmark_data: pd.DataFrame | None = None,
    ) -> BacktestResult:
        """Execute ``spec`` on ``data`` and return a complete BacktestResult."""
        ...


@runtime_checkable
class OptionModel(Protocol):
    """Protocol for option payoff overlays (synthetic Black-Scholes or historical chains)."""

    name: str

    def simulate(
        self,
        underlying_result: BacktestResult,
        config: OptionOverlayConfig | None = None,
        *,
        iv_series: pd.Series | None = None,
    ) -> OptionOverlayResult:
        """Simulate option trades mapped from an underlying directional BacktestResult."""
        ...


@runtime_checkable
class ParityVerifier(Protocol):
    """Protocol for verifying trade/metric parity between two execution backends."""

    def verify(
        self,
        spec: StrategySpec,
        data: pd.DataFrame,
        *,
        symbol: str = 'QQQ',
        timeframe: Timeframe | None = None,
        params: dict[str, Any] | None = None,
        execution: ExecutionConfig | None = None,
        fast_result: BacktestResult | None = None,
    ) -> ParityReport:
        """Compare candidate execution against reference (PyneCore or TradingView export)."""
        ...


@runtime_checkable
class ScriptCompiler(Protocol):
    """Protocol for deterministic DSL -> Pine Script v6 / PyneCore compilers."""

    def compile_strategy(
        self,
        spec: StrategySpec,
        *,
        mode: str = 'strategy',
    ) -> str:
        """Compile a StrategySpec into target script source code."""
        ...

    def compile_indicator(self, spec: IndicatorSpec) -> str:
        """Compile an IndicatorSpec into target script source code."""
        ...
