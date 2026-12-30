"""Core domain types, configuration schemas, and data validation helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

from quanteval.exceptions import DataError

US_EASTERN = 'America/New_York'
REQUIRED_OHLCV_COLUMNS: tuple[str, ...] = ('open', 'high', 'low', 'close', 'volume')
DEFAULT_UNIVERSE: tuple[str, ...] = ('QQQ', 'SPY')


class Timeframe(StrEnum):
    """Canonical supported US market bar intervals."""

    M1 = '1m'
    M5 = '5m'
    H1 = '1h'
    H4 = '4h'
    D1 = '1d'

    @property
    def minutes(self) -> int:
        return {
            Timeframe.M1: 1,
            Timeframe.M5: 5,
            Timeframe.H1: 60,
            Timeframe.H4: 240,
            Timeframe.D1: 390,
        }[self]

    @property
    def is_intraday(self) -> bool:
        return self is not Timeframe.D1

    @property
    def bars_per_rth_day(self) -> float:
        """Number of US RTH (09:30-16:00 ET = 390 min) bars per trading day."""
        return {
            Timeframe.M1: 390.0,
            Timeframe.M5: 78.0,
            Timeframe.H1: 7.0,  # 09:30, 10:30, 11:30, 12:30, 13:30, 14:30, 15:30
            Timeframe.H4: 2.0,  # 09:30-13:30, 13:30-16:00
            Timeframe.D1: 1.0,
        }[self]

    @property
    def bars_per_year(self) -> float:
        """Annualization factor assuming 252 US equity trading days per year."""
        return 252.0 * self.bars_per_rth_day

    @property
    def pine_timeframe(self) -> str:
        """TradingView Pine Script timeframe string."""
        return {
            Timeframe.M1: '1',
            Timeframe.M5: '5',
            Timeframe.H1: '60',
            Timeframe.H4: '240',
            Timeframe.D1: 'D',
        }[self]

    @property
    def pynecore_period(self) -> str:
        """PyneCore SymInfo period string."""
        return self.pine_timeframe

    @property
    def yfinance_interval(self) -> str:
        """yfinance interval string (4h is resampled from 1h)."""
        return {
            Timeframe.M1: '1m',
            Timeframe.M5: '5m',
            Timeframe.H1: '60m',
            Timeframe.H4: '60m',
            Timeframe.D1: '1d',
        }[self]

    @property
    def alpaca_timeframe(self) -> str:
        """Alpaca REST v2 timeframe string (1h/4h derive from 30Min for 09:30 ET anchoring)."""
        return {
            Timeframe.M1: '1Min',
            Timeframe.M5: '5Min',
            Timeframe.H1: '30Min',
            Timeframe.H4: '30Min',
            Timeframe.D1: '1Day',
        }[self]

    @classmethod
    def parse(cls, value: str | Timeframe) -> Timeframe:
        """Parse common aliases (e.g. '1min', '5m', '1hour', '4h', '1day', 'D')."""
        if isinstance(value, cls):
            return value
        normalized = value.strip().lower()
        aliases = {
            '1m': cls.M1,
            '1min': cls.M1,
            '1': cls.M1,
            '5m': cls.M5,
            '5min': cls.M5,
            '5': cls.M5,
            '1h': cls.H1,
            '1hr': cls.H1,
            '1hour': cls.H1,
            '60m': cls.H1,
            '60': cls.H1,
            '4h': cls.H4,
            '4hr': cls.H4,
            '4hour': cls.H4,
            '240m': cls.H4,
            '240': cls.H4,
            '1d': cls.D1,
            '1day': cls.D1,
            'd': cls.D1,
            'daily': cls.D1,
        }
        if normalized not in aliases:
            supported = ', '.join(tf.value for tf in cls)
            raise DataError(f"Unsupported timeframe '{value}'. Supported: {supported}")
        return aliases[normalized]


class Side(StrEnum):
    """Trade direction."""

    LONG = 'long'
    SHORT = 'short'


class ExitReason(StrEnum):
    """Reason a trade was closed."""

    SIGNAL = 'signal'
    REVERSE = 'reverse'
    STOP_LOSS = 'stop_loss'
    TAKE_PROFIT = 'take_profit'
    TRAILING_STOP = 'trailing_stop'
    EOD_FLATTEN = 'eod_flatten'
    END_OF_DATA = 'end_of_data'


class CostConfig(BaseModel):
    """US equity transaction cost and slippage configuration."""

    model_config = ConfigDict(extra='forbid')

    commission_per_share: float = Field(default=0.0, ge=0.0)
    commission_bps: float = Field(default=0.0, ge=0.0)
    slippage_bps: float = Field(default=1.0, ge=0.0)
    stop_slippage_mult: float = Field(default=1.0, ge=1.0, le=10.0)
    min_commission: float = Field(default=0.0, ge=0.0)

    @classmethod
    def retail_zero_commission(cls, slippage_bps: float = 1.0) -> CostConfig:
        """Zero-commission US retail broker with configurable slippage."""
        return cls(commission_per_share=0.0, commission_bps=0.0, slippage_bps=slippage_bps)

    @classmethod
    def ibkr_pro(cls, slippage_bps: float = 1.0) -> CostConfig:
        """IBKR Pro US equity tiered/fixed approximation ($0.005/share, $1 min)."""
        return cls(
            commission_per_share=0.005,
            commission_bps=0.0,
            slippage_bps=slippage_bps,
            min_commission=1.0,
        )

    @classmethod
    def schwab(
        cls,
        *,
        slippage_bps: float = 1.0,
        stop_slippage_mult: float = 2.0,
    ) -> CostConfig:
        """Charles Schwab online US stocks/ETFs ($0 commission, 2x stop slippage)."""
        return cls(
            commission_per_share=0.0,
            commission_bps=0.0,
            slippage_bps=slippage_bps,
            stop_slippage_mult=stop_slippage_mult,
            min_commission=0.0,
        )

    @classmethod
    def fosun(
        cls,
        *,
        slippage_bps: float = 1.0,
        stop_slippage_mult: float = 2.0,
    ) -> CostConfig:
        """Fosun Wealth HK online US stocks/ETFs (commission-waived promo tier).

        Combines $0.005/share platform fee ($0.99 min) + $0.003/share settlement fee
        ($0.008/share, $0.99 min per order) with 2x stop-order slippage.
        """
        return cls(
            commission_per_share=0.008,
            commission_bps=0.0,
            slippage_bps=slippage_bps,
            stop_slippage_mult=stop_slippage_mult,
            min_commission=0.99,
        )

    @classmethod
    def preset(
        cls,
        name: str,
        *,
        slippage_bps: float | None = None,
        stop_slippage_mult: float | None = None,
    ) -> CostConfig:
        """Return a named broker cost preset (``schwab`` or ``fosun``)."""
        key = name.strip().lower()
        factories = {
            'schwab': cls.schwab,
            'fosun': cls.fosun,
        }
        factory = factories.get(key)
        if factory is None:
            supported = ', '.join(sorted(factories))
            raise ValueError(f'Unknown cost preset {name!r}. Supported: {supported}')
        kwargs: dict[str, float] = {}
        if slippage_bps is not None:
            kwargs['slippage_bps'] = slippage_bps
        if stop_slippage_mult is not None:
            kwargs['stop_slippage_mult'] = stop_slippage_mult
        return factory(**kwargs)

    def scaled(self, factor: float) -> CostConfig:
        """Return a cost config with all fees and slippage scaled by ``factor``."""
        return CostConfig(
            commission_per_share=self.commission_per_share * factor,
            commission_bps=self.commission_bps * factor,
            slippage_bps=self.slippage_bps * factor,
            stop_slippage_mult=self.stop_slippage_mult,
            min_commission=self.min_commission * factor,
        )


class SessionConfig(BaseModel):
    """US equity market session rules (America/New_York RTH by default).

    ``flatten_eod`` uses the causal wall-clock ``rth_end - flatten_minutes_before_close``
    cutoff so FastBacktestEngine, Pine Script v6, and PyneCore match identically without
    requiring an exchange early-close holiday calendar.
    """

    model_config = ConfigDict(extra='forbid')

    timezone: str = US_EASTERN
    rth_only: bool = True
    rth_start: str = '09:30'
    rth_end: str = '16:00'
    entry_start: str | None = None
    entry_end: str | None = None
    flatten_eod: bool = False
    flatten_minutes_before_close: int = Field(default=5, ge=0, le=120)


class RiskConfig(BaseModel):
    """Position sizing and intrabar stop/target risk controls."""

    model_config = ConfigDict(extra='forbid')

    stop_loss_pct: float | None = Field(default=None, gt=0.0, lt=1.0)
    take_profit_pct: float | None = Field(default=None, gt=0.0)
    trailing_stop_pct: float | None = Field(default=None, gt=0.0, lt=1.0)
    stop_loss_atr_mult: float | None = Field(default=None, gt=0.0)
    take_profit_atr_mult: float | None = Field(default=None, gt=0.0)
    trailing_stop_atr_mult: float | None = Field(default=None, gt=0.0)
    atr_length: int = Field(default=14, ge=1, le=500)
    position_size_pct: float = Field(default=1.0, gt=0.0, le=2.0)
    allow_short: bool = True
    reverse_on_opposite: bool = True
    intrabar_fill_policy: Literal['conservative', 'optimistic'] = 'conservative'

    @model_validator(mode='after')
    def _validate_stop_exclusivity(self) -> RiskConfig:
        if self.stop_loss_pct is not None and self.stop_loss_atr_mult is not None:
            raise ValueError('Specify either stop_loss_pct or stop_loss_atr_mult, not both')
        if self.take_profit_pct is not None and self.take_profit_atr_mult is not None:
            raise ValueError('Specify either take_profit_pct or take_profit_atr_mult, not both')
        if self.trailing_stop_pct is not None and self.trailing_stop_atr_mult is not None:
            raise ValueError('Specify either trailing_stop_pct or trailing_stop_atr_mult, not both')
        return self


class ExecutionConfig(BaseModel):
    """Full execution configuration for backtest engines."""

    model_config = ConfigDict(extra='forbid')

    initial_capital: float = Field(default=100_000.0, gt=0.0)
    process_orders_on_close: bool = False
    risk_free_rate: float = Field(default=0.04, ge=0.0, le=0.25)
    costs: CostConfig = Field(default_factory=CostConfig)
    session: SessionConfig = Field(default_factory=SessionConfig)
    risk: RiskConfig = Field(default_factory=RiskConfig)


class Trade(BaseModel):
    """Single closed trade record."""

    model_config = ConfigDict(arbitrary_types_allowed=True, extra='forbid')

    trade_id: int
    symbol: str
    side: Side
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    entry_price: float
    exit_price: float
    raw_entry_price: float | None = None
    raw_exit_price: float | None = None
    qty: float
    gross_pnl: float
    commission: float
    slippage: float
    net_pnl: float
    return_pct: float
    bars_held: int
    duration_minutes: float
    exit_reason: ExitReason
    mfe_pct: float = 0.0
    mae_pct: float = 0.0


class PerformanceSummary(BaseModel):
    """Timeframe-aware quantitative performance summary."""

    model_config = ConfigDict(extra='forbid')

    total_return: float = 0.0
    cagr: float = 0.0
    annual_volatility: float = 0.0
    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0
    calmar_ratio: float = 0.0
    max_drawdown: float = 0.0
    max_drawdown_duration_bars: int = 0
    max_drawdown_duration_hours: float = 0.0
    profit_factor: float = 0.0
    expectancy: float = 0.0
    win_rate: float = 0.0
    avg_win_pct: float = 0.0
    avg_loss_pct: float = 0.0
    payoff_ratio: float = 0.0
    num_trades: int = 0
    long_trades: int = 0
    short_trades: int = 0
    avg_bars_held: float = 0.0
    avg_duration_minutes: float = 0.0
    exposure_pct: float = 0.0
    total_commission: float = 0.0
    total_slippage: float = 0.0
    benchmark_return: float | None = None
    alpha: float | None = None
    information_ratio: float | None = None
    bars_count: int = 0
    timeframe: Timeframe = Timeframe.D1


@dataclass
class BacktestResult:
    """Complete output of a single strategy backtest."""

    strategy_name: str
    symbol: str
    timeframe: Timeframe
    backend: str
    data: pd.DataFrame
    equity_curve: pd.Series
    returns: pd.Series
    positions: pd.Series
    trades: list[Trade]
    summary: PerformanceSummary
    benchmark_equity: pd.Series | None = None
    indicator_values: dict[str, pd.Series] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_report_dict(self) -> dict[str, Any]:
        """Serialize compact machine-readable summary for CLI/JSON/ledger."""
        return {
            'strategy_name': self.strategy_name,
            'symbol': self.symbol,
            'timeframe': self.timeframe.value,
            'backend': self.backend,
            'summary': self.summary.model_dump(mode='json'),
            'num_trades': len(self.trades),
            'metadata': self.metadata,
        }


class OptionOverlayConfig(BaseModel):
    """Configuration for synthetic directional option-payoff overlay."""

    model_config = ConfigDict(extra='forbid')

    target_delta: float = Field(default=0.60, gt=0.10, lt=0.95)
    dte: int = Field(default=14, ge=0, le=365)
    iv_mode: Literal['realized_vol', 'vix_series', 'fixed'] = 'realized_vol'
    fixed_iv: float = Field(default=0.22, gt=0.01, lt=3.0)
    rv_window: int = Field(default=20, ge=5, le=252)
    iv_multiplier: float = Field(default=1.15, gt=0.5, lt=3.0)
    risk_free_rate: float = Field(default=0.045, ge=0.0, le=0.25)
    dividend_yield: float = Field(default=0.008, ge=0.0, le=0.15)
    spread_bps: float = Field(default=50.0, ge=0.0)
    min_half_spread: float = Field(default=0.01, ge=0.0)
    commission_per_contract: float = Field(default=0.65, ge=0.0)
    max_risk_pct: float = Field(default=0.02, gt=0.001, le=0.5)
    contract_multiplier: int = Field(default=100, ge=1)
    min_option_price: float = Field(default=0.05, gt=0.0)

    @classmethod
    def for_broker(cls, broker: str, **overrides: Any) -> OptionOverlayConfig:
        """Return an ``OptionOverlayConfig`` with broker-calibrated per-contract fees.

        Supported brokers:
        - ``schwab``: $0.65/contract online US equity options
        - ``fosun``: $0.86/contract ($0.65 platform + $0.18 settlement + ~$0.025 ORF/CAT)
        """
        key = broker.strip().lower()
        defaults: dict[str, dict[str, Any]] = {
            'schwab': {'commission_per_contract': 0.65},
            'fosun': {'commission_per_contract': 0.86},
        }
        base = defaults.get(key)
        if base is None:
            supported = ', '.join(sorted(defaults))
            raise ValueError(f'Unknown broker preset {broker!r}. Supported: {supported}')
        merged = {**base, **overrides}
        return cls(**merged)


class OptionTrade(BaseModel):
    """Single simulated option trade mapped from an underlying directional trade."""

    model_config = ConfigDict(arbitrary_types_allowed=True, extra='forbid')

    trade_id: int
    symbol: str
    option_type: Literal['call', 'put']
    strike: float
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    entry_spot: float
    exit_spot: float
    entry_dte_days: float
    exit_dte_days: float
    entry_iv: float
    exit_iv: float
    entry_delta: float
    entry_premium: float
    exit_premium: float
    contracts: int
    capital_at_risk: float
    gross_pnl: float
    commission: float
    spread_cost: float
    net_pnl: float
    return_on_premium: float
    return_on_equity: float
    exit_reason: ExitReason


@dataclass
class OptionOverlayResult:
    """Side-by-side underlying and synthetic option simulation results."""

    config: OptionOverlayConfig
    underlying_result: BacktestResult
    option_trades: list[OptionTrade]
    option_equity_curve: pd.Series
    option_returns: pd.Series
    option_summary: PerformanceSummary
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_report_dict(self) -> dict[str, Any]:
        return {
            'config': self.config.model_dump(mode='json'),
            'underlying_summary': self.underlying_result.summary.model_dump(mode='json'),
            'option_summary': self.option_summary.model_dump(mode='json'),
            'num_option_trades': len(self.option_trades),
            'metadata': self.metadata,
        }


class ParityDiff(BaseModel):
    """Single trade or indicator mismatch identified during parity checks."""

    model_config = ConfigDict(extra='forbid')

    trade_index: int
    field: str
    reference_value: Any
    candidate_value: Any
    delta: float | None = None
    note: str = ''


class ParityReport(BaseModel):
    """Structured parity report comparing two execution engines or TradingView exports."""

    model_config = ConfigDict(extra='forbid')

    passed: bool
    reference_name: str
    candidate_name: str
    reference_trades: int
    candidate_trades: int
    matched_trades: int
    trade_count_match: bool
    timing_match_rate: float
    max_price_diff_bps: float
    net_return_diff: float
    diffs: list[ParityDiff] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


def validate_ohlcv_frame(df: pd.DataFrame, *, require_tz: bool = True) -> pd.DataFrame:
    """Validate and normalize a canonical US market OHLCV DataFrame.

    Ensures:
    - Non-empty ``DatetimeIndex`` sorted ascending with no duplicate timestamps.
    - Timezone normalized to ``America/New_York`` when ``require_tz=True``.
    - Lowercase columns ``('open', 'high', 'low', 'close', 'volume')`` as floats.
    """
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise DataError('OHLCV DataFrame must be non-empty')

    out = df.copy()
    out.columns = [str(c).strip().lower() for c in out.columns]

    if out.columns.duplicated().any():
        dupes = out.columns[out.columns.duplicated()].tolist()
        raise DataError(f'OHLCV DataFrame has duplicate columns: {dupes}')

    missing = [col for col in REQUIRED_OHLCV_COLUMNS if col not in out.columns]
    if missing:
        raise DataError(f'OHLCV DataFrame missing required columns: {missing}')

    if not isinstance(out.index, pd.DatetimeIndex):
        raise DataError('OHLCV DataFrame index must be a DatetimeIndex')

    if require_tz:
        if out.index.tz is None:
            out.index = out.index.tz_localize(US_EASTERN)
        else:
            out.index = out.index.tz_convert(US_EASTERN)

    out.index.name = 'timestamp'
    out = out.sort_index()
    if out.index.duplicated().any():
        out = out[~out.index.duplicated(keep='last')]

    for col in REQUIRED_OHLCV_COLUMNS:
        out[col] = pd.to_numeric(out[col], errors='coerce').astype(float)

    if out[list(REQUIRED_OHLCV_COLUMNS)].isna().any().any():
        out = out.dropna(subset=list(REQUIRED_OHLCV_COLUMNS))
        if out.empty:
            raise DataError('OHLCV DataFrame became empty after dropping NaN rows')

    return out
