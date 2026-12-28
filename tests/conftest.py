"""Shared deterministic US market OHLCV fixtures for QuantEval v2.0 tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quanteval.dsl import ParamSpec, StrategySpec, close, mtf, param, ref, ta
from quanteval.types import US_EASTERN, CostConfig, RiskConfig, SessionConfig, Timeframe


def make_us_rth_bars(
    *,
    days: int = 10,
    timeframe: Timeframe = Timeframe.M5,
    start_date: str = '2025-01-06',
    start_price: float = 500.0,
    seed: int = 42,
    drift: float = 0.0001,
    volatility: float = 0.0025,
) -> pd.DataFrame:
    """Generate deterministic US RTH (09:30-16:00 America/New_York) OHLCV bars."""
    rng = np.random.default_rng(seed)
    business_days = pd.bdate_range(start=start_date, periods=days, tz=US_EASTERN)

    timestamps: list[pd.Timestamp] = []
    if timeframe == Timeframe.D1:
        timestamps = [d.replace(hour=9, minute=30) for d in business_days]
    elif timeframe == Timeframe.H4:
        for d in business_days:
            timestamps.append(d.replace(hour=9, minute=30))
            timestamps.append(d.replace(hour=13, minute=30))
    elif timeframe == Timeframe.H1:
        for d in business_days:
            for hour in range(9, 16):
                timestamps.append(d.replace(hour=hour, minute=30))
    else:
        step = timeframe.minutes
        for d in business_days:
            session_start = d.replace(hour=9, minute=30)
            n_bars = 390 // step
            for i in range(n_bars):
                timestamps.append(session_start + pd.Timedelta(minutes=i * step))

    n = len(timestamps)
    wave = 0.0018 * np.sin(np.linspace(0, 6 * np.pi, n))
    shocks = rng.normal(drift, volatility, size=n) + wave
    close_prices = start_price * np.cumprod(1.0 + shocks)

    open_prices = np.empty(n, dtype=float)
    open_prices[0] = start_price
    open_prices[1:] = close_prices[:-1] * (1.0 + rng.normal(0.0, volatility * 0.15, size=n - 1))

    spread = np.abs(rng.normal(0.0, volatility * 0.6, size=n)) + 0.0004
    high_prices = np.maximum(open_prices, close_prices) * (1.0 + spread)
    low_prices = np.minimum(open_prices, close_prices) * (1.0 - spread)
    volumes = rng.integers(50_000, 500_000, size=n).astype(float)

    index = pd.DatetimeIndex(timestamps, name='timestamp')
    return pd.DataFrame(
        {
            'open': open_prices,
            'high': high_prices,
            'low': low_prices,
            'close': close_prices,
            'volume': volumes,
        },
        index=index,
    )


@pytest.fixture
def qqq_5m_bars() -> pd.DataFrame:
    return make_us_rth_bars(days=20, timeframe=Timeframe.M5, start_price=510.0, seed=42)


@pytest.fixture
def spy_5m_bars() -> pd.DataFrame:
    return make_us_rth_bars(days=20, timeframe=Timeframe.M5, start_price=590.0, seed=43)


@pytest.fixture
def qqq_1m_bars() -> pd.DataFrame:
    return make_us_rth_bars(days=3, timeframe=Timeframe.M1, start_price=510.0, seed=7)


@pytest.fixture
def qqq_1d_bars() -> pd.DataFrame:
    return make_us_rth_bars(
        days=260, timeframe=Timeframe.D1, start_price=420.0, seed=99, drift=0.0005, volatility=0.011
    )


@pytest.fixture
def sample_ema_cross_strategy() -> StrategySpec:
    return StrategySpec(
        name='qqq_ema_cross_5m',
        description='Fast/slow EMA crossover with 1h trend filter.',
        symbols=['QQQ', 'SPY'],
        timeframe=Timeframe.M5,
        params={
            'fast': ParamSpec(type='int', default=9, min=3, max=30, step=1),
            'slow': ParamSpec(type='int', default=21, min=10, max=100, step=1),
            'htf_len': ParamSpec(type='int', default=20, min=5, max=100, step=5),
        },
        lets={
            'fast_ema': ta.ema(close, param('fast')).build(),
            'slow_ema': ta.ema(close, param('slow')).build(),
            'htf_bull': mtf(Timeframe.H1, close > ta.ema(close, param('htf_len'))).build(),
        },
        long_entry=(ref('fast_ema').crosses_above(ref('slow_ema')) & ref('htf_bull')).build(),
        long_exit=ref('fast_ema').crosses_below(ref('slow_ema')).build(),
        short_entry=(ref('fast_ema').crosses_below(ref('slow_ema')) & (~ref('htf_bull'))).build(),
        short_exit=ref('fast_ema').crosses_above(ref('slow_ema')).build(),
        plots={
            'Fast EMA': ref('fast_ema').build(),
            'Slow EMA': ref('slow_ema').build(),
        },
        risk=RiskConfig(stop_loss_pct=0.01, take_profit_pct=0.02, allow_short=True),
        session=SessionConfig(rth_only=True, flatten_eod=True),
        costs=CostConfig.retail_zero_commission(slippage_bps=1.0),
    )
