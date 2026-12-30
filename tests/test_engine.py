"""Unit tests for FastBacktestEngine and timeframe-aware performance metrics."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from quanteval.contracts import BacktestEngine
from quanteval.dsl import StrategySpec, bar_index, close
from quanteval.engine import FastBacktestEngine, compute_performance_summary
from quanteval.exceptions import ExecutionError
from quanteval.types import (
    US_EASTERN,
    CostConfig,
    ExecutionConfig,
    ExitReason,
    RiskConfig,
    SessionConfig,
    Side,
    Timeframe,
    Trade,
)


def _bars_from_rows(
    rows: list[tuple[float, float, float, float]],
    *,
    start: str = '2025-01-06 09:30',
    freq: str = '5min',
) -> pd.DataFrame:
    idx = pd.date_range(start=start, periods=len(rows), freq=freq, tz=US_EASTERN)
    return pd.DataFrame(
        {
            'open': [r[0] for r in rows],
            'high': [r[1] for r in rows],
            'low': [r[2] for r in rows],
            'close': [r[3] for r in rows],
            'volume': [100_000.0] * len(rows),
        },
        index=idx,
    )


def test_fast_engine_protocol_and_sample_strategy(qqq_5m_bars, sample_ema_cross_strategy):
    engine = FastBacktestEngine()
    assert isinstance(engine, BacktestEngine)
    assert engine.name == 'fast'

    result = engine.run(sample_ema_cross_strategy, qqq_5m_bars, symbol='QQQ')
    assert result.backend == 'fast'
    assert result.symbol == 'QQQ'
    assert result.timeframe is Timeframe.M5
    assert len(result.equity_curve) == len(qqq_5m_bars)
    assert len(result.returns) == len(qqq_5m_bars)
    assert len(result.positions) == len(qqq_5m_bars)
    assert result.benchmark_equity is not None
    assert set(result.indicator_values.keys()) == {'Fast EMA', 'Slow EMA'}
    assert result.summary.num_trades == len(result.trades)
    assert result.summary.num_trades > 0
    assert result.summary.bars_count == len(qqq_5m_bars)
    assert result.summary.benchmark_return is not None
    assert result.summary.alpha is not None
    assert result.summary.information_ratio is not None

    report = result.to_report_dict()
    assert report['num_trades'] == len(result.trades)


def test_next_bar_open_vs_process_orders_on_close():
    df = _bars_from_rows(
        [
            (100.0, 101.0, 99.0, 100.0),
            (102.0, 103.0, 101.0, 102.0),
            (105.0, 106.0, 104.0, 105.0),
            (108.0, 110.0, 107.0, 109.0),
            (111.0, 112.0, 110.0, 111.0),
        ]
    )
    spec = StrategySpec(
        name='bar_trigger',
        timeframe=Timeframe.M5,
        long_entry=bar_index.eq(1).build(),
        long_exit=bar_index.eq(3).build(),
        costs=CostConfig(slippage_bps=0.0),
    )

    engine = FastBacktestEngine()
    res_open = engine.run(
        spec,
        df,
        execution=ExecutionConfig(
            process_orders_on_close=False,
            costs=CostConfig(slippage_bps=0.0),
            session=SessionConfig(rth_only=True, flatten_eod=False),
        ),
    )
    assert len(res_open.trades) == 1
    t_open = res_open.trades[0]
    assert t_open.entry_time == df.index[2]
    assert t_open.entry_price == pytest.approx(105.0)
    assert t_open.exit_time == df.index[4]
    assert t_open.exit_price == pytest.approx(111.0)
    assert t_open.exit_reason is ExitReason.SIGNAL

    res_close = engine.run(
        spec,
        df,
        execution=ExecutionConfig(
            process_orders_on_close=True,
            costs=CostConfig(slippage_bps=0.0),
            session=SessionConfig(rth_only=True, flatten_eod=False),
        ),
    )
    assert len(res_close.trades) == 1
    t_close = res_close.trades[0]
    assert t_close.entry_time == df.index[1]
    assert t_close.entry_price == pytest.approx(102.0)
    assert t_close.exit_time == df.index[3]
    assert t_close.exit_price == pytest.approx(109.0)


def test_intrabar_sl_tp_tie_breaking_and_gap_fills():
    df = _bars_from_rows(
        [
            (100.0, 101.0, 99.0, 100.0),
            (100.0, 100.5, 99.5, 100.0),
            (100.0, 105.0, 95.0, 101.0),
            (101.0, 102.0, 100.0, 101.0),
        ]
    )
    spec = StrategySpec(
        name='tie_test',
        timeframe=Timeframe.M5,
        long_entry=bar_index.eq(0).build(),
    )
    engine = FastBacktestEngine()

    cons = engine.run(
        spec,
        df,
        execution=ExecutionConfig(
            costs=CostConfig(slippage_bps=0.0),
            risk=RiskConfig(
                stop_loss_pct=0.02,
                take_profit_pct=0.03,
                intrabar_fill_policy='conservative',
            ),
        ),
    )
    assert cons.trades[0].exit_reason is ExitReason.STOP_LOSS
    assert cons.trades[0].exit_price == pytest.approx(98.0)

    opt = engine.run(
        spec,
        df,
        execution=ExecutionConfig(
            costs=CostConfig(slippage_bps=0.0),
            risk=RiskConfig(
                stop_loss_pct=0.02,
                take_profit_pct=0.03,
                intrabar_fill_policy='optimistic',
            ),
        ),
    )
    assert opt.trades[0].exit_reason is ExitReason.TAKE_PROFIT
    assert opt.trades[0].exit_price == pytest.approx(103.0)

    gap_df = _bars_from_rows(
        [
            (100.0, 101.0, 99.0, 100.0),
            (100.0, 100.5, 99.5, 100.0),
            (92.0, 93.0, 91.0, 92.5),
            (93.0, 94.0, 92.0, 93.0),
        ]
    )
    gap_res = engine.run(
        spec,
        gap_df,
        execution=ExecutionConfig(
            costs=CostConfig(slippage_bps=0.0),
            risk=RiskConfig(stop_loss_pct=0.02),
        ),
    )
    assert gap_res.trades[0].exit_reason is ExitReason.STOP_LOSS
    assert gap_res.trades[0].exit_price == pytest.approx(92.0)

    short_spec = StrategySpec(
        name='short_gap',
        timeframe=Timeframe.M5,
        short_entry=bar_index.eq(0).build(),
    )
    short_gap_df = _bars_from_rows(
        [
            (100.0, 101.0, 99.0, 100.0),
            (100.0, 100.5, 99.5, 100.0),
            (108.0, 109.0, 107.0, 108.0),
            (108.0, 109.0, 107.0, 108.0),
        ]
    )
    short_gap_res = engine.run(
        short_spec,
        short_gap_df,
        execution=ExecutionConfig(
            costs=CostConfig(slippage_bps=0.0),
            risk=RiskConfig(stop_loss_pct=0.02, allow_short=True),
        ),
    )
    assert short_gap_res.trades[0].side is Side.SHORT
    assert short_gap_res.trades[0].exit_reason is ExitReason.STOP_LOSS
    assert short_gap_res.trades[0].exit_price == pytest.approx(108.0)


def test_trailing_stop_and_atr_stops():
    df = _bars_from_rows(
        [
            (100.0, 102.0, 98.0, 100.0),
            (100.0, 102.0, 98.0, 100.0),
            (100.0, 102.0, 98.0, 100.0),
            (100.0, 110.0, 100.0, 109.0),
            (109.0, 110.0, 105.0, 106.0),
            (106.0, 107.0, 105.0, 106.0),
        ]
    )
    spec = StrategySpec(
        name='trail_test',
        timeframe=Timeframe.M5,
        long_entry=bar_index.eq(1).build(),
    )
    engine = FastBacktestEngine()

    res_pct = engine.run(
        spec,
        df,
        execution=ExecutionConfig(
            costs=CostConfig(slippage_bps=0.0),
            risk=RiskConfig(trailing_stop_pct=0.03),
        ),
    )
    assert res_pct.trades[0].exit_reason is ExitReason.TRAILING_STOP
    assert res_pct.trades[0].exit_price == pytest.approx(110.0 * 0.97)
    assert res_pct.trades[0].mfe_pct == pytest.approx(0.10)

    res_atr = engine.run(
        spec,
        df,
        execution=ExecutionConfig(
            costs=CostConfig(slippage_bps=0.0),
            risk=RiskConfig(stop_loss_atr_mult=1.0, take_profit_atr_mult=2.0, atr_length=2),
        ),
    )
    assert len(res_atr.trades) == 1
    assert res_atr.trades[0].exit_reason is ExitReason.TAKE_PROFIT
    assert res_atr.trades[0].exit_price == pytest.approx(108.0)

    res_atr_trail = engine.run(
        spec,
        df,
        execution=ExecutionConfig(
            costs=CostConfig(slippage_bps=0.0),
            risk=RiskConfig(trailing_stop_atr_mult=1.0, atr_length=2),
        ),
    )
    assert len(res_atr_trail.trades) == 1
    assert res_atr_trail.trades[0].exit_reason is ExitReason.TRAILING_STOP
    assert res_atr_trail.trades[0].exit_price == pytest.approx(106.0)


def test_long_short_reversals_and_allow_short():
    df = _bars_from_rows(
        [
            (100.0, 101.0, 99.0, 100.0),
            (100.0, 101.0, 99.0, 100.0),
            (105.0, 106.0, 104.0, 105.0),
            (105.0, 106.0, 104.0, 105.0),
            (95.0, 96.0, 94.0, 95.0),
            (95.0, 96.0, 94.0, 95.0),
        ]
    )
    spec = StrategySpec(
        name='rev_test',
        timeframe=Timeframe.M5,
        long_entry=bar_index.eq(0).build(),
        short_entry=bar_index.eq(2).build(),
        short_exit=bar_index.eq(4).build(),
    )
    engine = FastBacktestEngine()

    res_rev = engine.run(
        spec,
        df,
        execution=ExecutionConfig(
            costs=CostConfig(slippage_bps=0.0),
            risk=RiskConfig(allow_short=True, reverse_on_opposite=True, position_size_pct=0.5),
        ),
    )
    assert len(res_rev.trades) == 2
    assert res_rev.trades[0].side is Side.LONG
    assert res_rev.trades[0].exit_reason is ExitReason.REVERSE
    assert res_rev.trades[1].side is Side.SHORT
    assert res_rev.trades[1].exit_reason is ExitReason.SIGNAL
    assert res_rev.trades[1].net_pnl > 0.0
    assert res_rev.summary.long_trades == 1
    assert res_rev.summary.short_trades == 1

    res_no_short = engine.run(
        spec,
        df,
        execution=ExecutionConfig(
            costs=CostConfig(slippage_bps=0.0),
            risk=RiskConfig(allow_short=False, reverse_on_opposite=True),
        ),
    )
    assert all(t.side is Side.LONG for t in res_no_short.trades)


def test_eod_flatten_and_entry_window(qqq_5m_bars):
    spec = StrategySpec(
        name='session_rules',
        timeframe=Timeframe.M5,
        long_entry=(close > 0).build(),
    )
    engine = FastBacktestEngine()

    res = engine.run(
        spec,
        qqq_5m_bars,
        execution=ExecutionConfig(
            costs=CostConfig(slippage_bps=0.0),
            session=SessionConfig(
                rth_only=True,
                entry_start='10:00',
                entry_end='14:00',
                flatten_eod=True,
                flatten_minutes_before_close=5,
            ),
        ),
    )
    assert len(res.trades) == 20
    for t in res.trades:
        assert t.entry_time.date() == t.exit_time.date()
        assert t.exit_reason is ExitReason.EOD_FLATTEN
        assert t.entry_time.hour * 60 + t.entry_time.minute >= 10 * 60
        assert t.exit_time.hour == 15 and t.exit_time.minute == 55

    ext_df = _bars_from_rows(
        [(100.0, 101.0, 99.0, 100.0)] * 6,
        start='2025-01-06 09:15',
        freq='5min',
    )
    ext_res = engine.run(
        spec,
        ext_df,
        execution=ExecutionConfig(
            costs=CostConfig(slippage_bps=0.0),
            session=SessionConfig(rth_only=True, flatten_eod=False),
        ),
    )
    assert len(ext_res.trades) == 1
    assert ext_res.trades[0].entry_time.hour == 9 and ext_res.trades[0].entry_time.minute == 35


def test_costs_and_slippage_accounting():
    df = _bars_from_rows(
        [
            (100.0, 101.0, 99.0, 100.0),
            (100.0, 101.0, 99.0, 100.0),
            (110.0, 111.0, 109.0, 110.0),
            (110.0, 111.0, 109.0, 110.0),
        ]
    )
    spec = StrategySpec(
        name='cost_test',
        timeframe=Timeframe.M5,
        long_entry=bar_index.eq(0).build(),
        long_exit=bar_index.eq(2).build(),
    )
    costs = CostConfig(
        commission_per_share=0.005,
        commission_bps=1.0,
        slippage_bps=10.0,
        min_commission=2.0,
    )
    engine = FastBacktestEngine()
    res = engine.run(
        spec,
        df,
        execution=ExecutionConfig(initial_capital=100_000.0, costs=costs),
    )
    t = res.trades[0]
    assert t.commission >= 4.0
    assert t.slippage > 0.0
    assert t.net_pnl == pytest.approx(t.gross_pnl - t.commission - t.slippage, rel=1e-9)
    assert res.equity_curve.iloc[-1] == pytest.approx(100_000.0 + t.net_pnl, rel=1e-9)
    assert res.summary.total_commission == pytest.approx(t.commission)
    assert res.summary.total_slippage == pytest.approx(t.slippage)


def test_zero_trades_and_escape_hatch_error(qqq_5m_bars):
    from quanteval.dsl import EscapeHatchSpec

    never_spec = StrategySpec(
        name='never_fires',
        timeframe=Timeframe.M5,
        long_entry=(close < 0).build(),
    )
    engine = FastBacktestEngine()
    res = engine.run(never_spec, qqq_5m_bars)
    assert res.trades == []
    assert res.summary.num_trades == 0
    assert res.summary.total_return == 0.0
    assert res.summary.sharpe_ratio == 0.0
    assert res.summary.sortino_ratio == 0.0
    assert (res.equity_curve == 100_000.0).all()

    pyne_only = StrategySpec(
        name='pyne_only',
        timeframe=Timeframe.M5,
        escape_hatch=EscapeHatchSpec(kind='pynecore', pyne_code='"""@pyne"""\n'),
    )
    with pytest.raises(ExecutionError):
        engine.run(pyne_only, qqq_5m_bars)


def test_timeframe_aware_metrics_and_drawdown_duration():
    idx_1d = pd.bdate_range('2025-01-06', periods=10, tz=US_EASTERN)
    eq_vals = [100.0, 102.0, 98.0, 96.0, 99.0, 101.0, 103.0, 105.0, 104.0, 108.0]
    eq = pd.Series(eq_vals, index=idx_1d)
    ret = eq.pct_change().fillna(0.0)
    pos = pd.Series([1.0] * 10, index=idx_1d)
    bm = pd.Series(np.linspace(100.0, 104.0, 10), index=idx_1d)

    trades = [
        Trade(
            trade_id=1,
            symbol='QQQ',
            side=Side.LONG,
            entry_time=idx_1d[0],
            exit_time=idx_1d[4],
            entry_price=100.0,
            exit_price=105.0,
            qty=10.0,
            gross_pnl=50.0,
            commission=2.0,
            slippage=1.0,
            net_pnl=47.0,
            return_pct=0.047,
            bars_held=4,
            duration_minutes=5760.0,
            exit_reason=ExitReason.SIGNAL,
        ),
        Trade(
            trade_id=2,
            symbol='QQQ',
            side=Side.SHORT,
            entry_time=idx_1d[5],
            exit_time=idx_1d[8],
            entry_price=105.0,
            exit_price=107.0,
            qty=10.0,
            gross_pnl=-20.0,
            commission=2.0,
            slippage=1.0,
            net_pnl=-23.0,
            return_pct=-0.0219,
            bars_held=3,
            duration_minutes=4320.0,
            exit_reason=ExitReason.STOP_LOSS,
        ),
    ]

    s_1d = compute_performance_summary(
        eq, ret, pos, trades, timeframe=Timeframe.D1, risk_free_rate=0.0, benchmark_equity=bm
    )
    s_1h = compute_performance_summary(
        eq, ret, pos, trades, timeframe=Timeframe.H1, risk_free_rate=0.0, benchmark_equity=bm
    )

    assert s_1d.max_drawdown == pytest.approx(96.0 / 102.0 - 1.0)
    assert s_1d.max_drawdown_duration_bars == 4
    assert s_1d.max_drawdown_duration_hours > 0.0
    assert s_1d.profit_factor == pytest.approx(47.0 / 23.0)
    assert s_1d.win_rate == pytest.approx(0.5)
    assert s_1d.expectancy == pytest.approx((0.047 - 0.0219) / 2.0)
    assert s_1d.long_trades == 1
    assert s_1d.short_trades == 1
    assert s_1d.alpha is not None
    assert s_1d.information_ratio is not None

    scale = math.sqrt(Timeframe.H1.bars_per_year / Timeframe.D1.bars_per_year)
    assert s_1h.annual_volatility == pytest.approx(s_1d.annual_volatility * scale)
    assert s_1h.sharpe_ratio == pytest.approx(s_1d.sharpe_ratio * scale)


def test_fast_engine_early_close_flatten_and_raw_trade_prices():
    from datetime import date

    day1 = pd.date_range('2026-11-27 09:30', periods=42, freq='5min', tz=US_EASTERN)
    day2 = pd.date_range('2026-11-30 09:30', periods=78, freq='5min', tz=US_EASTERN)
    idx = day1.append(day2)
    df = pd.DataFrame(
        {
            'open': np.full(len(idx), 650.0),
            'high': np.full(len(idx), 651.0),
            'low': np.full(len(idx), 649.0),
            'close': np.full(len(idx), 650.0),
            'volume': np.full(len(idx), 100_000.0),
        },
        index=idx,
    )
    spec = StrategySpec(
        name='early_close_eod',
        timeframe=Timeframe.M5,
        long_entry=bar_index.eq(0).build(),
    )
    res = FastBacktestEngine().run(
        spec,
        df,
        execution=ExecutionConfig(
            costs=CostConfig(slippage_bps=10.0),
            session=SessionConfig(flatten_eod=True, flatten_minutes_before_close=10),
        ),
        early_closes={date(2026, 11, 27): '13:00'},
    )
    assert len(res.trades) == 1
    t = res.trades[0]
    assert t.exit_reason is ExitReason.EOD_FLATTEN
    assert t.exit_time == pd.Timestamp('2026-11-27 12:50', tz=US_EASTERN)
    assert t.raw_entry_price == pytest.approx(650.0)
    assert t.raw_exit_price == pytest.approx(650.0)
    assert t.entry_price == pytest.approx(650.65)
    assert t.exit_price == pytest.approx(649.35)


def test_broker_cost_presets_and_stop_slippage_mult():
    schwab = CostConfig.preset('schwab')
    assert schwab.commission_per_share == 0.0
    assert schwab.min_commission == 0.0
    assert schwab.slippage_bps == 1.0
    assert schwab.stop_slippage_mult == 2.0

    fosun = CostConfig.preset('fosun')
    assert fosun.commission_per_share == pytest.approx(0.008)
    assert fosun.min_commission == pytest.approx(0.99)
    assert fosun.slippage_bps == 1.0
    assert fosun.stop_slippage_mult == 2.0

    stressed = fosun.scaled(2.0)
    assert stressed.commission_per_share == pytest.approx(0.016)
    assert stressed.min_commission == pytest.approx(1.98)
    assert stressed.slippage_bps == pytest.approx(2.0)
    assert stressed.stop_slippage_mult == pytest.approx(2.0)

    with pytest.raises(ValueError, match='Unknown cost preset'):
        CostConfig.preset('unknown_broker')

    df = _bars_from_rows(
        [
            (100.0, 100.5, 99.5, 100.0),
            (100.0, 100.5, 99.5, 100.0),
            (100.0, 100.2, 94.0, 95.0),
        ]
    )
    spec = StrategySpec(
        name='stop_slip_test',
        timeframe=Timeframe.M5,
        long_entry=bar_index.eq(0).build(),
        risk=RiskConfig(stop_loss_pct=0.05),
    )
    res = FastBacktestEngine().run(
        spec,
        df,
        execution=ExecutionConfig(
            costs=CostConfig(slippage_bps=10.0, stop_slippage_mult=2.5),
            risk=spec.risk,
        ),
    )
    assert len(res.trades) == 1
    t = res.trades[0]
    assert t.exit_reason is ExitReason.STOP_LOSS
    assert t.entry_price == pytest.approx(100.10)
    expected_raw_stop = 100.10 * 0.95
    assert t.raw_exit_price == pytest.approx(expected_raw_stop)
    assert t.exit_price == pytest.approx(expected_raw_stop * (1.0 - 25.0 / 10_000.0))
