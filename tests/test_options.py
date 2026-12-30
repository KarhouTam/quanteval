from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from quanteval.contracts import OptionModel
from quanteval.exceptions import OptionPricingError
from quanteval.options import (
    BaseOptionModel,
    BlackScholesOptionOverlay,
    OptionGreeks,
    bs_greeks,
    bs_price,
    estimate_realized_vol,
    solve_strike_for_delta,
)
from quanteval.types import (
    US_EASTERN,
    BacktestResult,
    ExitReason,
    OptionOverlayConfig,
    PerformanceSummary,
    Side,
    Timeframe,
    Trade,
)


def _make_backtest_result(
    closes: list[float],
    trades: list[Trade],
    *,
    timeframe: Timeframe = Timeframe.D1,
    timestamps: pd.DatetimeIndex | None = None,
    initial_capital: float = 100_000.0,
    with_benchmark: bool = False,
) -> BacktestResult:
    if timestamps is None:
        if timeframe == Timeframe.D1:
            timestamps = pd.bdate_range('2025-01-06', periods=len(closes), tz=US_EASTERN)
            timestamps = pd.DatetimeIndex([t.replace(hour=9, minute=30) for t in timestamps])
        else:
            start = pd.Timestamp('2025-01-06 09:30', tz=US_EASTERN)
            timestamps = pd.date_range(start, periods=len(closes), freq=f'{timeframe.minutes}min')

    arr = np.asarray(closes, dtype=float)
    data = pd.DataFrame(
        {
            'open': arr,
            'high': arr * 1.002,
            'low': arr * 0.998,
            'close': arr,
            'volume': np.full(len(arr), 100_000.0),
        },
        index=timestamps,
    )
    equity = pd.Series(initial_capital, index=timestamps, dtype=float)
    returns = pd.Series(0.0, index=timestamps, dtype=float)
    positions = pd.Series(0.0, index=timestamps, dtype=float)
    bench = (
        pd.Series(initial_capital * (arr / arr[0]), index=timestamps, dtype=float)
        if with_benchmark and len(arr) > 0
        else None
    )
    return BacktestResult(
        strategy_name='test_strat',
        symbol='QQQ',
        timeframe=timeframe,
        backend='stub',
        data=data,
        equity_curve=equity,
        returns=returns,
        positions=positions,
        trades=trades,
        summary=PerformanceSummary(bars_count=len(arr), timeframe=timeframe),
        benchmark_equity=bench,
        metadata={'initial_capital': initial_capital},
    )


def _make_trade(
    *,
    trade_id: int,
    side: Side,
    entry_time: pd.Timestamp,
    exit_time: pd.Timestamp,
    entry_price: float,
    exit_price: float,
    bars_held: int = 5,
) -> Trade:
    duration_min = max((exit_time - entry_time).total_seconds() / 60.0, 0.0)
    sign = 1.0 if side is Side.LONG else -1.0
    ret = sign * (exit_price - entry_price) / entry_price
    return Trade(
        trade_id=trade_id,
        symbol='QQQ',
        side=side,
        entry_time=entry_time,
        exit_time=exit_time,
        entry_price=entry_price,
        exit_price=exit_price,
        qty=100.0,
        gross_pnl=sign * (exit_price - entry_price) * 100.0,
        commission=0.0,
        slippage=0.0,
        net_pnl=sign * (exit_price - entry_price) * 100.0,
        return_pct=ret,
        bars_held=bars_held,
        duration_minutes=duration_min,
        exit_reason=ExitReason.SIGNAL,
    )


@pytest.mark.parametrize(
    ('spot', 'strike', 't_years', 'r', 'q', 'sigma'),
    [
        (500.0, 500.0, 30.0 / 365.0, 0.045, 0.008, 0.22),
        (510.0, 495.0, 14.0 / 365.0, 0.05, 0.01, 0.35),
        (480.0, 520.0, 0.5, 0.03, 0.02, 0.18),
    ],
)
def test_put_call_parity(
    spot: float, strike: float, t_years: float, r: float, q: float, sigma: float
) -> None:
    call_px = bs_price(spot, strike, t_years, r, q, sigma, 'call')
    put_px = bs_price(spot, strike, t_years, r, q, sigma, 'put')
    rhs = spot * math.exp(-q * t_years) - strike * math.exp(-r * t_years)
    assert call_px - put_px == pytest.approx(rhs, abs=1e-10)


def test_bs_price_and_greeks_boundary_intrinsic() -> None:
    assert bs_price(510.0, 500.0, 0.0, 0.045, 0.008, 0.25, 'call') == pytest.approx(10.0)
    assert bs_price(490.0, 500.0, -0.01, 0.045, 0.008, 0.25, 'call') == pytest.approx(0.0)
    assert bs_price(490.0, 500.0, 0.0, 0.045, 0.008, 0.25, 'put') == pytest.approx(10.0)
    assert bs_price(510.0, 500.0, 0.25, 0.045, 0.008, 0.0, 'call') == pytest.approx(10.0)
    assert bs_price(490.0, 500.0, 0.25, 0.045, 0.008, -0.1, 'put') == pytest.approx(10.0)

    g_call = bs_greeks(510.0, 500.0, 0.0, 0.045, 0.008, 0.25, 'call')
    g_put = bs_greeks(490.0, 500.0, 0.25, 0.045, 0.008, 0.0, 'put')
    assert g_call == OptionGreeks(price=10.0, delta=1.0, gamma=0.0, theta_per_day=0.0, vega=0.0)
    assert g_put == OptionGreeks(price=10.0, delta=-1.0, gamma=0.0, theta_per_day=0.0, vega=0.0)

    with pytest.raises(OptionPricingError):
        bs_price(0.0, 500.0, 0.1, 0.04, 0.0, 0.2, 'call')
    with pytest.raises(OptionPricingError):
        bs_price(500.0, 500.0, 0.1, 0.04, 0.0, 0.2, 'straddle')  # type: ignore[arg-type]


@pytest.mark.parametrize('option_type', ['call', 'put'])
def test_bs_greeks_match_finite_differences(option_type: str) -> None:
    s, k, t, r, q, sigma = 500.0, 505.0, 30.0 / 365.0, 0.045, 0.008, 0.24
    greeks = bs_greeks(s, k, t, r, q, sigma, option_type)  # type: ignore[arg-type]

    ds = 1e-3
    dt = 1e-5
    dv = 1e-4

    fd_delta = (
        bs_price(s + ds, k, t, r, q, sigma, option_type)  # type: ignore[arg-type]
        - bs_price(s - ds, k, t, r, q, sigma, option_type)  # type: ignore[arg-type]
    ) / (2.0 * ds)
    fd_gamma = (
        bs_price(s + ds, k, t, r, q, sigma, option_type)  # type: ignore[arg-type]
        - 2.0 * bs_price(s, k, t, r, q, sigma, option_type)  # type: ignore[arg-type]
        + bs_price(s - ds, k, t, r, q, sigma, option_type)  # type: ignore[arg-type]
    ) / (ds * ds)
    fd_theta_day = (
        -(
            bs_price(s, k, t + dt, r, q, sigma, option_type)  # type: ignore[arg-type]
            - bs_price(s, k, t - dt, r, q, sigma, option_type)  # type: ignore[arg-type]
        )
        / (2.0 * dt)
        / 365.0
    )
    fd_vega = (
        bs_price(s, k, t, r, q, sigma + dv, option_type)  # type: ignore[arg-type]
        - bs_price(s, k, t, r, q, sigma - dv, option_type)  # type: ignore[arg-type]
    ) / (2.0 * dv)

    assert greeks.delta == pytest.approx(fd_delta, rel=1e-5)
    assert greeks.gamma == pytest.approx(fd_gamma, rel=1e-4)
    assert greeks.theta_per_day == pytest.approx(fd_theta_day, rel=1e-4)
    assert greeks.vega == pytest.approx(fd_vega, rel=1e-5)
    assert greeks.gamma > 0.0
    assert greeks.vega > 0.0
    if option_type == 'call':
        assert 0.0 < greeks.delta < 1.0
    else:
        assert -1.0 < greeks.delta < 0.0


@pytest.mark.parametrize('option_type', ['call', 'put'])
@pytest.mark.parametrize('target_delta', [0.25, 0.50, 0.70])
def test_solve_strike_for_delta_accuracy(option_type: str, target_delta: float) -> None:
    s, t, r, q, sigma = 500.0, 21.0 / 365.0, 0.045, 0.008, 0.25
    exact_k = solve_strike_for_delta(
        s,
        t,
        r,
        q,
        sigma,
        target_delta,
        option_type,  # type: ignore[arg-type]
        strike_step=None,
    )
    actual_delta = bs_greeks(s, exact_k, t, r, q, sigma, option_type).delta  # type: ignore[arg-type]
    assert abs(actual_delta) == pytest.approx(target_delta, abs=1e-6)
    assert (actual_delta > 0.0) if option_type == 'call' else (actual_delta < 0.0)

    rounded_k = solve_strike_for_delta(
        s,
        t,
        r,
        q,
        sigma,
        target_delta,
        option_type,  # type: ignore[arg-type]
        strike_step=1.0,
    )
    assert rounded_k == round(rounded_k)
    rounded_delta = bs_greeks(s, rounded_k, t, r, q, sigma, option_type).delta  # type: ignore[arg-type]
    assert abs(abs(rounded_delta) - target_delta) < 0.03


def test_estimate_realized_vol_timeframe_and_early_bars() -> None:
    rng = np.random.default_rng(123)
    shocks = rng.normal(0.0, 0.01, size=80)
    prices = pd.Series(500.0 * np.cumprod(1.0 + shocks))

    rv_d1 = estimate_realized_vol(prices, Timeframe.D1, window=20)
    rv_m5 = estimate_realized_vol(prices, Timeframe.M5, window=20)
    assert len(rv_d1) == len(prices)
    assert not rv_d1.isna().any()
    assert rv_d1.iloc[0] == pytest.approx(rv_d1.iloc[20])
    ratio = float(rv_m5.iloc[-1] / rv_d1.iloc[-1])
    assert ratio == pytest.approx(math.sqrt(Timeframe.M5.bars_per_rth_day), rel=1e-6)

    flat = pd.Series([500.0] * 30)
    rv_flat = estimate_realized_vol(flat, Timeframe.D1, window=20, min_vol=0.05)
    assert (rv_flat == 0.05).all()


@pytest.mark.parametrize('side', [Side.LONG, Side.SHORT])
def test_overlay_theta_decay_on_unchanged_underlying(side: Side) -> None:
    closes = [500.0] * 12
    ts = pd.bdate_range('2025-01-06', periods=len(closes), tz=US_EASTERN)
    ts = pd.DatetimeIndex([t.replace(hour=9, minute=30) for t in ts])
    trade = _make_trade(
        trade_id=1,
        side=side,
        entry_time=ts[1],
        exit_time=ts[8],
        entry_price=500.0,
        exit_price=500.0,
        bars_held=7,
    )
    res = _make_backtest_result(closes, [trade], timeframe=Timeframe.D1, timestamps=ts)
    cfg = OptionOverlayConfig(
        target_delta=0.55,
        dte=14,
        iv_mode='fixed',
        fixed_iv=0.25,
        spread_bps=0.0,
        commission_per_contract=0.0,
        max_risk_pct=0.05,
    )

    overlay = BlackScholesOptionOverlay()
    assert isinstance(overlay, BaseOptionModel)
    assert isinstance(overlay, OptionModel)

    out = overlay.simulate(res, cfg)
    assert len(out.option_trades) == 1
    ot = out.option_trades[0]
    assert ot.option_type == ('call' if side is Side.LONG else 'put')
    assert ot.exit_dte_days < ot.entry_dte_days
    assert ot.exit_premium < ot.entry_premium
    assert ot.net_pnl < 0.0


def test_overlay_call_gain_on_up_move_and_put_gain_on_down_move() -> None:
    closes = [500.0, 500.0, 515.0, 530.0, 530.0, 515.0, 495.0, 495.0]
    ts = pd.bdate_range('2025-01-06', periods=len(closes), tz=US_EASTERN)
    ts = pd.DatetimeIndex([t.replace(hour=9, minute=30) for t in ts])
    t_long = _make_trade(
        trade_id=1,
        side=Side.LONG,
        entry_time=ts[1],
        exit_time=ts[3],
        entry_price=500.0,
        exit_price=530.0,
        bars_held=2,
    )
    t_short = _make_trade(
        trade_id=2,
        side=Side.SHORT,
        entry_time=ts[4],
        exit_time=ts[6],
        entry_price=530.0,
        exit_price=495.0,
        bars_held=2,
    )
    res = _make_backtest_result(
        closes, [t_long, t_short], timeframe=Timeframe.D1, timestamps=ts, with_benchmark=True
    )
    cfg = OptionOverlayConfig(
        target_delta=0.60,
        dte=21,
        iv_mode='fixed',
        fixed_iv=0.22,
        spread_bps=20.0,
        commission_per_contract=0.65,
        max_risk_pct=0.05,
    )

    out = BlackScholesOptionOverlay().simulate(res, cfg)
    assert len(out.option_trades) == 2
    call_trade, put_trade = out.option_trades
    assert call_trade.option_type == 'call'
    assert put_trade.option_type == 'put'
    assert call_trade.net_pnl > 0.0
    assert put_trade.net_pnl > 0.0
    assert out.option_equity_curve.iloc[-1] == pytest.approx(
        100_000.0 + call_trade.net_pnl + put_trade.net_pnl
    )
    assert out.option_summary.long_trades == 1
    assert out.option_summary.short_trades == 1
    assert out.option_summary.win_rate == pytest.approx(1.0)
    assert out.option_summary.benchmark_return is not None

    reloaded = PerformanceSummary.model_validate_json(out.option_summary.model_dump_json())
    assert reloaded.profit_factor == out.option_summary.profit_factor


def test_overlay_vix_series_and_realized_vol_iv_modes() -> None:
    rng = np.random.default_rng(7)
    closes = list(500.0 * np.cumprod(1.0 + rng.normal(0.0, 0.012, size=40)))
    ts = pd.bdate_range('2025-01-06', periods=len(closes), tz=US_EASTERN)
    ts = pd.DatetimeIndex([t.replace(hour=9, minute=30) for t in ts])
    trade = _make_trade(
        trade_id=1,
        side=Side.LONG,
        entry_time=ts[25],
        exit_time=ts[30],
        entry_price=closes[25],
        exit_price=closes[30],
        bars_held=5,
    )
    res = _make_backtest_result(closes, [trade], timeframe=Timeframe.D1, timestamps=ts)
    overlay = BlackScholesOptionOverlay()

    vix_points = pd.Series(
        np.linspace(18.0, 26.0, len(closes)),
        index=pd.bdate_range('2025-01-06', periods=len(closes)),
    )
    cfg_vix = OptionOverlayConfig(iv_mode='vix_series', dte=14, max_risk_pct=0.05)
    out_vix = overlay.simulate(res, cfg_vix, iv_series=vix_points)
    assert len(out_vix.option_trades) == 1
    assert out_vix.option_trades[0].entry_iv == pytest.approx(vix_points.iloc[25] / 100.0, rel=1e-6)
    assert out_vix.option_trades[0].exit_iv == pytest.approx(vix_points.iloc[30] / 100.0, rel=1e-6)

    vix_decimal = vix_points / 100.0
    out_dec = overlay.simulate(res, cfg_vix, iv_series=vix_decimal)
    assert out_dec.option_trades[0].entry_iv == pytest.approx(out_vix.option_trades[0].entry_iv)

    with pytest.raises(OptionPricingError):
        overlay.simulate(res, cfg_vix, iv_series=None)

    cfg_rv = OptionOverlayConfig(
        iv_mode='realized_vol', rv_window=20, iv_multiplier=1.20, dte=14, max_risk_pct=0.05
    )
    out_rv = overlay.simulate(res, cfg_rv)
    expected_rv = estimate_realized_vol(res.data['close'], Timeframe.D1, window=20)
    assert out_rv.option_trades[0].entry_iv == pytest.approx(
        float(expected_rv.iloc[25]) * 1.20, rel=1e-6
    )


def test_overlay_spread_and_commission_accounting() -> None:
    closes = [500.0] * 10
    ts = pd.bdate_range('2025-01-06', periods=len(closes), tz=US_EASTERN)
    ts = pd.DatetimeIndex([t.replace(hour=9, minute=30) for t in ts])
    trade = _make_trade(
        trade_id=1,
        side=Side.LONG,
        entry_time=ts[1],
        exit_time=ts[4],
        entry_price=500.0,
        exit_price=512.0,
        bars_held=3,
    )
    res = _make_backtest_result(closes, [trade], timeframe=Timeframe.D1, timestamps=ts)
    cfg = OptionOverlayConfig(
        target_delta=0.60,
        dte=20,
        iv_mode='fixed',
        fixed_iv=0.22,
        spread_bps=100.0,
        commission_per_contract=0.65,
        max_risk_pct=0.05,
        contract_multiplier=100,
    )
    out = BlackScholesOptionOverlay().simulate(res, cfg)
    ot = out.option_trades[0]

    entry_mid = bs_price(
        ot.entry_spot,
        ot.strike,
        ot.entry_dte_days / 365.0,
        cfg.risk_free_rate,
        cfg.dividend_yield,
        ot.entry_iv,
        'call',
    )
    exit_mid = bs_price(
        ot.exit_spot,
        ot.strike,
        ot.exit_dte_days / 365.0,
        cfg.risk_free_rate,
        cfg.dividend_yield,
        ot.exit_iv,
        'call',
    )
    half_spread = (cfg.spread_bps / 2.0) / 10_000.0
    assert ot.entry_premium == pytest.approx(entry_mid * (1.0 + half_spread))
    assert ot.exit_premium == pytest.approx(exit_mid * (1.0 - half_spread))
    assert ot.commission == pytest.approx(2.0 * cfg.commission_per_contract * ot.contracts)
    assert ot.capital_at_risk == pytest.approx(
        ot.entry_premium * ot.contracts * cfg.contract_multiplier
    )
    assert ot.net_pnl == pytest.approx(ot.gross_pnl - ot.spread_cost - ot.commission)
    assert ot.return_on_premium == pytest.approx(ot.net_pnl / ot.capital_at_risk)
    assert ot.return_on_equity == pytest.approx(ot.net_pnl / 100_000.0)
    assert out.option_summary.total_commission == pytest.approx(ot.commission)
    assert out.option_summary.total_slippage == pytest.approx(ot.spread_cost)


def test_overlay_contract_risk_sizing_and_bounded_max_loss() -> None:
    ts = pd.bdate_range('2025-01-06', periods=25, tz=US_EASTERN)
    ts = pd.DatetimeIndex([t.replace(hour=9, minute=30) for t in ts])
    closes = [500.0] * 25
    trade = _make_trade(
        trade_id=1,
        side=Side.LONG,
        entry_time=ts[1],
        exit_time=ts[22],
        entry_price=500.0,
        exit_price=400.0,
        bars_held=21,
    )
    res = _make_backtest_result(
        closes, [trade], timeframe=Timeframe.D1, timestamps=ts, initial_capital=100_000.0
    )
    overlay = BlackScholesOptionOverlay()

    cfg_small = OptionOverlayConfig(
        dte=14, iv_mode='fixed', fixed_iv=0.22, max_risk_pct=0.005, spread_bps=0.0
    )
    out_small = overlay.simulate(res, cfg_small)
    assert out_small.option_trades == []
    assert out_small.metadata['skipped_trades'] == 1
    assert out_small.option_equity_curve.iloc[-1] == pytest.approx(100_000.0)

    cfg_normal = OptionOverlayConfig(
        dte=14,
        iv_mode='fixed',
        fixed_iv=0.22,
        max_risk_pct=0.05,
        spread_bps=0.0,
        commission_per_contract=0.65,
    )
    out_normal = overlay.simulate(res, cfg_normal)
    assert len(out_normal.option_trades) == 1
    ot = out_normal.option_trades[0]
    assert ot.contracts == int((100_000.0 * 0.05) // (ot.entry_premium * 100))
    assert ot.capital_at_risk <= 100_000.0 * 0.05
    assert ot.exit_dte_days == 0.0
    assert ot.exit_premium == 0.0
    assert ot.net_pnl == pytest.approx(-ot.capital_at_risk - ot.commission)
    assert out_normal.option_summary.max_drawdown < 0.0


def test_overlay_zero_dte_intraday_and_empty_trades() -> None:
    start = pd.Timestamp('2025-01-06 09:30', tz=US_EASTERN)
    ts = pd.date_range(start, periods=78, freq='5min')
    closes = [500.0] * len(ts)
    trade = _make_trade(
        trade_id=1,
        side=Side.LONG,
        entry_time=ts[6],
        exit_time=ts[54],
        entry_price=500.0,
        exit_price=500.0,
        bars_held=48,
    )
    res_0dte = _make_backtest_result(closes, [trade], timeframe=Timeframe.M5, timestamps=ts)
    cfg_0dte = OptionOverlayConfig(
        dte=0, iv_mode='fixed', fixed_iv=0.25, spread_bps=0.0, max_risk_pct=0.05
    )
    out_0dte = BlackScholesOptionOverlay().simulate(res_0dte, cfg_0dte)
    assert len(out_0dte.option_trades) == 1
    ot = out_0dte.option_trades[0]
    assert ot.entry_dte_days == pytest.approx(6.0 / 24.0)
    assert ot.exit_dte_days == pytest.approx(2.0 / 24.0)
    assert ot.exit_premium < ot.entry_premium

    res_empty = _make_backtest_result(closes, [], timeframe=Timeframe.M5, timestamps=ts)
    out_empty = BlackScholesOptionOverlay().simulate(res_empty, cfg_0dte)
    assert out_empty.option_trades == []
    assert (out_empty.option_equity_curve == 100_000.0).all()
    assert (out_empty.option_returns == 0.0).all()
    assert out_empty.option_summary.num_trades == 0
    assert out_empty.option_summary.total_return == 0.0
    assert out_empty.option_summary.sharpe_ratio == 0.0
    assert out_empty.option_summary.max_drawdown == 0.0
    assert out_empty.option_summary.timeframe is Timeframe.M5
    assert out_empty.option_summary.bars_count == len(ts)


def test_estimate_realized_vol_intraday_uses_causal_daily_rv(qqq_5m_bars) -> None:
    df = qqq_5m_bars.copy()
    dates = df.index.normalize()
    unique_days = dates.unique()
    for i, day in enumerate(unique_days):
        gap = 1.04 if i % 2 == 1 else 0.98
        if i > 0:
            df.loc[dates >= day, 'close'] *= gap

    rv = estimate_realized_vol(df['close'], Timeframe.M5, window=10)
    last_day = unique_days[-1]
    day_rv = rv.loc[dates == last_day]
    assert day_rv.nunique() == 1

    daily_close = df['close'].groupby(dates).last()
    expected_prev_rv = float(estimate_realized_vol(daily_close, Timeframe.D1, window=10).iloc[-2])
    assert float(day_rv.iloc[0]) == pytest.approx(expected_prev_rv, rel=1e-12)

    perturbed = df.copy()
    perturbed.loc[dates == last_day, 'close'] *= 1.25
    rv_perturbed = estimate_realized_vol(perturbed['close'], Timeframe.M5, window=10)
    assert float(rv_perturbed.loc[dates == last_day].iloc[0]) == pytest.approx(
        float(day_rv.iloc[0]), rel=1e-12
    )


def test_overlay_min_half_spread_trading_time_0dte_and_raw_spot() -> None:
    start = pd.Timestamp('2025-01-06 09:30', tz=US_EASTERN)
    ts = pd.date_range(start, periods=78, freq='5min')
    closes = [650.0] * len(ts)
    t_entry = ts[72]
    t_exit = ts[76]
    trade = Trade(
        trade_id=1,
        symbol='QQQ',
        side=Side.LONG,
        entry_time=t_entry,
        exit_time=t_exit,
        entry_price=650.65,
        exit_price=649.35,
        raw_entry_price=650.0,
        raw_exit_price=650.0,
        qty=100.0,
        gross_pnl=0.0,
        commission=0.0,
        slippage=130.0,
        net_pnl=-130.0,
        return_pct=-0.002,
        bars_held=4,
        duration_minutes=20.0,
        exit_reason=ExitReason.SIGNAL,
    )
    res = _make_backtest_result(closes, [trade], timeframe=Timeframe.M5, timestamps=ts)
    cfg = OptionOverlayConfig(
        target_delta=0.50,
        dte=0,
        iv_mode='fixed',
        fixed_iv=0.20,
        spread_bps=50.0,
        commission_per_contract=0.0,
        max_risk_pct=0.05,
    )
    assert cfg.min_half_spread == pytest.approx(0.01)
    out = BlackScholesOptionOverlay().simulate(res, cfg)
    assert len(out.option_trades) == 1
    ot = out.option_trades[0]

    assert ot.entry_spot == pytest.approx(650.0)
    assert ot.exit_spot == pytest.approx(650.0)

    rem_hours = (pd.Timestamp('2025-01-06 16:00', tz=US_EASTERN) - t_entry).total_seconds() / 3600.0
    trading_t = rem_hours / (252.0 * 6.5)
    expected_mid = bs_price(
        650.0,
        ot.strike,
        trading_t,
        cfg.risk_free_rate,
        cfg.dividend_yield,
        0.20,
        'call',
    )
    assert ot.entry_premium - expected_mid >= 0.01 - 1e-9
    assert ot.spread_cost >= 0.02 * ot.contracts * 100 - 1e-9


def test_option_overlay_broker_presets() -> None:
    schwab_opt = OptionOverlayConfig.for_broker('schwab', dte=7)
    assert schwab_opt.commission_per_contract == pytest.approx(0.65)
    assert schwab_opt.dte == 7

    fosun_opt = OptionOverlayConfig.for_broker('fosun', target_delta=0.55)
    assert fosun_opt.commission_per_contract == pytest.approx(0.86)
    assert fosun_opt.target_delta == pytest.approx(0.55)

    with pytest.raises(ValueError, match='Unknown broker preset'):
        OptionOverlayConfig.for_broker('unknown_broker')
