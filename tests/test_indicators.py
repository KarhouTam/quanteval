"""Unit tests for Pine-exact indicator primitives and causal DSL evaluation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quanteval.dsl import (
    DEFAULT_REGISTRY,
    ComponentRegistry,
    EscapeHatchSpec,
    IndicatorSpec,
    ParamSpec,
    StrategySpec,
    bar_index,
    close,
    high,
    hl2,
    hlc3,
    iff,
    indicator_call,
    is_first_bar,
    is_last_bar,
    is_rth,
    lit,
    log,
    low,
    mtf,
    ohlc4,
    open_,
    param,
    ref,
    session_minute,
    sqrt,
    ta,
    volume,
)
from quanteval.exceptions import CompilationError, DSLError
from quanteval.indicators import (
    BUILTIN_INDICATORS,
    DSLEvaluator,
    adx,
    atr,
    barssince,
    bbands,
    call_builtin_indicator,
    cci,
    change,
    crossover,
    crossunder,
    donchian,
    ema,
    falling,
    highest,
    hma,
    keltner,
    linreg,
    lowest,
    macd,
    mfi,
    mom,
    obv,
    percentile_rank,
    rel_vol,
    rising,
    rma,
    roc,
    rsi,
    shift,
    sma,
    stdev,
    stoch,
    supertrend,
    tr,
    valuewhen,
    vwap,
    vwma,
    willr,
    wma,
    zscore,
)
from quanteval.indicators.primitives import (
    opening_range,
    session_cumsum,
    session_high,
    session_low,
    session_open,
    tod_avg,
)
from quanteval.pine import PineV6Compiler, PineV6Validator, PyneCoreCompiler
from quanteval.types import US_EASTERN, Timeframe


def _make_simple_df(
    closes: list[float], *, spread: float = 1.0, vol: float = 1000.0
) -> pd.DataFrame:
    n = len(closes)
    idx = pd.date_range('2025-01-06 09:30', periods=n, freq='5min', tz=US_EASTERN)
    c = np.array(closes, dtype=float)
    return pd.DataFrame(
        {
            'open': c,
            'high': c + spread,
            'low': c - spread,
            'close': c,
            'volume': np.full(n, vol, dtype=float),
        },
        index=idx,
    )


def test_ema_and_rma_exact_pine_seeding():
    s = pd.Series([10.0, 20.0, 30.0, 40.0, 50.0, 60.0])

    e = ema(s, 3)
    assert e.iloc[:2].isna().all()
    assert e.iloc[2] == pytest.approx(20.0)
    assert e.iloc[3] == pytest.approx(20.0 + 0.5 * (40.0 - 20.0))
    assert e.iloc[4] == pytest.approx(30.0 + 0.5 * (50.0 - 30.0))

    r = rma(s, 3)
    assert r.iloc[:2].isna().all()
    assert r.iloc[2] == pytest.approx(20.0)
    assert r.iloc[3] == pytest.approx((20.0 * 2.0 + 40.0) / 3.0)
    assert r.iloc[4] == pytest.approx((r.iloc[3] * 2.0 + 50.0) / 3.0)


def test_moving_averages_sma_wma_vwma_hma():
    s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
    v = pd.Series([10.0, 20.0, 30.0, 40.0, 50.0, 10.0, 10.0, 10.0, 10.0, 10.0])

    assert sma(s, 3).iloc[2] == pytest.approx(2.0)
    assert wma(s, 3).iloc[2] == pytest.approx((1.0 * 1 + 2.0 * 2 + 3.0 * 3) / 6.0)
    expected_vwma = (1.0 * 10 + 2.0 * 20 + 3.0 * 30) / (10 + 20 + 30)
    assert vwma(s, v, 3).iloc[2] == pytest.approx(expected_vwma)
    h = hma(s, 4)
    assert h.iloc[-1] == pytest.approx(10.0)


def test_rsi_wilder_exact_and_extremes():
    up_only = pd.Series([10.0, 11.0, 12.0, 13.0, 14.0, 15.0])
    r_up = rsi(up_only, 3)
    assert r_up.iloc[:3].isna().all()
    assert r_up.iloc[3] == pytest.approx(100.0)
    assert r_up.iloc[-1] == pytest.approx(100.0)

    down_only = pd.Series([15.0, 14.0, 13.0, 12.0, 11.0, 10.0])
    r_dn = rsi(down_only, 3)
    assert r_dn.iloc[3] == pytest.approx(0.0)

    mixed = pd.Series([10.0, 12.0, 11.0, 13.0, 12.0, 15.0])
    r_mix = rsi(mixed, 3)
    avg_u = (2.0 + 0.0 + 2.0) / 3.0
    avg_d = (0.0 + 1.0 + 0.0) / 3.0
    assert r_mix.iloc[3] == pytest.approx(100.0 - 100.0 / (1.0 + avg_u / avg_d))


def test_macd_hist_not_doubled(qqq_5m_bars):
    res = macd(qqq_5m_bars['close'], fast=12, slow=26, signal=9)
    assert set(res.keys()) == {'macd', 'signal', 'hist'}
    valid = res['hist'].dropna().index
    assert len(valid) > 100
    np.testing.assert_allclose(
        res['hist'].loc[valid],
        (res['macd'] - res['signal']).loc[valid],
        rtol=1e-12,
    )


def test_stdev_ddof0_and_bbands():
    s = pd.Series([2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0])
    sd = stdev(s, 8)
    assert sd.iloc[-1] == pytest.approx(2.0)
    assert sd.iloc[-1] != pytest.approx(s.std(ddof=1))

    bb = bbands(s, length=8, mult=2.0)
    assert set(bb.keys()) == {'upper', 'basis', 'lower', 'width', 'pct_b'}
    assert bb['basis'].iloc[-1] == pytest.approx(5.0)
    assert bb['upper'].iloc[-1] == pytest.approx(9.0)
    assert bb['lower'].iloc[-1] == pytest.approx(1.0)
    assert bb['width'].iloc[-1] == pytest.approx((9.0 - 1.0) / 5.0)
    assert bb['pct_b'].iloc[-1] == pytest.approx(1.0)


def test_atr_keltner_donchian_supertrend_adx(qqq_5m_bars):
    tr_s = tr(qqq_5m_bars)
    assert tr_s.iloc[0] == pytest.approx(qqq_5m_bars['high'].iloc[0] - qqq_5m_bars['low'].iloc[0])
    atr_s = atr(qqq_5m_bars, 14)
    np.testing.assert_allclose(atr_s.dropna(), rma(tr_s, 14).dropna(), rtol=1e-12)

    kc = keltner(qqq_5m_bars, length=20, mult=1.5, atr_length=10)
    assert set(kc.keys()) == {'upper', 'basis', 'lower'}
    assert (kc['upper'].dropna() > kc['basis'].dropna()).all()

    dc = donchian(qqq_5m_bars, length=20)
    assert set(dc.keys()) == {'upper', 'mid', 'lower'}
    valid = dc['mid'].dropna().index
    np.testing.assert_allclose(dc['mid'].loc[valid], ((dc['upper'] + dc['lower']) / 2.0).loc[valid])

    up_df = _make_simple_df([100.0 + i * 2.0 for i in range(40)], spread=0.5)
    st_up = supertrend(up_df, factor=2.0, atr_length=5)
    assert st_up['direction'].iloc[-1] == -1.0
    assert st_up['value'].iloc[-1] < up_df['close'].iloc[-1]

    dn_df = _make_simple_df([200.0 - i * 2.0 for i in range(40)], spread=0.5)
    st_dn = supertrend(dn_df, factor=2.0, atr_length=5)
    assert st_dn['direction'].iloc[-1] == 1.0
    assert st_dn['value'].iloc[-1] > dn_df['close'].iloc[-1]

    dmi = adx(qqq_5m_bars, length=14)
    assert set(dmi.keys()) == {'adx', 'plus_di', 'minus_di'}
    assert (dmi['adx'].dropna() >= 0.0).all()
    assert (dmi['adx'].dropna() <= 100.0).all()


def test_oscillators_and_volume_primitives(qqq_5m_bars):
    st = stoch(qqq_5m_bars, k_length=14, d_length=3, smooth_k=3)
    assert set(st.keys()) == {'k', 'd'}
    assert st['k'].dropna().between(0.0, 100.0).all()

    assert roc(qqq_5m_bars['close'], 5).iloc[5] == pytest.approx(
        100.0 * (qqq_5m_bars['close'].iloc[5] / qqq_5m_bars['close'].iloc[0] - 1.0)
    )
    assert mom(qqq_5m_bars['close'], 5).iloc[5] == pytest.approx(
        qqq_5m_bars['close'].iloc[5] - qqq_5m_bars['close'].iloc[0]
    )

    cci_s = cci(qqq_5m_bars, 20)
    assert cci_s.iloc[:19].isna().all()
    assert np.isfinite(cci_s.iloc[19:]).all()

    mfi_s = mfi(qqq_5m_bars, 14)
    assert mfi_s.dropna().between(0.0, 100.0).all()

    wr_s = willr(qqq_5m_bars, 14)
    assert wr_s.dropna().between(-100.0, 0.0).all()

    obv_s = obv(qqq_5m_bars)
    assert obv_s.iloc[0] == 0.0
    assert len(obv_s) == len(qqq_5m_bars)

    rv_s = rel_vol(qqq_5m_bars, 20)
    assert rv_s.iloc[:19].isna().all()
    assert (rv_s.dropna() > 0.0).all()


def test_vwap_resets_daily_us_eastern(qqq_5m_bars):
    v = vwap(qqq_5m_bars)
    hlc3_s = (qqq_5m_bars['high'] + qqq_5m_bars['low'] + qqq_5m_bars['close']) / 3.0
    dates = qqq_5m_bars.index.normalize()
    first_bars = dates != pd.Series(dates, index=qqq_5m_bars.index).shift(1)
    assert first_bars.sum() == 20
    np.testing.assert_allclose(v[first_bars], hlc3_s[first_bars], rtol=1e-12)


def test_rolling_and_signal_primitives():
    a = pd.Series([1.0, 2.0, 3.0, 2.0, 1.0, 4.0, 5.0, 6.0])
    b = pd.Series([2.5, 2.5, 2.5, 2.5, 2.5, 2.5, 2.5, 2.5])

    assert highest(a, 3).iloc[2] == 3.0
    assert lowest(a, 3).iloc[4] == 1.0
    assert change(a, 2).iloc[2] == 2.0
    assert shift(a, 1).iloc[1] == 1.0
    assert crossover(a, b).tolist() == [False, False, True, False, False, True, False, False]
    assert crossunder(a, b).tolist() == [False, False, False, True, False, False, False, False]
    assert rising(a, 2).tolist() == [False, False, True, False, False, False, True, True]
    assert falling(a, 2).tolist() == [False, False, False, False, True, False, False, False]

    cond = pd.Series([False, True, False, False, True, False])
    src = pd.Series([10.0, 20.0, 30.0, 40.0, 50.0, 60.0])
    assert barssince(cond).iloc[0] != barssince(cond).iloc[0]
    assert barssince(cond).iloc[1:].tolist() == [0.0, 1.0, 2.0, 0.0, 1.0]
    assert valuewhen(cond, src, 0).iloc[1:].tolist() == [20.0, 20.0, 20.0, 50.0, 50.0]
    assert valuewhen(cond, src, 1).iloc[4:].tolist() == [20.0, 20.0]

    linear = pd.Series([10.0, 12.0, 14.0, 16.0, 18.0, 20.0])
    assert linreg(linear, 4, 0).iloc[-1] == pytest.approx(20.0)
    assert linreg(linear, 4, 1).iloc[-1] == pytest.approx(18.0)
    assert percentile_rank(linear, 4).iloc[-1] == pytest.approx(100.0)
    assert zscore(linear, 4).iloc[-1] == pytest.approx((20.0 - 17.0) / np.std([14, 16, 18, 20]))


def test_builtin_dispatch_and_errors(qqq_5m_bars):
    expected_names = {
        'sma',
        'ema',
        'wma',
        'rma',
        'vwma',
        'hma',
        'rsi',
        'macd',
        'stoch',
        'roc',
        'mom',
        'cci',
        'mfi',
        'willr',
        'tr',
        'atr',
        'stdev',
        'bbands',
        'keltner',
        'donchian',
        'supertrend',
        'adx',
        'vwap',
        'obv',
        'rel_vol',
        'highest',
        'lowest',
        'change',
        'shift',
        'crossover',
        'crossunder',
        'rising',
        'falling',
        'barssince',
        'valuewhen',
        'zscore',
        'percentile_rank',
        'linreg',
    }
    assert expected_names.issubset(BUILTIN_INDICATORS.keys())

    h = call_builtin_indicator(
        'macd', qqq_5m_bars, {'fast': 12, 'slow': 26, 'signal': 9}, output='hist'
    )
    assert len(h) == len(qqq_5m_bars)

    with pytest.raises(DSLError):
        call_builtin_indicator('nonexistent_indicator', qqq_5m_bars, {})
    with pytest.raises(DSLError):
        call_builtin_indicator('macd', qqq_5m_bars, {}, output='bad_output')
    with pytest.raises(DSLError):
        call_builtin_indicator('sma', qqq_5m_bars, {'length': 10}, output='extra')


def test_dsl_evaluator_builtin_series_and_expressions(qqq_5m_bars):
    ev = DSLEvaluator()
    assert len(ev.evaluate_expr(open_, qqq_5m_bars)) == len(qqq_5m_bars)
    np.testing.assert_allclose(
        ev.evaluate_expr(hl2, qqq_5m_bars), (qqq_5m_bars['high'] + qqq_5m_bars['low']) / 2.0
    )
    np.testing.assert_allclose(
        ev.evaluate_expr(hlc3, qqq_5m_bars),
        (qqq_5m_bars['high'] + qqq_5m_bars['low'] + qqq_5m_bars['close']) / 3.0,
    )
    np.testing.assert_allclose(
        ev.evaluate_expr(ohlc4, qqq_5m_bars),
        (qqq_5m_bars['open'] + qqq_5m_bars['high'] + qqq_5m_bars['low'] + qqq_5m_bars['close'])
        / 4.0,
    )
    assert ev.evaluate_expr(bar_index, qqq_5m_bars).iloc[0] == 0.0
    assert ev.evaluate_expr(session_minute, qqq_5m_bars).iloc[0] == 0.0
    assert ev.evaluate_expr(session_minute, qqq_5m_bars).iloc[1] == 5.0
    assert ev.evaluate_expr(is_rth, qqq_5m_bars).all()
    assert ev.evaluate_expr(is_first_bar, qqq_5m_bars).sum() == 20
    assert ev.evaluate_expr(is_last_bar, qqq_5m_bars).sum() == 20

    expr = iff(close > open_, abs(high - low), log(volume))
    out = ev.evaluate_expr(expr, qqq_5m_bars)
    assert np.isfinite(out).all()


def test_dsl_evaluator_indicator_spec_and_custom_registry(qqq_5m_bars):
    reg = ComponentRegistry()
    reg.register_custom_indicator(
        'custom_mid',
        lambda df, args: (df['high'] + df['low']) * float(args.get('scale', 0.5)),
    )

    embedded = IndicatorSpec(
        name='ema_spread',
        params={
            'fast': ParamSpec(type='int', default=5),
            'slow': ParamSpec(type='int', default=10),
        },
        lets={'f': ta.ema(close, param('fast')).build(), 's': ta.ema(close, param('slow')).build()},
        outputs={'spread': (ref('f') - ref('s')).build()},
    )
    escape_ind = IndicatorSpec(
        name='py_escape_ind',
        params={'scale': ParamSpec(type='float', default=0.5)},
        escape_hatch=EscapeHatchSpec(kind='python', registry_name='custom_mid'),
    )

    strat = StrategySpec(
        name='combo_test',
        timeframe=Timeframe.M5,
        indicators={'ema_spread': embedded},
        lets={
            'sp': indicator_call('ema_spread', output='spread', fast=5, slow=10).build(),
            'cm': indicator_call('custom_mid', scale=0.5).build(),
        },
        long_entry=((ref('sp') > 0) & (close > ref('cm'))).build(),
        plots={'spread': ref('sp').build()},
    )

    ev = DSLEvaluator(registry=reg)
    esc_out = ev.evaluate_indicator(escape_ind, qqq_5m_bars)
    np.testing.assert_allclose(esc_out['value'], (qqq_5m_bars['high'] + qqq_5m_bars['low']) * 0.5)

    strat_eval = ev.evaluate_strategy(strat, qqq_5m_bars)
    assert strat_eval.long_entry is not None
    assert strat_eval.long_entry.dtype == bool
    assert 'spread' in strat_eval.plots


def test_mtf_causal_zero_lookahead_invariance(qqq_5m_bars):
    ev = DSLEvaluator()
    mtf_expr = mtf(Timeframe.H1, ta.ema(close, 3)).build()

    base_out = ev.evaluate_expr(mtf_expr, qqq_5m_bars)

    day_start = qqq_5m_bars.index[0].normalize()
    first_hour_mask = (qqq_5m_bars.index >= day_start + pd.Timedelta(hours=9, minutes=30)) & (
        qqq_5m_bars.index < day_start + pd.Timedelta(hours=10, minutes=30)
    )
    assert base_out[first_hour_mask].isna().all()

    target_day = qqq_5m_bars.index[0].normalize() + pd.Timedelta(days=1)
    bucket_start = target_day + pd.Timedelta(hours=10, minutes=30)
    bucket_end = target_day + pd.Timedelta(hours=11, minutes=30)
    perturb_bar = target_day + pd.Timedelta(hours=11, minutes=25)

    perturbed = qqq_5m_bars.copy()
    perturbed.loc[perturb_bar, ['open', 'high', 'low', 'close']] *= 5.0
    perturbed_out = ev.evaluate_expr(mtf_expr, perturbed)

    before_bucket_close = qqq_5m_bars.index < bucket_end
    pd.testing.assert_series_equal(
        base_out[before_bucket_close],
        perturbed_out[before_bucket_close],
        check_exact=True,
    )

    at_or_after_close = qqq_5m_bars.index >= bucket_end
    assert not np.allclose(
        base_out[at_or_after_close].to_numpy(),
        perturbed_out[at_or_after_close].to_numpy(),
        equal_nan=True,
    )

    in_bucket_mask = (qqq_5m_bars.index >= bucket_start) & (qqq_5m_bars.index < bucket_end)
    assert base_out[in_bucket_mask].nunique() == 1


def test_mtf_4h_and_1d_external_htf_zero_leakage(qqq_5m_bars):
    ev = DSLEvaluator()

    mtf_4h = ev.evaluate_expr(mtf(Timeframe.H4, close).build(), qqq_5m_bars)
    day0 = qqq_5m_bars.index[0].normalize()
    morning0 = qqq_5m_bars.index < day0 + pd.Timedelta(hours=13, minutes=30)
    afternoon0 = (qqq_5m_bars.index >= day0 + pd.Timedelta(hours=13, minutes=30)) & (
        qqq_5m_bars.index < day0 + pd.Timedelta(hours=16)
    )
    assert mtf_4h[morning0].isna().all()
    morning0_last_close = qqq_5m_bars.loc[morning0, 'close'].iloc[-1]
    np.testing.assert_allclose(mtf_4h[afternoon0], morning0_last_close)

    daily = qqq_5m_bars.groupby(qqq_5m_bars.index.normalize()).agg(
        {'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last', 'volume': 'sum'}
    )
    daily.index = pd.DatetimeIndex(daily.index, tz=US_EASTERN)

    mtf_1d = ev.evaluate_expr(
        mtf(Timeframe.D1, close).build(),
        qqq_5m_bars,
        htf_data={Timeframe.D1: daily},
    )
    day0_mask = qqq_5m_bars.index.normalize() == day0
    day1 = daily.index[1].normalize()
    day1_mask = qqq_5m_bars.index.normalize() == day1
    assert mtf_1d[day0_mask].isna().all()
    np.testing.assert_allclose(mtf_1d[day1_mask], daily['close'].iloc[0])


def test_unary_sqrt_and_session_primitives(qqq_5m_bars):
    ev = DSLEvaluator()
    assert (ev.evaluate_expr(sqrt(lit(9.0)), qqq_5m_bars) == 3.0).all()
    assert (ev.evaluate_expr(sqrt(lit(0.0)), qqq_5m_bars) == 0.0).all()
    assert ev.evaluate_expr(sqrt(lit(-1.0)), qqq_5m_bars).isna().all()

    new_names = {
        'session_open',
        'session_high',
        'session_low',
        'session_cumsum',
        'opening_range',
        'tod_avg',
    }
    assert new_names.issubset(BUILTIN_INDICATORS.keys())
    assert len(BUILTIN_INDICATORS) == 44

    dates = qqq_5m_bars.index.normalize()
    so = session_open(qqq_5m_bars)
    pd.testing.assert_series_equal(so, ev.evaluate_expr(ta.session_open(), qqq_5m_bars))
    for _day, grp in qqq_5m_bars.groupby(dates):
        np.testing.assert_allclose(so.loc[grp.index], grp['open'].iloc[0])

    nan_src = qqq_5m_bars['open'].copy()
    nan_src.iloc[0] = np.nan
    so_nan = session_open(qqq_5m_bars, nan_src)
    day0_mask = dates == dates[0]
    assert so_nan[day0_mask].isna().all()
    assert so_nan[~day0_mask].notna().all()

    sh = session_high(qqq_5m_bars)
    sl = session_low(qqq_5m_bars)
    pd.testing.assert_series_equal(sh, ev.evaluate_expr(ta.session_high(), qqq_5m_bars))
    pd.testing.assert_series_equal(sl, ev.evaluate_expr(ta.session_low(), qqq_5m_bars))
    np.testing.assert_allclose(sh, qqq_5m_bars['high'].groupby(dates).cummax())
    np.testing.assert_allclose(sl, qqq_5m_bars['low'].groupby(dates).cummin())

    sc = session_cumsum(qqq_5m_bars, qqq_5m_bars['volume'])
    pd.testing.assert_series_equal(sc, ev.evaluate_expr(ta.session_cumsum(volume), qqq_5m_bars))
    np.testing.assert_allclose(sc, qqq_5m_bars['volume'].groupby(dates).cumsum())
    first_bars = dates != pd.Series(dates, index=qqq_5m_bars.index).shift(1)
    np.testing.assert_allclose(sc[first_bars], qqq_5m_bars['volume'][first_bars])

    vol_with_nan = qqq_5m_bars['volume'].copy()
    vol_with_nan.iloc[0] = np.nan
    sc_nan = session_cumsum(qqq_5m_bars, vol_with_nan)
    assert sc_nan.iloc[0] == 0.0
    assert sc_nan.iloc[1] == pytest.approx(qqq_5m_bars['volume'].iloc[1])


def test_opening_range_timeframe_agnostic(qqq_1m_bars, qqq_5m_bars):
    ev = DSLEvaluator()
    for df in (qqq_1m_bars, qqq_5m_bars):
        res = opening_range(df, minutes=15)
        assert list(res.keys()) == ['high', 'low', 'mid', 'width', 'ready']
        pd.testing.assert_series_equal(res['high'], ev.evaluate_expr(ta.opening_range(15), df))
        pd.testing.assert_series_equal(
            res['ready'], ev.evaluate_expr(ta.opening_range(15, output='ready'), df)
        )

        dates = df.index.normalize()
        mins = (df.index.hour - 9) * 60 + (df.index.minute - 30)
        for _day, grp in df.groupby(dates):
            g_mins = mins[df.index.isin(grp.index)]
            open_mask = (g_mins >= 0) & (g_mins < 15)
            post_mask = g_mins >= 15
            open_idx = grp.index[open_mask]
            post_idx = grp.index[post_mask]
            expected_hi = grp.loc[open_idx, 'high'].max()
            expected_lo = grp.loc[open_idx, 'low'].min()

            assert (res['ready'].loc[open_idx] == 0.0).all()
            assert (res['ready'].loc[post_idx] == 1.0).all()
            np.testing.assert_allclose(res['high'].loc[post_idx], expected_hi)
            np.testing.assert_allclose(res['low'].loc[post_idx], expected_lo)
            np.testing.assert_allclose(res['mid'].loc[post_idx], (expected_hi + expected_lo) * 0.5)
            np.testing.assert_allclose(res['width'].loc[post_idx], expected_hi - expected_lo)

    late_only = qqq_5m_bars.loc[qqq_5m_bars.index.hour >= 10].iloc[:10]
    late_res = opening_range(late_only, minutes=15)
    assert (late_res['ready'] == 0.0).all()
    assert late_res['high'].isna().all()


def test_tod_avg_half_day_and_zero_lookahead(qqq_5m_bars):
    dates = qqq_5m_bars.index.normalize()
    unique_days = dates.unique()
    half_day = unique_days[3]
    mins = (qqq_5m_bars.index.hour - 9) * 60 + (qqq_5m_bars.index.minute - 30)
    keep_mask = ~((dates == half_day) & (mins >= 210))
    df = qqq_5m_bars.loc[keep_mask].copy()

    ev = DSLEvaluator()
    out = tod_avg(df, df['volume'], days=5)
    pd.testing.assert_series_equal(out, ev.evaluate_expr(ta.tod_avg(volume, 5), df))

    df_dates = df.index.normalize()
    df_mins = (df.index.hour - 9) * 60 + (df.index.minute - 30)

    m_morning = df_mins == 15
    morning_vals = df.loc[m_morning, 'volume']
    morning_out = out.loc[m_morning]
    assert morning_out.iloc[:5].isna().all()
    assert morning_out.iloc[5] == pytest.approx(morning_vals.iloc[:5].mean())
    assert morning_out.iloc[6] == pytest.approx(morning_vals.iloc[1:6].mean())

    m_afternoon = df_mins == 240
    afternoon_vals = df.loc[m_afternoon, 'volume']
    afternoon_out = out.loc[m_afternoon]
    assert (df_dates[m_afternoon] != half_day).all()
    assert afternoon_out.iloc[:5].isna().all()
    assert afternoon_out.iloc[5] == pytest.approx(afternoon_vals.iloc[:5].mean())
    day5_ts = unique_days[5] + pd.Timedelta(hours=13, minutes=30)
    day6_ts = unique_days[6] + pd.Timedelta(hours=13, minutes=30)
    assert np.isnan(out.loc[day5_ts])
    prior_5_afternoons = [
        df.loc[unique_days[d] + pd.Timedelta(hours=13, minutes=30), 'volume']
        for d in (0, 1, 2, 4, 5)
    ]
    assert out.loc[day6_ts] == pytest.approx(np.mean(prior_5_afternoons))

    perturb_ts = unique_days[7] + pd.Timedelta(hours=10, minutes=0)
    next_day_ts = unique_days[8] + pd.Timedelta(hours=10, minutes=0)
    perturbed = df.copy()
    perturbed.loc[perturb_ts, 'volume'] *= 100.0
    perturbed_out = tod_avg(perturbed, perturbed['volume'], days=5)

    pd.testing.assert_series_equal(
        out.loc[:perturb_ts],
        perturbed_out.loc[:perturb_ts],
        check_exact=True,
    )
    assert out.loc[next_day_ts] != pytest.approx(perturbed_out.loc[next_day_ts])


def test_transitive_indicator_composition_and_cycle_detection(qqq_5m_bars):
    reg = ComponentRegistry()
    ind_a = IndicatorSpec(
        name='base_ema_ind',
        params={'n': ParamSpec(type='int', default=10, min=2, max=50)},
        outputs={'val': ta.ema(close, param('n')).build()},
    )
    ind_b = IndicatorSpec(
        name='derived_ema_diff',
        params={'n': ParamSpec(type='int', default=10, min=2, max=50)},
        lets={'base': indicator_call('base_ema_ind', n=param('n')).build()},
        outputs={'diff': (close - ref('base')).build()},
    )
    ind_mtf_child = IndicatorSpec(
        name='mtf_child_hi',
        outputs={'hi': mtf(Timeframe.D1, high).build()},
    )
    ind_mtf_parent = IndicatorSpec(
        name='mtf_parent_dist',
        lets={'hi': indicator_call('mtf_child_hi', output='hi').build()},
        outputs={'dist': (close - ref('hi')).build()},
    )
    reg.register_indicator(ind_a)
    reg.register_indicator(ind_b)
    reg.register_indicator(ind_mtf_child)
    reg.register_indicator(ind_mtf_parent)

    ev = DSLEvaluator(registry=reg)
    res_b = ev.evaluate_indicator(ind_b, qqq_5m_bars)
    expected = qqq_5m_bars['close'] - ema(qqq_5m_bars['close'], 10)
    np.testing.assert_allclose(res_b['diff'].dropna(), expected.dropna(), rtol=1e-12)

    pine_b = PineV6Compiler(registry=reg).compile_indicator(ind_b)
    assert PineV6Validator.validate(pine_b).valid
    assert '_ind_base_ema_ind(' in pine_b

    pyne_b = PyneCoreCompiler(registry=reg).compile_indicator(ind_b)
    compile(pyne_b, 'derived_ema_diff.py', 'exec')

    pine_mtf = PineV6Compiler(registry=reg).compile_indicator(ind_mtf_parent)
    assert PineV6Validator.validate(pine_mtf).valid
    sec_lines = [line for line in pine_mtf.splitlines() if 'request.security(' in line]
    assert len(sec_lines) == 1
    assert not sec_lines[0].startswith(' ')

    pyne_mtf = PyneCoreCompiler(registry=reg).compile_indicator(ind_mtf_parent)
    compile(pyne_mtf, 'mtf_parent_dist.py', 'exec')

    cyc_a = IndicatorSpec(
        name='cyc_a',
        outputs={'v': indicator_call('cyc_b', output='v').build()},
    )
    cyc_b = IndicatorSpec(
        name='cyc_b',
        outputs={'v': indicator_call('cyc_a', output='v').build()},
    )
    reg.register_indicator(cyc_a)
    reg.register_indicator(cyc_b)

    with pytest.raises(DSLError, match='Circular'):
        ev.evaluate_indicator(cyc_a, qqq_5m_bars)
    with pytest.raises(CompilationError, match='Circular'):
        PineV6Compiler(registry=reg).compile_indicator(cyc_a)
    with pytest.raises(CompilationError, match='Circular'):
        PyneCoreCompiler(registry=reg).compile_indicator(cyc_a)


def test_vwap_stdev_bands_accuracy_and_flat_bar_safety(qqq_5m_bars):
    yaml_path = (
        Path(__file__).resolve().parent.parent / 'library' / 'indicators' / 'vwap_stdev_bands.yaml'
    )
    spec = IndicatorSpec.load(yaml_path)
    out = DSLEvaluator().evaluate_indicator(spec, qqq_5m_bars)

    expected_vwap = vwap(qqq_5m_bars)
    np.testing.assert_allclose(out['vwap'], expected_vwap, rtol=0.0, atol=1e-10)

    hlc3_s = (qqq_5m_bars['high'] + qqq_5m_bars['low'] + qqq_5m_bars['close']) / 3.0
    vol_s = qqq_5m_bars['volume']
    expected_stdev = pd.Series(index=qqq_5m_bars.index, dtype=float)
    for _day, grp in qqq_5m_bars.groupby(qqq_5m_bars.index.normalize()):
        p = hlc3_s.loc[grp.index].to_numpy(dtype=float)
        v = vol_s.loc[grp.index].to_numpy(dtype=float)
        sd = np.empty(len(p), dtype=float)
        for i in range(len(p)):
            w = v[: i + 1]
            w_sum = float(w.sum())
            mean_p = float(np.dot(w, p[: i + 1]) / w_sum)
            sd[i] = float(np.sqrt(np.dot(w, (p[: i + 1] - mean_p) ** 2) / w_sum))
        expected_stdev.loc[grp.index] = sd

    np.testing.assert_allclose(out['stdev'], expected_stdev, rtol=0.0, atol=1e-10)
    np.testing.assert_allclose(out['upper_1s'], out['vwap'] + out['stdev'], rtol=0.0, atol=1e-10)
    np.testing.assert_allclose(out['lower_1s'], out['vwap'] - out['stdev'], rtol=0.0, atol=1e-10)
    np.testing.assert_allclose(
        out['upper_2s'], out['vwap'] + 2.0 * out['stdev'], rtol=0.0, atol=1e-10
    )
    np.testing.assert_allclose(
        out['lower_2s'], out['vwap'] - 2.0 * out['stdev'], rtol=0.0, atol=1e-10
    )

    edge_df = qqq_5m_bars.copy()
    for pos in (0, 1, 78, 79, 160):
        px = float(edge_df['close'].iloc[pos])
        edge_df.iloc[pos, edge_df.columns.get_loc('open')] = px
        edge_df.iloc[pos, edge_df.columns.get_loc('high')] = px
        edge_df.iloc[pos, edge_df.columns.get_loc('low')] = px
        edge_df.iloc[pos, edge_df.columns.get_loc('close')] = px
    edge_df.iloc[0, edge_df.columns.get_loc('volume')] = 0.0
    edge_df.iloc[79, edge_df.columns.get_loc('volume')] = 0.0

    edge_out = DSLEvaluator().evaluate_indicator(spec, edge_df)
    for series in edge_out.values():
        assert not np.isinf(series.to_numpy(dtype=float)).any()
    assert np.isfinite(edge_out['stdev']).all()
    assert (edge_out['stdev'] >= 0.0).all()


def test_intraday_library_indicators_flat_and_zero_volume_bars(qqq_5m_bars):
    expected_names = {
        'vwap_stdev_bands',
        'vwap_atr_bands',
        'prior_day_levels',
        'overnight_gap',
        'opening_range_levels',
        'noise_area_bands',
        'ema_pullback_trend',
        'ema_trend_ribbon',
        'intraday_trend_regime',
        'intraday_momentum_returns',
        'mtf_trend_alignment',
        'volatility_regime',
        'intraday_range_exhaustion',
        'muse_regime_squeeze',
        'tod_rvol',
        'intraday_volume_pressure',
        'rsi_pullback',
        'macd_atr_momentum',
        'stoch_oscillator',
        'intraday_session_phase',
    }
    valid_roles = {'location', 'trend', 'volatility', 'participation', 'oscillator', 'session'}
    registered = set(DEFAULT_REGISTRY.list_indicators())
    assert expected_names.issubset(registered)
    for name in expected_names:
        ind_spec = DEFAULT_REGISTRY.get_indicator(name)
        assert ind_spec.metadata.get('role') in valid_roles

    edge_df = qqq_5m_bars.copy()
    for pos in (0, 1, 78, 79, 160):
        px = float(edge_df['close'].iloc[pos])
        edge_df.iloc[pos, edge_df.columns.get_loc('open')] = px
        edge_df.iloc[pos, edge_df.columns.get_loc('high')] = px
        edge_df.iloc[pos, edge_df.columns.get_loc('low')] = px
        edge_df.iloc[pos, edge_df.columns.get_loc('close')] = px
    edge_df.iloc[0, edge_df.columns.get_loc('volume')] = 0.0
    edge_df.iloc[78, edge_df.columns.get_loc('volume')] = 0.0
    edge_df.iloc[79, edge_df.columns.get_loc('volume')] = 0.0

    ind_dir = Path(__file__).resolve().parent.parent / 'library' / 'indicators'
    ev = DSLEvaluator()

    vol_out = ev.evaluate_indicator(
        IndicatorSpec.load(ind_dir / 'intraday_volume_pressure.yaml'), edge_df
    )
    for series in vol_out.values():
        assert not np.isinf(series.to_numpy(dtype=float)).any()
    delta_ratio = vol_out['session_delta_ratio']
    assert np.isfinite(delta_ratio).all()
    assert delta_ratio.between(-1.0, 1.0).all()

    exh_out = ev.evaluate_indicator(
        IndicatorSpec.load(ind_dir / 'intraday_range_exhaustion.yaml'), edge_df
    )
    for series in exh_out.values():
        assert not np.isinf(series.to_numpy(dtype=float)).any()


def test_scalar_arg_rejects_dynamic_series_and_causal_is_last_bar(qqq_5m_bars, qqq_1d_bars):
    ev = DSLEvaluator()
    with pytest.raises(DSLError, match='dynamic Series'):
        ev.evaluate_expr(indicator_call('sma', source=close, length=bar_index), qqq_5m_bars)

    day1 = qqq_5m_bars.index.normalize().unique()[0]
    half_day_df = qqq_5m_bars[
        ~((qqq_5m_bars.index.normalize() == day1) & (qqq_5m_bars.index.hour >= 13))
    ]
    last_flags = ev.evaluate_expr(is_last_bar, half_day_df, base_timeframe=Timeframe.M5)
    assert not bool(last_flags.loc[day1 + pd.Timedelta(hours=12, minutes=55)])
    assert int(last_flags.sum()) == 19

    assert bool(ev.evaluate_expr(is_last_bar, qqq_1d_bars).all())

    eth_row = qqq_5m_bars.iloc[[0]].copy()
    eth_row.index = pd.DatetimeIndex([day1 + pd.Timedelta(hours=16, minutes=5)], name='timestamp')
    with_eth = pd.concat([qqq_5m_bars.iloc[:78], eth_row])
    eth_flags = ev.evaluate_expr(is_last_bar, with_eth, base_timeframe=Timeframe.M5)
    assert bool(eth_flags.loc[day1 + pd.Timedelta(hours=15, minutes=55)])
    assert not bool(eth_flags.loc[day1 + pd.Timedelta(hours=16, minutes=5)])


def test_vwap_stdev_bands_bar0_fp_dust_and_evaluator_memoization(qqq_5m_bars, monkeypatch):
    ind_dir = Path(__file__).resolve().parent.parent / 'library' / 'indicators'
    vwap_spec = IndicatorSpec.load(ind_dir / 'vwap_stdev_bands.yaml')

    idx = pd.DatetimeIndex(
        [
            '2026-12-23 09:30',
            '2026-12-23 09:35',
            '2026-12-23 09:40',
        ],
        tz=US_EASTERN,
    )
    bar0_df = pd.DataFrame(
        {
            'open': [610.52, 613.05, 613.40],
            'high': [613.05, 613.80, 614.00],
            'low': [610.32, 612.80, 613.10],
            'close': [613.05, 613.40, 613.90],
            'volume': [3_300_972.0, 1_412_300.0, 1_398_450.0],
        },
        index=idx,
    )
    ev = DSLEvaluator()
    out = ev.evaluate_indicator(vwap_spec, bar0_df)
    assert float(out['zscore'].iloc[0]) == 0.0
    assert abs(float(out['zscore'].iloc[1])) < 10.0

    strat_dir = Path(__file__).resolve().parent.parent / 'library' / 'strategies'
    strat = StrategySpec.load(strat_dir / 'qqq_5m_ema_pullback_pd_levels.yaml')
    calls: list[str] = []
    orig = DSLEvaluator.evaluate_indicator

    def counting_eval(self, spec, *args, **kwargs):
        calls.append(spec.name)
        return orig(self, spec, *args, **kwargs)

    monkeypatch.setattr(DSLEvaluator, 'evaluate_indicator', counting_eval)
    ev.evaluate_strategy(strat, qqq_5m_bars.iloc[: 5 * 78])
    assert calls.count('ema_pullback_trend') == 1
    assert calls.count('prior_day_levels') == 1
