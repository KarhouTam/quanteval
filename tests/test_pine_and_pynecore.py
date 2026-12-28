"""End-to-end tests for Pine v6 compiler/validator, real PyneCore execution, and parity."""

from __future__ import annotations

import copy
import csv
from pathlib import Path

import pandas as pd
import pytest

from quanteval.contracts import BacktestEngine, ParityVerifier, ScriptCompiler
from quanteval.dsl import (
    EscapeHatchSpec,
    IndicatorSpec,
    ParamSpec,
    StrategySpec,
    close,
    hlc3,
    indicator_call,
    mtf,
    param,
    ref,
    ta,
)
from quanteval.exceptions import CompilationError
from quanteval.pine import (
    PineV6Compiler,
    PineV6Validator,
    PyneCoreBackend,
    PyneCoreCompiler,
    TradingViewParityChecker,
)
from quanteval.types import CostConfig, RiskConfig, SessionConfig, Side, Timeframe


def _write_tv_trades_csv(path: Path, trades, *, reverse_order: bool = False) -> None:
    headers = [
        'Trade #',
        'Type',
        'Signal',
        'Date/Time',
        'Price USD',
        'Contracts',
        'Profit USD',
        'Profit %',
        'Run-up %',
        'Drawdown %',
    ]
    rows: list[list[str]] = []
    ordered = list(reversed(trades)) if reverse_order else list(trades)
    for t in ordered:
        side_label = 'Long' if t.side is Side.LONG else 'Short'
        entry_row = [
            str(t.trade_id),
            f'Entry {side_label}',
            side_label,
            t.entry_time.strftime('%Y-%m-%d %H:%M'),
            f'{t.entry_price:.2f}',
            f'{t.qty:.4f}',
            '',
            '',
            '',
            '',
        ]
        exit_row = [
            str(t.trade_id),
            f'Exit {side_label}',
            t.exit_reason.value,
            t.exit_time.strftime('%Y-%m-%d %H:%M'),
            f'{t.exit_price:.2f}',
            f'{t.qty:.4f}',
            f'{t.net_pnl:.2f}',
            f'{t.return_pct * 100.0:.4f}%',
            f'{t.mfe_pct * 100.0:.4f}%',
            f'{abs(t.mae_pct) * 100.0:.4f}%',
        ]
        if reverse_order:
            rows.extend([exit_row, entry_row])
        else:
            rows.extend([entry_row, exit_row])

    with path.open('w', encoding='utf-8', newline='') as fh:
        writer = csv.writer(fh)
        writer.writerow(headers)
        writer.writerows(rows)


def test_protocol_conformance():
    assert isinstance(PineV6Compiler(), ScriptCompiler)
    assert isinstance(PyneCoreCompiler(), ScriptCompiler)
    assert isinstance(PyneCoreBackend(), BacktestEngine)
    assert isinstance(TradingViewParityChecker(), ParityVerifier)


def test_pine_v6_compile_strategy_and_indicator_modes(sample_ema_cross_strategy):
    compiler = PineV6Compiler()

    strat_code = compiler.compile_strategy(sample_ema_cross_strategy, mode='strategy')
    res_strat = PineV6Validator.validate(strat_code)
    assert res_strat.valid, res_strat.errors
    assert '//@version=6' in strat_code
    assert 'strategy("qqq_ema_cross_5m"' in strat_code
    assert 'request.security(syminfo.tickerid, "60"' in strat_code
    assert 'barmerge.lookahead_on' in strat_code
    assert '[1]' in strat_code
    assert '0930-1600' in strat_code
    assert 'strategy.entry("Long", strategy.long)' in strat_code
    assert 'strategy.entry("Short", strategy.short)' in strat_code
    assert 'strategy.exit("Long Exit"' in strat_code
    assert 'strategy.close_all(comment="eod_flatten")' in strat_code
    assert 'plot(' in strat_code

    ind_code = compiler.compile_strategy(sample_ema_cross_strategy, mode='indicator')
    res_ind = PineV6Validator.validate(ind_code)
    assert res_ind.valid, res_ind.errors
    assert 'indicator("qqq_ema_cross_5m [Signals]"' in ind_code
    assert 'plotshape(long_entry_cond' in ind_code
    assert 'plotshape(short_entry_cond' in ind_code
    assert 'alert(' in ind_code
    assert 'alertcondition(long_entry_cond' in ind_code
    assert '"strategy":"qqq_ema_cross_5m"' in ind_code


def test_pine_v6_compile_indicator_spec_and_embedded_helpers():
    band_ind = IndicatorSpec(
        name='custom_band',
        overlay=True,
        params={'len': ParamSpec(type='int', default=20, min=5, max=100, step=1)},
        lets={
            'mid': ta.ema(close, param('len')).build(),
            'sd': ta.stdev(close, param('len')).build(),
        },
        outputs={
            'upper': (ref('mid') + ref('sd') * 2.0).build(),
            'lower': (ref('mid') - ref('sd') * 2.0).build(),
        },
    )

    compiler = PineV6Compiler()
    ind_code = compiler.compile_indicator(band_ind)
    res_ind = PineV6Validator.validate(ind_code)
    assert res_ind.valid, res_ind.errors
    assert 'indicator("custom_band", overlay=true)' in ind_code
    assert 'input.int(20' in ind_code
    assert 'plot(' in ind_code

    strat = StrategySpec(
        name='embedded_and_ta_showcase',
        timeframe=Timeframe.M5,
        params={'len': ParamSpec(type='int', default=14, min=5, max=50)},
        indicators={'custom_band': band_ind},
        lets={
            'cb_hi': indicator_call('custom_band', output='upper', len=param('len')).build(),
            'macd_h': ta.macd(close, 12, 26, 9, output='hist').build(),
            'bb_pct': ta.bbands(close, 20, 2.0, output='pct_b').build(),
            'stoch_k': ta.stoch(14, 3, 3, output='k').build(),
            'kc_up': ta.keltner(20, 1.5, 10, output='upper').build(),
            'dc_mid': ta.donchian(20, output='mid').build(),
            'st_dir': ta.supertrend(3.0, 10, output='direction').build(),
            'adx_v': ta.adx(14, output='adx').build(),
            'vw': ta.vwap(hlc3).build(),
            'zs': ta.zscore(close, 20).build(),
            'rv': ta.rel_vol(20).build(),
            'pr': ta.percentile_rank(close, 20).build(),
            'lr': ta.linreg(close, 20, 0).build(),
            'prev_lr': ref('lr').shift(1).build(),
            'htf_macd_ok': mtf(Timeframe.H1, ta.macd(close, 12, 26, 9, output='hist') > 0).build(),
        },
        long_entry=(
            (close > ref('vw'))
            & ref('htf_macd_ok')
            & (ref('macd_h') > 0)
            & (ref('st_dir') < 0)
            & (ref('adx_v') > 15)
            & (ref('rv') > 0.8)
            & (ref('lr') > ref('prev_lr'))
            & (ref('zs') < 2.0)
            & (ref('pr') > 10.0)
            & (ref('bb_pct') > 0.2)
            & (ref('stoch_k') > 20.0)
            & (close < ref('kc_up'))
            & (close > ref('dc_mid'))
            & (close < ref('cb_hi'))
        ).build(),
        long_exit=(close < ref('vw')).build(),
        risk=RiskConfig(
            stop_loss_atr_mult=1.5,
            take_profit_atr_mult=3.0,
            trailing_stop_atr_mult=2.0,
            allow_short=False,
        ),
        session=SessionConfig(rth_only=True, entry_start='09:45', entry_end='15:30'),
    )

    strat_code = compiler.compile_strategy(strat, mode='strategy')
    res_strat = PineV6Validator.validate(strat_code)
    assert res_strat.valid, res_strat.errors
    assert '_ind_custom_band(' in strat_code
    assert 'ta.macd(' in strat_code
    assert 'ta.bb(' in strat_code
    assert 'ta.supertrend(' in strat_code
    assert 'ta.dmi(' in strat_code
    assert 'ta.vwap(' in strat_code
    assert 'ta.percentrank(' in strat_code
    assert 'ta.linreg(' in strat_code


def test_pine_v6_escape_hatch_and_validator_rejections():
    compiler = PineV6Compiler()
    good_eh = StrategySpec(
        name='custom_pine_eh',
        escape_hatch=EscapeHatchSpec(
            kind='pynecore',
            pyne_code='"""@pyne"""\n',
            pine_code='strategy("Custom", overlay=true)\nplot(close)\n',
        ),
    )
    emitted = compiler.compile_strategy(good_eh)
    assert emitted.startswith('//@version=6\n')
    assert PineV6Validator.validate(emitted).valid

    bad_ver_eh = StrategySpec(
        name='bad_ver_eh',
        escape_hatch=EscapeHatchSpec(
            kind='pynecore',
            pyne_code='"""@pyne"""\n',
            pine_code='//@version=5\nstrategy("Old")\n',
        ),
    )
    with pytest.raises(CompilationError):
        compiler.compile_strategy(bad_ver_eh)

    # Repainting lookahead_on without [1]
    repainting = (
        '//@version=6\n'
        'strategy("Repaint")\n'
        'htf = request.security(syminfo.tickerid, "60", close, '
        'barmerge.gaps_off, barmerge.lookahead_on)\n'
        'plot(htf)\n'
    )
    r1 = PineV6Validator.validate(repainting)
    assert not r1.valid
    assert any('lookahead_on' in e for e in r1.errors)

    # Deprecated study() and bare security() and unbalanced delimiter
    legacy = '//@version=4\nstudy("Old")\nx = security(syminfo.tickerid, "60", close\n'
    r2 = PineV6Validator.validate(legacy)
    assert not r2.valid
    assert any('//@version=6' in e for e in r2.errors)
    assert any('study(' in e for e in r2.errors)
    assert any('security(' in e for e in r2.errors)
    assert any('Unclosed delimiter' in e for e in r2.errors)


def test_pynecore_backend_declarative_5m_mtf_real_execution(qqq_5m_bars, sample_ema_cross_strategy):
    backend = PyneCoreBackend()
    result = backend.run(
        sample_ema_cross_strategy,
        qqq_5m_bars,
        symbol='QQQ',
        timeframe=Timeframe.M5,
        params={'fast': 5, 'slow': 15, 'htf_len': 10},
    )

    assert result.backend == 'pynecore'
    assert result.symbol == 'QQQ'
    assert result.timeframe is Timeframe.M5
    assert len(result.equity_curve) == len(qqq_5m_bars)
    assert len(result.returns) == len(qqq_5m_bars)
    assert len(result.positions) == len(qqq_5m_bars)
    assert result.benchmark_equity is not None
    assert len(result.trades) > 0
    assert result.summary.num_trades == len(result.trades)
    assert result.summary.bars_count == len(qqq_5m_bars)
    assert result.equity_curve.nunique() > 1
    assert 'Fast EMA' in result.indicator_values
    assert 'Slow EMA' in result.indicator_values
    assert result.indicator_values['Fast EMA'].notna().sum() > 100


def test_pynecore_backend_declarative_daily_with_indicators_and_stops(qqq_1d_bars):
    spec = StrategySpec(
        name='qqq_daily_macd_st',
        timeframe=Timeframe.D1,
        params={
            'fast': ParamSpec(type='int', default=8, min=3, max=30),
            'slow': ParamSpec(type='int', default=18, min=10, max=60),
        },
        lets={
            'f_ema': ta.ema(close, param('fast')).build(),
            's_ema': ta.ema(close, param('slow')).build(),
            'macd_h': ta.macd(close, 8, 18, 6, output='hist').build(),
            'adx_v': ta.adx(14, output='adx').build(),
            'zs': ta.zscore(close, 20).build(),
        },
        long_entry=(ref('f_ema').crosses_above(ref('s_ema')) & (ref('macd_h') > 0)).build(),
        long_exit=ref('f_ema').crosses_below(ref('s_ema')).build(),
        short_entry=(ref('f_ema').crosses_below(ref('s_ema')) & (ref('macd_h') < 0)).build(),
        short_exit=ref('f_ema').crosses_above(ref('s_ema')).build(),
        plots={'ADX': ref('adx_v').build(), 'ZScore': ref('zs').build()},
        risk=RiskConfig(stop_loss_atr_mult=2.0, take_profit_atr_mult=4.0, allow_short=True),
        session=SessionConfig(rth_only=False, flatten_eod=False),
        costs=CostConfig.ibkr_pro(slippage_bps=1.0),
    )

    backend = PyneCoreBackend()
    result = backend.run(spec, qqq_1d_bars, symbol='QQQ', timeframe=Timeframe.D1)

    assert result.backend == 'pynecore'
    assert len(result.trades) >= 2
    assert result.summary.total_commission > 0.0
    assert result.equity_curve.nunique() > 1
    assert 'ADX' in result.indicator_values
    assert 'ZScore' in result.indicator_values


def test_pynecore_backend_embedded_indicator_multi_stmt_mtf_and_trailing(qqq_5m_bars):
    ema_spread = IndicatorSpec(
        name='ema_spread',
        params={'n': ParamSpec(type='int', default=10, min=2, max=50)},
        lets={'m': ta.ema(close, param('n')).build()},
        outputs={'spread': (close - ref('m')).build()},
    )
    ind_pyne = PyneCoreCompiler().compile_indicator(ema_spread)
    assert '"""@pyne"""' in ind_pyne
    assert '@script.indicator' in ind_pyne

    spec = StrategySpec(
        name='qqq_5m_embedded_mtf_trail',
        timeframe=Timeframe.M5,
        indicators={'ema_spread': ema_spread},
        lets={
            'sp': indicator_call('ema_spread', n=8).build(),
            'sp_prev': ref('sp').shift(1).build(),
            'vw': ta.vwap(hlc3).build(),
            'htf_macd_pos': mtf(Timeframe.H1, ta.macd(close, 5, 12, 4, output='hist') > 0).build(),
        },
        long_entry=(
            (ref('sp') > 0) & (ref('sp_prev') <= 0) & (close > ref('vw')) & ref('htf_macd_pos')
        ).build(),
        long_exit=(ref('sp') < 0).build(),
        risk=RiskConfig(trailing_stop_pct=0.008, allow_short=False),
        session=SessionConfig(rth_only=True, flatten_eod=True),
        costs=CostConfig.retail_zero_commission(slippage_bps=0.0),
    )

    result = PyneCoreBackend().run(spec, qqq_5m_bars, symbol='QQQ', timeframe=Timeframe.M5)
    assert result.backend == 'pynecore'
    assert len(result.equity_curve) == len(qqq_5m_bars)
    assert len(result.trades) > 0
    assert result.equity_curve.nunique() > 1


def test_pynecore_backend_escape_hatch_code_and_path(qqq_1d_bars, tmp_path):
    custom_pyne = '''"""@pyne"""
from pynecore.lib import close, input, plot, script, strategy, ta

@script.strategy(
    'custom_eh_ema',
    overlay=True,
    initial_capital=100000.0,
    default_qty_type=strategy.percent_of_equity,
    default_qty_value=100.0,
    margin_long=0,
    margin_short=0,
)
def main(
    fast=input.int(5, 'fast'),
    slow=input.int(20, 'slow'),
):
    f = ta.ema(close, fast)
    s = ta.ema(close, slow)
    if ta.crossover(f, s):
        strategy.entry('Long', strategy.long)
    if ta.crossunder(f, s):
        strategy.close('Long')
    plot(f, 'Fast')
    plot(s, 'Slow')
'''

    spec_code = StrategySpec(
        name='custom_eh_code',
        timeframe=Timeframe.D1,
        params={
            'fast': ParamSpec(type='int', default=5, min=2, max=30),
            'slow': ParamSpec(type='int', default=20, min=5, max=100),
        },
        escape_hatch=EscapeHatchSpec(kind='pynecore', pyne_code=custom_pyne),
    )

    backend = PyneCoreBackend()
    res_code = backend.run(
        spec_code, qqq_1d_bars, symbol='QQQ', timeframe=Timeframe.D1, params={'fast': 6, 'slow': 18}
    )
    assert res_code.backend == 'pynecore'
    assert res_code.metadata['escape_hatch'] is True
    assert len(res_code.trades) > 0
    assert res_code.equity_curve.nunique() > 1
    assert 'Fast' in res_code.indicator_values

    script_file = tmp_path / 'custom_strat.py'
    script_file.write_text(custom_pyne, encoding='utf-8')
    spec_path = StrategySpec(
        name='custom_eh_path',
        timeframe=Timeframe.D1,
        escape_hatch=EscapeHatchSpec(kind='pynecore', pyne_path=str(script_file)),
    )
    res_path = backend.run(
        spec_path, qqq_1d_bars, symbol='QQQ', timeframe=Timeframe.D1, params={'fast': 6, 'slow': 18}
    )
    assert len(res_path.trades) == len(res_code.trades)
    assert pytest.approx(res_path.summary.total_return, rel=1e-9) == res_code.summary.total_return


def test_parity_checker_compare_pynecore_and_tradingview_csv(qqq_1d_bars, tmp_path):
    spec = StrategySpec(
        name='qqq_daily_parity',
        timeframe=Timeframe.D1,
        params={
            'fast': ParamSpec(type='int', default=6, min=2, max=30),
            'slow': ParamSpec(type='int', default=18, min=5, max=80),
        },
        lets={
            'f': ta.ema(close, param('fast')).build(),
            's': ta.ema(close, param('slow')).build(),
        },
        long_entry=ref('f').crosses_above(ref('s')).build(),
        long_exit=ref('f').crosses_below(ref('s')).build(),
        risk=RiskConfig(allow_short=False),
        session=SessionConfig(rth_only=False, flatten_eod=False),
        costs=CostConfig.retail_zero_commission(slippage_bps=0.0),
    )

    backend = PyneCoreBackend()
    pyne_res = backend.run(spec, qqq_1d_bars, symbol='QQQ', timeframe=Timeframe.D1)
    assert len(pyne_res.trades) > 0

    checker = TradingViewParityChecker()

    # 1. Exact self-parity via verify() / verify_against_pynecore()
    report_self = checker.verify(
        spec, qqq_1d_bars, symbol='QQQ', timeframe=Timeframe.D1, fast_result=pyne_res
    )
    assert report_self.passed
    assert report_self.trade_count_match
    assert report_self.timing_match_rate == 1.0
    assert report_self.max_price_diff_bps == 0.0
    assert report_self.net_return_diff == 0.0

    # 2. Perturbed candidate fails parity with explicit diffs
    drifted = copy.deepcopy(pyne_res)
    drifted.trades[0] = drifted.trades[0].model_copy(
        update={
            'entry_price': drifted.trades[0].entry_price * 1.01,
            'entry_time': drifted.trades[0].entry_time + pd.Timedelta(days=10),
        }
    )
    report_fail = checker.compare_results(pyne_res, drifted, price_tol_bps=15.0, timing_tol_bars=1)
    assert not report_fail.passed
    assert report_fail.max_price_diff_bps > 90.0
    diff_fields = {d.field for d in report_fail.diffs}
    assert 'entry_price' in diff_fields
    assert 'entry_time' in diff_fields

    # 3. Synthetic TradingView Strategy Tester "List of Trades" CSV (reverse-ordered rows!)
    tv_csv = tmp_path / 'tv_list_of_trades.csv'
    _write_tv_trades_csv(tv_csv, pyne_res.trades, reverse_order=True)
    parsed = checker.parse_tradingview_trades_csv(tv_csv)
    assert len(parsed) == len(pyne_res.trades)
    assert parsed[0]['trade_id'] == 1

    tv_report = checker.verify_against_tradingview_csv(pyne_res, tv_csv)
    assert tv_report.passed, tv_report.diffs
    assert tv_report.trade_count_match
    assert tv_report.matched_trades == len(pyne_res.trades)
    assert tv_report.max_price_diff_bps < 1.0

    # 4. Drifted TradingView CSV fails
    bad_trades = copy.deepcopy(pyne_res.trades)
    bad_trades[0] = bad_trades[0].model_copy(update={'exit_price': bad_trades[0].exit_price * 1.02})
    bad_csv = tmp_path / 'tv_bad.csv'
    _write_tv_trades_csv(bad_csv, bad_trades)
    bad_report = checker.verify_against_tradingview_csv(pyne_res, bad_csv, price_tol_bps=10.0)
    assert not bad_report.passed
    assert any(d.field == 'exit_price' for d in bad_report.diffs)
