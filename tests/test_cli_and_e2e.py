from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
from conftest import make_us_rth_bars
from typer.testing import CliRunner

import quanteval
from quanteval import (
    BlackScholesOptionOverlay,
    DataCatalog,
    ExperimentLedger,
    FastBacktestEngine,
    GateConfig,
    IndicatorSpec,
    OptionOverlayConfig,
    PineV6Compiler,
    PineV6Validator,
    PromotionPipeline,
    PyneCoreBackend,
    PyneCoreCompiler,
    SearchEngine,
    Side,
    StrategySpec,
    Timeframe,
    TradingViewParityChecker,
    generate_html_report,
    save_html_report,
)
from quanteval.cli import app
from quanteval.indicators import DSLEvaluator

LIBRARY_DIR = Path(__file__).resolve().parent.parent / 'library'
INDICATOR_YAMLS = sorted((LIBRARY_DIR / 'indicators').glob('*.yaml'))
STRATEGY_YAMLS = sorted((LIBRARY_DIR / 'strategies').glob('*.yaml'))

runner = CliRunner()


def _bars_for_timeframe(tf: Timeframe):
    if tf is Timeframe.M5:
        return make_us_rth_bars(days=20, timeframe=Timeframe.M5, start_price=510.0, seed=42)
    if tf is Timeframe.H1:
        return make_us_rth_bars(
            days=60, timeframe=Timeframe.H1, start_price=580.0, seed=17, volatility=0.004
        )
    return make_us_rth_bars(
        days=260,
        timeframe=Timeframe.D1,
        start_price=420.0,
        seed=99,
        drift=0.0005,
        volatility=0.011,
    )


def _write_tv_trades_csv(path: Path, trades) -> None:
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
    for t in trades:
        side_label = 'Long' if t.side is Side.LONG else 'Short'
        rows.append(
            [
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
        )
        rows.append(
            [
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
        )
    with path.open('w', encoding='utf-8', newline='') as fh:
        writer = csv.writer(fh)
        writer.writerow(headers)
        writer.writerows(rows)


def test_public_api_exports():
    assert quanteval.__version__ == '2.0.0'
    for obj in (
        DataCatalog,
        FastBacktestEngine,
        PyneCoreBackend,
        BlackScholesOptionOverlay,
        PineV6Compiler,
        PyneCoreCompiler,
        PineV6Validator,
        TradingViewParityChecker,
        ExperimentLedger,
        GateConfig,
        PromotionPipeline,
        SearchEngine,
        generate_html_report,
        save_html_report,
    ):
        assert obj is not None


@pytest.mark.parametrize('yaml_path', INDICATOR_YAMLS, ids=lambda p: p.name)
def test_library_indicators_load_compile_and_evaluate(yaml_path: Path, qqq_5m_bars):
    spec = IndicatorSpec.load(yaml_path)
    assert spec.kind == 'indicator'
    assert spec.outputs

    pine_code = PineV6Compiler().compile_indicator(spec)
    validation = PineV6Validator.validate(pine_code)
    assert validation.valid, validation.errors

    pyne_code = PyneCoreCompiler().compile_indicator(spec)
    assert '"""@pyne"""' in pyne_code
    compile(pyne_code, str(yaml_path), 'exec')

    outputs = DSLEvaluator().evaluate_indicator(spec, qqq_5m_bars)
    assert set(outputs.keys()) == set(spec.outputs.keys())
    for series in outputs.values():
        assert len(series) == len(qqq_5m_bars)
        assert series.notna().sum() > 0


@pytest.mark.parametrize('yaml_path', STRATEGY_YAMLS, ids=lambda p: p.name)
def test_library_strategies_e2e_compile_backtest_options_and_parity(yaml_path: Path):
    spec = StrategySpec.load(yaml_path)
    assert spec.kind == 'strategy'

    pine_compiler = PineV6Compiler()
    strat_pine = pine_compiler.compile_strategy(spec, mode='strategy')
    ind_pine = pine_compiler.compile_strategy(spec, mode='indicator')
    assert PineV6Validator.validate(strat_pine).valid
    assert PineV6Validator.validate(ind_pine).valid

    pyne_code = PyneCoreCompiler().compile_strategy(spec)
    assert '"""@pyne"""' in pyne_code
    compile(pyne_code, str(yaml_path), 'exec')

    df = _bars_for_timeframe(spec.timeframe)
    symbol = spec.symbols[0]

    fast_result = FastBacktestEngine().run(spec, df, symbol=symbol, timeframe=spec.timeframe)
    assert len(fast_result.trades) > 0
    assert len(fast_result.equity_curve) == len(df)

    opt_result = BlackScholesOptionOverlay().simulate(
        fast_result,
        config=OptionOverlayConfig(target_delta=0.60, dte=14, max_risk_pct=0.15),
    )
    assert len(opt_result.option_trades) > 0
    assert len(opt_result.option_equity_curve) == len(df)

    parity = TradingViewParityChecker().verify_against_pynecore(
        spec,
        df,
        fast_result,
        symbol=symbol,
        timeframe=spec.timeframe,
    )
    assert parity.passed, parity.diffs
    assert parity.trade_count_match
    assert parity.matched_trades == len(fast_result.trades)


def test_html_report_generation_with_options_and_evaluation(qqq_5m_bars, spy_5m_bars, tmp_path):
    spec = StrategySpec.load(LIBRARY_DIR / 'strategies' / 'qqq_5m_vwap_ema_mtf.yaml')
    fast_result = FastBacktestEngine().run(spec, qqq_5m_bars, symbol='QQQ', timeframe=Timeframe.M5)
    opt_result = BlackScholesOptionOverlay().simulate(
        fast_result,
        config=OptionOverlayConfig(target_delta=0.60, dte=14, max_risk_pct=0.15),
    )
    pipeline = PromotionPipeline(
        FastBacktestEngine(),
        ledger=ExperimentLedger(tmp_path / 'ledger'),
        config=GateConfig.preset('intraday'),
    )
    evaluation = pipeline.evaluate(
        spec,
        qqq_5m_bars,
        symbol='QQQ',
        sibling_data=spy_5m_bars,
        sibling_symbol='SPY',
        hypothesis='Smoke test HTML report',
    )

    html_text = generate_html_report(
        fast_result,
        option_result=opt_result,
        evaluation=evaluation,
        title='QQQ 5m Tearsheet',
    )
    assert '<!DOCTYPE html>' in html_text
    assert 'QQQ 5m Tearsheet' in html_text
    assert '<svg' in html_text
    assert 'Equity Curve' in html_text
    assert 'Drawdown' in html_text
    assert 'Option Overlay Comparison' in html_text
    assert 'Promotion Gate Evaluation' in html_text
    assert evaluation.verdict in html_text
    assert 'Closed Trades' in html_text

    out_path = save_html_report(
        fast_result,
        tmp_path / 'reports' / 'tearsheet.html',
        option_result=opt_result,
        evaluation=evaluation,
    )
    assert out_path.exists()
    assert out_path.read_text(encoding='utf-8').startswith('<!DOCTYPE html>')


def test_cli_schema_validate_and_data_subcommands(qqq_5m_bars, tmp_path):
    res_schema = runner.invoke(app, ['schema', 'export'])
    assert res_schema.exit_code == 0, res_schema.output
    schemas = json.loads(res_schema.stdout)
    assert {'indicator_spec', 'strategy_spec', 'execution_config', 'option_overlay_config'} <= set(
        schemas
    )

    schema_dir = tmp_path / 'schemas'
    res_schema_dir = runner.invoke(app, ['schema', 'export', '--out', str(schema_dir), '--json'])
    assert res_schema_dir.exit_code == 0
    assert (schema_dir / 'strategy_spec.schema.json').exists()

    strat_yaml = LIBRARY_DIR / 'strategies' / 'qqq_5m_vwap_ema_mtf.yaml'
    res_val_s = runner.invoke(app, ['validate', str(strat_yaml), '--json'])
    assert res_val_s.exit_code == 0, res_val_s.output
    val_s = json.loads(res_val_s.stdout)
    assert val_s['valid'] is True
    assert val_s['kind'] == 'strategy'
    assert val_s['mtf_timeframes'] == ['1h']
    assert len(val_s['schema_hash']) == 16

    ind_yaml = LIBRARY_DIR / 'indicators' / 'ema_trend_ribbon.yaml'
    res_val_i = runner.invoke(app, ['validate', str(ind_yaml), '--json'])
    assert res_val_i.exit_code == 0
    val_i = json.loads(res_val_i.stdout)
    assert val_i['valid'] is True
    assert val_i['kind'] == 'indicator'
    assert 'spread' in val_i['outputs']

    bad_yaml = tmp_path / 'bad.yaml'
    bad_yaml.write_text('kind: strategy\nname: broken\n', encoding='utf-8')
    res_bad = runner.invoke(app, ['validate', str(bad_yaml), '--json'])
    assert res_bad.exit_code == 1
    assert json.loads(res_bad.stdout)['valid'] is False

    parquet_5m = tmp_path / 'qqq_5m.parquet'
    qqq_5m_bars.to_parquet(parquet_5m)
    cache_dir = tmp_path / 'cache'

    res_imp = runner.invoke(
        app,
        [
            'data',
            'import-file',
            str(parquet_5m),
            '--symbol',
            'QQQ',
            '--tf',
            '5m',
            '--cache-dir',
            str(cache_dir),
            '--json',
        ],
    )
    assert res_imp.exit_code == 0, res_imp.output
    assert json.loads(res_imp.stdout)['rows'] == len(qqq_5m_bars)

    resampled_out = tmp_path / 'qqq_1h.parquet'
    res_rs = runner.invoke(
        app,
        ['data', 'resample', str(parquet_5m), '--to', '1h', '--out', str(resampled_out), '--json'],
    )
    assert res_rs.exit_code == 0, res_rs.output
    assert json.loads(res_rs.stdout)['target_timeframe'] == '1h'
    assert resampled_out.exists()

    res_ins = runner.invoke(app, ['data', 'inspect', '--cache-dir', str(cache_dir), '--json'])
    assert res_ins.exit_code == 0, res_ins.output
    assert json.loads(res_ins.stdout)['count'] == 1


def test_cli_backtest_evaluate_search_pine_ledger_and_report(qqq_5m_bars, spy_5m_bars, tmp_path):
    qqq_pq = tmp_path / 'qqq_5m.parquet'
    spy_pq = tmp_path / 'spy_5m.parquet'
    qqq_5m_bars.to_parquet(qqq_pq)
    spy_5m_bars.to_parquet(spy_pq)
    ledger_dir = tmp_path / 'ledger'
    strat_yaml = LIBRARY_DIR / 'strategies' / 'qqq_5m_vwap_ema_mtf.yaml'

    res_bt = runner.invoke(
        app,
        [
            'backtest',
            str(strat_yaml),
            '--symbol',
            'QQQ',
            '--tf',
            '5m',
            '--data',
            str(qqq_pq),
            '--options',
            '--option-delta',
            '0.60',
            '--option-dte',
            '14',
            '--option-risk-pct',
            '0.05',
            '--json',
        ],
    )
    assert res_bt.exit_code == 0, res_bt.output
    bt_json = json.loads(res_bt.stdout)
    assert bt_json['backend'] == 'fast'
    assert bt_json['num_trades'] > 0
    assert bt_json['option_overlay']['num_option_trades'] > 0

    res_bt_pyne = runner.invoke(
        app,
        [
            'backtest',
            str(strat_yaml),
            '--symbol',
            'QQQ',
            '--tf',
            '5m',
            '--backend',
            'pynecore',
            '--data',
            str(qqq_pq),
            '--json',
        ],
    )
    assert res_bt_pyne.exit_code == 0, res_bt_pyne.output
    bt_pyne_json = json.loads(res_bt_pyne.stdout)
    assert bt_pyne_json['backend'] == 'pynecore'
    assert bt_pyne_json['num_trades'] == bt_json['num_trades']

    res_eval = runner.invoke(
        app,
        [
            'evaluate',
            str(strat_yaml),
            '--symbol',
            'QQQ',
            '--sibling',
            'SPY',
            '--preset',
            'intraday',
            '--data',
            str(qqq_pq),
            '--sibling-data',
            str(spy_pq),
            '--options',
            '--no-holdout',
            '--hypothesis',
            'CLI E2E evaluation',
            '--ledger',
            str(ledger_dir),
            '--json',
        ],
    )
    assert res_eval.exit_code == 0, res_eval.output
    eval_json = json.loads(res_eval.stdout)
    assert eval_json['verdict'] in {'PROMOTED', 'REJECTED', 'SCREENED'}
    eval_run_id = eval_json['ledger_run_id']
    assert eval_run_id

    best_yaml = tmp_path / 'best.yaml'
    res_search = runner.invoke(
        app,
        [
            'search',
            str(strat_yaml),
            '--mode',
            'mutate',
            '--budget',
            '5',
            '--generations',
            '2',
            '--metric',
            'sharpe_ratio',
            '--symbol',
            'QQQ',
            '--data',
            str(qqq_pq),
            '--ledger',
            str(ledger_dir),
            '--out-best',
            str(best_yaml),
            '--seed',
            '42',
            '--json',
        ],
    )
    assert res_search.exit_code == 0, res_search.output
    search_json = json.loads(res_search.stdout)
    assert search_json['count'] >= 2
    assert best_yaml.exists()
    assert StrategySpec.load(best_yaml).name == 'qqq_5m_vwap_ema_mtf'

    pine_out = tmp_path / 'strat.pine'
    res_pine = runner.invoke(
        app,
        [
            'pine',
            'compile',
            str(strat_yaml),
            '--mode',
            'strategy',
            '--target',
            'pine',
            '--out',
            str(pine_out),
            '--validate',
            '--json',
        ],
    )
    assert res_pine.exit_code == 0, res_pine.output
    pine_json = json.loads(res_pine.stdout)
    assert pine_json['validation']['valid'] is True
    assert pine_out.exists()

    res_pyne_comp = runner.invoke(
        app,
        [
            'pine',
            'compile',
            str(strat_yaml),
            '--target',
            'pyne',
            '--validate',
            '--json',
        ],
    )
    assert res_pyne_comp.exit_code == 0, res_pyne_comp.output
    assert json.loads(res_pyne_comp.stdout)['validation']['valid'] is True

    res_parity = runner.invoke(
        app,
        [
            'pine',
            'verify-parity',
            str(strat_yaml),
            '--data',
            str(qqq_pq),
            '--symbol',
            'QQQ',
            '--json',
        ],
    )
    assert res_parity.exit_code == 0, res_parity.output
    parity_json = json.loads(res_parity.stdout)
    assert parity_json['passed'] is True
    assert parity_json['trade_count_match'] is True

    spec = StrategySpec.load(strat_yaml)
    fast_res = FastBacktestEngine().run(spec, qqq_5m_bars, symbol='QQQ', timeframe=Timeframe.M5)
    tv_csv = tmp_path / 'tv_trades.csv'
    _write_tv_trades_csv(tv_csv, fast_res.trades)
    res_tv_parity = runner.invoke(
        app,
        [
            'pine',
            'verify-parity',
            str(strat_yaml),
            '--data',
            str(qqq_pq),
            '--tv-trades',
            str(tv_csv),
            '--symbol',
            'QQQ',
            '--json',
        ],
    )
    assert res_tv_parity.exit_code == 0, res_tv_parity.output
    assert json.loads(res_tv_parity.stdout)['passed'] is True

    res_list = runner.invoke(app, ['ledger', 'list', '--ledger', str(ledger_dir), '--json'])
    assert res_list.exit_code == 0, res_list.output
    list_json = json.loads(res_list.stdout)
    assert list_json['count'] >= 3

    res_show = runner.invoke(
        app, ['ledger', 'show', eval_run_id, '--ledger', str(ledger_dir), '--json']
    )
    assert res_show.exit_code == 0, res_show.output
    assert json.loads(res_show.stdout)['run_id'] == eval_run_id

    best_run_id = search_json['best']['run_id']
    res_lin = runner.invoke(
        app, ['ledger', 'lineage', best_run_id, '--ledger', str(ledger_dir), '--json']
    )
    assert res_lin.exit_code == 0, res_lin.output
    assert json.loads(res_lin.stdout)['depth'] >= 1

    res_lb = runner.invoke(app, ['ledger', 'leaderboard', '--ledger', str(ledger_dir), '--json'])
    assert res_lb.exit_code == 0, res_lb.output
    assert json.loads(res_lb.stdout)['count'] >= 1

    res_diag = runner.invoke(
        app, ['ledger', 'diagnose', eval_run_id, '--ledger', str(ledger_dir), '--json']
    )
    assert res_diag.exit_code == 0, res_diag.output
    diag_json = json.loads(res_diag.stdout)
    assert diag_json['run_id'] == eval_run_id
    assert 'suggested_mutations' in diag_json

    html_out = tmp_path / 'report.html'
    res_rep = runner.invoke(
        app,
        [
            'report',
            str(strat_yaml),
            '--out',
            str(html_out),
            '--data',
            str(qqq_pq),
            '--symbol',
            'QQQ',
            '--options',
            '--json',
        ],
    )
    assert res_rep.exit_code == 0, res_rep.output
    rep_json = json.loads(res_rep.stdout)
    assert html_out.exists()
    assert rep_json['option_overlay']['num_option_trades'] > 0
    assert '<svg' in html_out.read_text(encoding='utf-8')


def test_cli_library_list_and_show(tmp_path, monkeypatch):
    import sys

    from quanteval.dsl import ComponentRegistry

    cli_app_mod = sys.modules['quanteval.cli.app']

    res_all = runner.invoke(app, ['library', 'list', '--json'])
    assert res_all.exit_code == 0, res_all.output
    data_all = json.loads(res_all.stdout)
    assert data_all['count'] >= 7
    assert data_all['count'] == len(data_all['items'])
    by_name = {item['name']: item for item in data_all['items']}
    assert 'vwap_atr_bands' in by_name
    assert 'qqq_5m_vwap_ema_mtf' in by_name
    assert by_name['vwap_atr_bands']['kind'] == 'indicator'
    assert 'basis' in by_name['vwap_atr_bands']['outputs']
    assert Path(by_name['vwap_atr_bands']['path']).exists()
    assert by_name['qqq_5m_vwap_ema_mtf']['kind'] == 'strategy'
    assert 'QQQ' in by_name['qqq_5m_vwap_ema_mtf']['symbols']

    res_vwap = runner.invoke(
        app, ['library', 'list', '--kind', 'indicator', '--tag', 'VWAP', '--json']
    )
    assert res_vwap.exit_code == 0, res_vwap.output
    data_vwap = json.loads(res_vwap.stdout)
    assert data_vwap['count'] >= 1
    assert all(item['kind'] == 'indicator' for item in data_vwap['items'])
    assert all('vwap' in [t.lower() for t in item['tags']] for item in data_vwap['items'])
    assert any(item['name'] == 'vwap_atr_bands' for item in data_vwap['items'])

    res_show_ind = runner.invoke(app, ['library', 'show', 'vwap_atr_bands', '--json'])
    assert res_show_ind.exit_code == 0, res_show_ind.output
    ind_json = json.loads(res_show_ind.stdout)
    assert ind_json['name'] == 'vwap_atr_bands'
    assert ind_json['kind'] == 'indicator'
    assert 'atr_len' in ind_json['params']
    assert ind_json['params']['atr_len']['default'] == 14
    assert set(ind_json['outputs'].keys()) == {'basis', 'upper', 'lower'}
    assert Path(ind_json['path']).exists()
    assert 'vwap_atr_bands' in ind_json['yaml_snippet']
    assert "indicator_call('vwap_atr_bands'" in ind_json['python_snippet']

    res_show_strat = runner.invoke(app, ['library', 'show', 'qqq_5m_vwap_ema_mtf', '--json'])
    assert res_show_strat.exit_code == 0, res_show_strat.output
    strat_json = json.loads(res_show_strat.stdout)
    assert strat_json['name'] == 'qqq_5m_vwap_ema_mtf'
    assert strat_json['kind'] == 'strategy'
    assert strat_json['timeframe'] == '5m'
    assert 'QQQ' in strat_json['symbols']
    assert 'fast_len' in strat_json['params']
    assert isinstance(strat_json['uses_indicators'], list)
    assert isinstance(strat_json['roles_combined'], list)
    assert 'risk' in strat_json and 'session' in strat_json
    assert Path(strat_json['path']).exists()

    res_missing = runner.invoke(app, ['library', 'show', 'does_not_exist', '--json'])
    assert res_missing.exit_code == 1
    assert 'error' in json.loads(res_missing.stdout)

    res_bad_kind = runner.invoke(app, ['library', 'list', '--kind', 'bogus', '--json'])
    assert res_bad_kind.exit_code == 1
    assert 'error' in json.loads(res_bad_kind.stdout)

    custom_lib = tmp_path / 'custom_lib'
    (custom_lib / 'indicators').mkdir(parents=True)
    (custom_lib / 'strategies').mkdir(parents=True)
    temp_ind_yaml = custom_lib / 'indicators' / 'custom_daily_ref.yaml'
    temp_ind_yaml.write_text(
        """schema_version: '2.0'
kind: indicator
name: custom_daily_ref
description: Daily prior close level for testing.
overlay: true
params:
  mult:
    type: float
    default: 1.0
    min: 0.5
    max: 3.0
    step: 0.5
    description: Multiplier
lets:
  pdc:
    kind: mtf
    timeframe: 1d
    expr:
      kind: series
      field: close
outputs:
  level:
    kind: binary
    op: '*'
    left:
      kind: ref
      name: pdc
    right:
      kind: param
      name: mult
tags:
  - custom_tag
  - levels
metadata:
  role: location
  timeframes:
    - 1m
    - 5m
  outputs:
    level: Scaled prior day close
  pair_with:
    - participation
  notes: Test indicator note.
""",
        encoding='utf-8',
    )
    temp_strat_yaml = custom_lib / 'strategies' / 'custom_composed_strat.yaml'
    temp_strat_yaml.write_text(
        """schema_version: '2.0'
kind: strategy
name: custom_composed_strat
description: Composed test strategy using custom_daily_ref.
symbols:
  - QQQ
timeframe: 5m
lets:
  lvl:
    kind: indicator
    name: custom_daily_ref
    output: level
    args:
      mult: 1.0
long_entry:
  kind: binary
  op: '>'
  left:
    kind: series
    field: close
  right:
    kind: ref
    name: lvl
tags:
  - breakout
metadata:
  archetype: opening_range_breakout
  uses_indicators:
    - custom_daily_ref
  roles_combined:
    - location
""",
        encoding='utf-8',
    )

    res_role = runner.invoke(
        app,
        ['library', 'list', '--library-dir', str(custom_lib), '--role', 'location', '--json'],
    )
    assert res_role.exit_code == 0, res_role.output
    role_json = json.loads(res_role.stdout)
    assert role_json['count'] == 1
    assert role_json['items'][0]['name'] == 'custom_daily_ref'
    assert role_json['items'][0]['role'] == 'location'

    res_arch = runner.invoke(
        app,
        [
            'library',
            'list',
            '--library-dir',
            str(custom_lib),
            '--kind',
            'strategy',
            '--role',
            'opening_range_breakout',
            '--tf',
            '5m',
            '--json',
        ],
    )
    assert res_arch.exit_code == 0, res_arch.output
    arch_json = json.loads(res_arch.stdout)
    assert arch_json['count'] == 1
    assert arch_json['items'][0]['name'] == 'custom_composed_strat'

    res_custom_show = runner.invoke(
        app,
        ['library', 'show', 'custom_daily_ref', '--library-dir', str(custom_lib), '--json'],
    )
    assert res_custom_show.exit_code == 0, res_custom_show.output
    custom_ind_json = json.loads(res_custom_show.stdout)
    assert custom_ind_json['role'] == 'location'
    assert custom_ind_json['outputs'] == {'level': 'Scaled prior day close'}
    assert custom_ind_json['pair_with'] == ['participation']
    assert custom_ind_json['notes'] == 'Test indicator note.'

    res_custom_strat_show = runner.invoke(
        app,
        ['library', 'show', 'custom_composed_strat', '--library-dir', str(custom_lib), '--json'],
    )
    assert res_custom_strat_show.exit_code == 0, res_custom_strat_show.output
    custom_strat_json = json.loads(res_custom_strat_show.stdout)
    assert custom_strat_json['archetype'] == 'opening_range_breakout'
    assert custom_strat_json['uses_indicators'] == ['custom_daily_ref']
    assert custom_strat_json['roles_combined'] == ['location']

    res_table = runner.invoke(app, ['library', 'list', '--library-dir', str(custom_lib)])
    assert res_table.exit_code == 0, res_table.output
    assert 'custom_daily_ref' in res_table.stdout

    res_show_text = runner.invoke(
        app, ['library', 'show', 'custom_daily_ref', '--library-dir', str(custom_lib)]
    )
    assert res_show_text.exit_code == 0, res_show_text.output
    assert 'custom_daily_ref' in res_show_text.stdout

    res_strat_text = runner.invoke(
        app, ['library', 'show', 'custom_composed_strat', '--library-dir', str(custom_lib)]
    )
    assert res_strat_text.exit_code == 0, res_strat_text.output
    assert 'custom_composed_strat' in res_strat_text.stdout

    custom_reg = ComponentRegistry()
    custom_reg.load_directory(custom_lib)
    monkeypatch.setattr(cli_app_mod, 'DEFAULT_REGISTRY', custom_reg)
    res_val = runner.invoke(app, ['validate', str(temp_strat_yaml), '--json'])
    assert res_val.exit_code == 0, res_val.output
    val_json = json.loads(res_val.stdout)
    assert val_json['valid'] is True
    assert val_json['mtf_timeframes'] == ['1d']


def test_cli_rejects_coarser_data_for_finer_tf_and_timeframe_match(
    qqq_1d_bars, qqq_5m_bars, tmp_path, monkeypatch
):
    from quanteval.cli.app import _timeframe_matches

    assert _timeframe_matches(['unknown_tf', '5m'], '5m') is True
    assert _timeframe_matches(['unknown_tf'], '5m') is False

    daily_pq = tmp_path / 'qqq_1d.parquet'
    qqq_1d_bars.to_parquet(daily_pq)
    strat_yaml = LIBRARY_DIR / 'strategies' / 'qqq_5m_vwap_ema_mtf.yaml'
    res = runner.invoke(
        app,
        ['backtest', str(strat_yaml), '--tf', '5m', '--data', str(daily_pq), '--json'],
    )
    assert res.exit_code == 1
    assert 'coarser' in json.loads(res.stdout)['error'].lower()

    seen_refresh: list[bool] = []

    def fake_load_bars(self, symbol, timeframe, **kwargs):
        seen_refresh.append(bool(kwargs.get('refresh', False)))
        return qqq_5m_bars

    monkeypatch.setattr(DataCatalog, 'load_bars', fake_load_bars)
    res_refresh = runner.invoke(
        app,
        ['backtest', str(strat_yaml), '--provider', 'alpaca', '--refresh', '--json'],
    )
    assert res_refresh.exit_code == 0, res_refresh.output
    assert seen_refresh == [True]

    for cmd in (
        ['evaluate', '--help'],
        ['search', '--help'],
        ['pine', 'verify-parity', '--help'],
        ['report', '--help'],
    ):
        res_help = runner.invoke(app, cmd)
        assert res_help.exit_code == 0
        assert '--refresh' in res_help.stdout


def test_cli_lazy_imports_avoid_heavy_optional_modules():
    import subprocess
    import sys

    code = (
        'import sys, quanteval.cli.app; '
        'loaded = sorted(m for m in ("scipy", "yfinance", "pynecore") if m in sys.modules); '
        'assert not loaded, loaded'
    )
    proc = subprocess.run(
        [sys.executable, '-c', code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_cli_data_pull_syncs_cached_datasets(tmp_path, qqq_5m_bars, monkeypatch):
    import pandas as pd

    cache_dir = tmp_path / 'pull_cache'
    days = qqq_5m_bars.index.normalize().unique()
    initial = qqq_5m_bars[qqq_5m_bars.index.normalize() <= days[2]]
    extended = qqq_5m_bars[qqq_5m_bars.index.normalize() <= days[4]]

    cat = DataCatalog(cache_dir)
    cat.store.write(
        'alpaca',
        'QQQ',
        Timeframe.M5,
        initial,
        provenance={'feed': 'sip', 'adjustment': 'split', 'rth_only': True},
    )

    from quanteval.data import AlpacaProvider

    def fake_fetch(self, symbol, timeframe, start=None, end=None):
        return extended[extended.index >= pd.Timestamp(start)].copy()

    monkeypatch.setattr(AlpacaProvider, 'fetch', fake_fetch)

    res = runner.invoke(
        app,
        ['data', 'pull', '--provider', 'alpaca', '--cache-dir', str(cache_dir), '--json'],
    )
    assert res.exit_code == 0, res.output
    payload = json.loads(res.stdout)
    assert payload['count'] == 1
    assert payload['updated'] == 1
    assert payload['results'][0]['added_rows'] == 2 * 78
    assert payload['results'][0]['status'] == 'updated'


def test_cli_broker_cost_presets_and_overrides(qqq_5m_bars, tmp_path):
    qqq_pq = tmp_path / 'qqq_5m.parquet'
    qqq_5m_bars.to_parquet(qqq_pq)
    strat_yaml = LIBRARY_DIR / 'strategies' / 'qqq_5m_vwap_ema_mtf.yaml'

    res_fosun = runner.invoke(
        app,
        [
            'backtest',
            str(strat_yaml),
            '--data',
            str(qqq_pq),
            '--cost-preset',
            'fosun',
            '--options',
            '--option-risk-pct',
            '0.15',
            '--json',
        ],
    )
    assert res_fosun.exit_code == 0, res_fosun.output
    fosun_json = json.loads(res_fosun.stdout)
    assert fosun_json['metadata']['execution']['costs']['commission_per_share'] == pytest.approx(
        0.008
    )
    assert fosun_json['metadata']['execution']['costs']['min_commission'] == pytest.approx(0.99)
    assert fosun_json['metadata']['execution']['costs']['stop_slippage_mult'] == pytest.approx(2.0)
    assert fosun_json['option_overlay']['config']['commission_per_contract'] == pytest.approx(0.86)
    assert fosun_json['summary']['total_commission'] > 0.0

    res_override = runner.invoke(
        app,
        [
            'backtest',
            str(strat_yaml),
            '--data',
            str(qqq_pq),
            '--cost-preset',
            'schwab',
            '--slippage-bps',
            '2.5',
            '--stop-slippage-mult',
            '3.0',
            '--options',
            '--option-risk-pct',
            '0.15',
            '--option-spread-bps',
            '80.0',
            '--option-min-half-spread',
            '0.02',
            '--option-commission',
            '0.50',
            '--json',
        ],
    )
    assert res_override.exit_code == 0, res_override.output
    ov_json = json.loads(res_override.stdout)
    assert ov_json['metadata']['execution']['costs']['slippage_bps'] == pytest.approx(2.5)
    assert ov_json['metadata']['execution']['costs']['stop_slippage_mult'] == pytest.approx(3.0)
    assert ov_json['option_overlay']['config']['spread_bps'] == pytest.approx(80.0)
    assert ov_json['option_overlay']['config']['min_half_spread'] == pytest.approx(0.02)
    assert ov_json['option_overlay']['config']['commission_per_contract'] == pytest.approx(0.50)

    for cmd in (
        ['evaluate', '--help'],
        ['search', '--help'],
        ['report', '--help'],
    ):
        res_help = runner.invoke(app, cmd)
        assert res_help.exit_code == 0
        assert '--cost-preset' in res_help.stdout
        assert '--slippage-bps' in res_help.stdout
