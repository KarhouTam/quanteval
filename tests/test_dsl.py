"""Unit tests for QuantEval v2.0 core types and composable DSL."""

from __future__ import annotations

import pytest

from quanteval.dsl import (
    DEFAULT_REGISTRY,
    ComponentRegistry,
    EscapeHatchSpec,
    IndicatorSpec,
    ParamSpec,
    StrategySpec,
    close,
    default_library_dir,
    export_json_schemas,
    high,
    indicator_call,
    load_builtin_library,
    mtf,
    param,
    ref,
    ta,
)
from quanteval.exceptions import DataError, DSLError
from quanteval.indicators import DSLEvaluator
from quanteval.pine import PineV6Compiler, PyneCoreBackend, PyneCoreCompiler
from quanteval.types import Timeframe, validate_ohlcv_frame


def test_timeframe_aliases_and_properties():
    assert Timeframe.parse('1min') is Timeframe.M1
    assert Timeframe.parse('5m') is Timeframe.M5
    assert Timeframe.parse('1hour') is Timeframe.H1
    assert Timeframe.parse('4h') is Timeframe.H4
    assert Timeframe.parse('1day') is Timeframe.D1
    assert Timeframe.H1.pine_timeframe == '60'
    assert Timeframe.H4.pine_timeframe == '240'
    assert Timeframe.D1.pine_timeframe == 'D'
    with pytest.raises(DataError):
        Timeframe.parse('13m')


def test_validate_ohlcv_normalizes_columns_and_timezone(qqq_5m_bars):
    renamed = qqq_5m_bars.rename(columns=str.title)
    renamed.index = renamed.index.tz_localize(None)
    cleaned = validate_ohlcv_frame(renamed)
    assert list(cleaned.columns) == ['open', 'high', 'low', 'close', 'volume']
    assert str(cleaned.index.tz) == 'America/New_York'


def test_strategy_spec_yaml_json_roundtrip(sample_ema_cross_strategy, tmp_path):
    yaml_path = tmp_path / 'strat.yaml'
    json_path = tmp_path / 'strat.json'
    sample_ema_cross_strategy.save(yaml_path)
    sample_ema_cross_strategy.save(json_path)

    from_yaml = StrategySpec.load(yaml_path)
    from_json = StrategySpec.load(json_path)

    assert from_yaml.content_hash() == sample_ema_cross_strategy.content_hash()
    assert from_json.content_hash() == sample_ema_cross_strategy.content_hash()
    assert from_yaml.referenced_timeframes() == [Timeframe.H1]


def test_strategy_spec_param_overrides_and_validation(sample_ema_cross_strategy):
    updated = sample_ema_cross_strategy.with_params(fast=12, slow=26)
    assert updated.default_params()['fast'] == 12
    assert updated.default_params()['slow'] == 26
    assert updated.content_hash() != sample_ema_cross_strategy.content_hash()

    with pytest.raises(DSLError):
        sample_ema_cross_strategy.with_params(fast=999)


def test_strategy_spec_rejects_invalid_mtf_and_undefined_refs():
    with pytest.raises(ValueError, match='strictly higher'):
        StrategySpec(
            name='bad_mtf',
            timeframe=Timeframe.H1,
            long_entry=mtf(Timeframe.M5, close > 100).build(),
        )

    with pytest.raises(ValueError, match='undefined'):
        StrategySpec(
            name='bad_ref',
            timeframe=Timeframe.M5,
            long_entry=(ref('missing') > 0).build(),
        )


def test_indicator_spec_and_registry(tmp_path):
    spec = IndicatorSpec(
        name='ema_spread',
        params={
            'fast': ParamSpec(type='int', default=9),
            'slow': ParamSpec(type='int', default=21),
        },
        lets={
            'f': ta.ema(close, param('fast')).build(),
            's': ta.ema(close, param('slow')).build(),
        },
        outputs={'spread': (ref('f') - ref('s')).build()},
    )
    spec.save(tmp_path / 'ema_spread.yaml')

    reg = ComponentRegistry()
    counts = reg.load_directory(tmp_path)
    assert counts == {'indicators': 1, 'strategies': 0}
    assert reg.get_indicator('ema_spread').content_hash() == spec.content_hash()


def test_escape_hatch_spec_validation():
    strat = StrategySpec(
        name='custom_pyne',
        timeframe=Timeframe.M5,
        escape_hatch=EscapeHatchSpec(kind='pynecore', pyne_code='"""@pyne"""\n'),
    )
    assert strat.escape_hatch is not None
    assert strat.escape_hatch.kind == 'pynecore'


def test_export_json_schemas(tmp_path):
    schemas = export_json_schemas(tmp_path)
    assert set(schemas.keys()) == {
        'indicator_spec',
        'strategy_spec',
        'execution_config',
        'option_overlay_config',
    }
    for name in schemas:
        assert (tmp_path / f'{name}.schema.json').exists()


def test_builtin_registry_lazy_autoload_and_isolation(tmp_path, monkeypatch):
    fresh = ComponentRegistry()
    assert fresh.list_indicators() == []
    assert fresh.list_strategies() == []

    assert DEFAULT_REGISTRY.has_indicator('vwap_atr_bands')
    ind_path = DEFAULT_REGISTRY.get_indicator_path('vwap_atr_bands')
    assert ind_path is not None and ind_path.exists()
    strat_path = DEFAULT_REGISTRY.get_strategy_path('qqq_5m_vwap_ema_mtf')
    assert strat_path is not None and strat_path.exists()

    custom_override = IndicatorSpec(
        name='vwap_atr_bands',
        description='user override',
        outputs={'basis': close.build()},
    )
    fresh.register_indicator(custom_override)
    counts = load_builtin_library(fresh)
    assert counts['indicators'] >= 2
    assert fresh.get_indicator('vwap_atr_bands').description == 'user override'
    assert fresh.has_indicator('ema_trend_ribbon')

    env_dir = tmp_path / 'custom_lib'
    env_ind = IndicatorSpec(name='env_only_ind', outputs={'val': close.build()})
    env_ind.save(env_dir / 'indicators' / 'env_only_ind.yaml')
    monkeypatch.setenv('QUANTEVAL_LIBRARY_DIR', str(env_dir))
    assert default_library_dir() == env_dir

    auto_reg = ComponentRegistry(auto_load_builtin=True)
    assert auto_reg.has_indicator('env_only_ind')
    assert (
        auto_reg.get_indicator_path('env_only_ind') == env_dir / 'indicators' / 'env_only_ind.yaml'
    )


def test_transitive_mtf_validation_rejects_same_or_finer_timeframe(qqq_1d_bars):
    daily_ind = IndicatorSpec(
        name='daily_hi_ref',
        outputs={'pdh': mtf(Timeframe.D1, high).build()},
    )
    reg = ComponentRegistry()
    reg.register_indicator(daily_ind)

    strat_5m = StrategySpec(
        name='s5m_mtf_ref',
        timeframe=Timeframe.M5,
        long_entry=(close > indicator_call('daily_hi_ref', output='pdh')).build(),
    )
    assert strat_5m.referenced_timeframes(registry=reg) == [Timeframe.D1]

    strat_1d = StrategySpec(
        name='s1d_mtf_ref',
        timeframe=Timeframe.D1,
        long_entry=(close > indicator_call('daily_hi_ref', output='pdh')).build(),
    )
    assert strat_1d.referenced_timeframes(registry=reg) == [Timeframe.D1]

    with pytest.raises(DSLError, match='strictly higher'):
        DSLEvaluator(registry=reg).evaluate_strategy(strat_1d, qqq_1d_bars)
    with pytest.raises(DSLError, match='strictly higher'):
        PineV6Compiler(registry=reg).compile_strategy(strat_1d)
    with pytest.raises(DSLError, match='strictly higher'):
        PyneCoreCompiler(registry=reg).compile_strategy(strat_1d)
    with pytest.raises(DSLError, match='strictly higher'):
        PyneCoreBackend(registry=reg).run(strat_1d, qqq_1d_bars, timeframe=Timeframe.D1)


def test_expr_builder_equality_operators_and_registry_guards(tmp_path):
    import pandas as pd

    from quanteval.dsl import BinaryExpr, LiteralExpr, TernaryExpr, iff, open_

    eq_expr = (close == open_).build()
    ne_expr = (close != open_).build()
    assert isinstance(eq_expr, BinaryExpr) and eq_expr.op == '=='
    assert isinstance(ne_expr, BinaryExpr) and ne_expr.op == '!='
    tern = iff(close == open_, 1.0, 0.0).build()
    assert isinstance(tern, TernaryExpr) and not isinstance(tern.cond, LiteralExpr)

    with pytest.raises(DSLError, match='scalar'):
        ParamSpec(type='int', default=10).coerce(pd.Series([1, 2, 3]))

    with pytest.raises(ValueError, match='tod_avg'):
        StrategySpec(
            name='bad_tod_mtf',
            timeframe=Timeframe.M5,
            long_entry=(mtf(Timeframe.H1, ta.tod_avg(close, 5)) > 0).build(),
        )

    reg = ComponentRegistry()
    with pytest.raises(DSLError, match='collides'):
        reg.register_indicator(IndicatorSpec(name='ema', outputs={'v': close.build()}))

    (tmp_path / 'no_kind_ind.yaml').write_text(
        "schema_version: '2.0'\nname: no_kind_ind\noutputs:\n  v:\n    kind: series\n    field: close\n",
        encoding='utf-8',
    )
    (tmp_path / 'no_kind_strat.yaml').write_text(
        "schema_version: '2.0'\nname: no_kind_strat\ntimeframe: 5m\nlong_entry:\n  kind: binary\n  op: '>'\n  left:\n    kind: series\n    field: close\n  right:\n    kind: literal\n    value: 0.0\n",
        encoding='utf-8',
    )
    counts = reg.load_directory(tmp_path)
    assert counts == {'indicators': 1, 'strategies': 1}
    assert reg.has_indicator('no_kind_ind')
    assert reg.has_strategy('no_kind_strat')
