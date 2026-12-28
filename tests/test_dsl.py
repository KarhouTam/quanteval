"""Unit tests for QuantEval v2.0 core types and composable DSL."""

from __future__ import annotations

import pytest

from quanteval.dsl import (
    ComponentRegistry,
    EscapeHatchSpec,
    IndicatorSpec,
    ParamSpec,
    StrategySpec,
    close,
    export_json_schemas,
    mtf,
    param,
    ref,
    ta,
)
from quanteval.exceptions import DataError, DSLError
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
