from __future__ import annotations

import ast
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from quanteval.contracts import BacktestEngine, OptionModel, ParityVerifier
from quanteval.dsl import ParamSpec, StrategySpec, close, param, ref, ta
from quanteval.exceptions import GateError
from quanteval.rsi import (
    MUTATION_OPS,
    EvaluationReport,
    ExperimentLedger,
    GateConfig,
    LedgerEntry,
    PromotionPipeline,
    SearchEngine,
    deflated_sharpe_ratio,
    mutate_spec,
    parameter_stability_score,
    probabilistic_sharpe_ratio,
    purged_walk_forward_splits,
)
from quanteval.types import (
    BacktestResult,
    CostConfig,
    ExecutionConfig,
    ExitReason,
    OptionOverlayConfig,
    OptionOverlayResult,
    ParityReport,
    PerformanceSummary,
    RiskConfig,
    SessionConfig,
    Side,
    Timeframe,
    Trade,
)


def _make_returns(
    index: pd.DatetimeIndex,
    *,
    mean: float,
    std: float,
    seed: int = 0,
) -> pd.Series:
    rng = np.random.default_rng(seed)
    vals = rng.normal(mean, std, size=len(index))
    return pd.Series(vals, index=index, dtype=float)


class _StubEngine:
    name = 'stub'

    def __init__(
        self,
        *,
        sharpe: float = 2.0,
        stress_sharpe: float | None = None,
        sibling_sharpe: float | None = None,
        holdout_sharpe: float | None = None,
        profit_factor: float = 1.6,
        max_drawdown: float = -0.08,
        expectancy: float = 50.0,
        num_trades: int = 40,
        return_mean: float = 0.0008,
        return_std: float = 0.0020,
        holdout_start: pd.Timestamp | None = None,
    ) -> None:
        self.sharpe = sharpe
        self.stress_sharpe = stress_sharpe
        self.sibling_sharpe = sibling_sharpe
        self.holdout_sharpe = holdout_sharpe
        self.profit_factor = profit_factor
        self.max_drawdown = max_drawdown
        self.expectancy = expectancy
        self.num_trades = num_trades
        self.return_mean = return_mean
        self.return_std = return_std
        self.holdout_start = holdout_start
        self.calls: list[dict[str, Any]] = []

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
        del htf_data, benchmark_data
        tf = timeframe or spec.timeframe
        self.calls.append(
            {
                'symbol': symbol,
                'start': data.index[0],
                'end': data.index[-1],
                'n_bars': len(data),
                'slippage_bps': execution.costs.slippage_bps
                if execution
                else spec.costs.slippage_bps,
                'params': params or spec.default_params(),
                'spec_hash': spec.content_hash(),
            }
        )

        is_stress = (
            execution is not None
            and spec.costs.slippage_bps > 0
            and execution.costs.slippage_bps > spec.costs.slippage_bps * 1.5
        )
        is_holdout = self.holdout_start is not None and data.index[0] >= self.holdout_start
        is_sibling = symbol != 'QQQ'

        sr = self.sharpe
        if is_stress and self.stress_sharpe is not None:
            sr = self.stress_sharpe
        elif is_holdout and self.holdout_sharpe is not None:
            sr = self.holdout_sharpe
        elif is_sibling and self.sibling_sharpe is not None:
            sr = self.sibling_sharpe

        p = params or spec.default_params()
        if 'fast' in p and isinstance(p['fast'], (int, float)):
            sr += (15.0 - abs(float(p['fast']) - 12.0)) * 0.02

        seed = abs(hash((symbol, len(data), str(data.index[0])))) % (2**31)
        ret = _make_returns(data.index, mean=self.return_mean, std=self.return_std, seed=seed)
        eq = 100_000.0 * (1.0 + ret).cumprod()
        summary = PerformanceSummary(
            total_return=float(eq.iloc[-1] / 100_000.0 - 1.0),
            sharpe_ratio=sr,
            max_drawdown=self.max_drawdown,
            profit_factor=self.profit_factor,
            expectancy=self.expectancy,
            win_rate=0.55,
            num_trades=self.num_trades,
            bars_count=len(data),
            timeframe=tf,
        )
        return BacktestResult(
            strategy_name=spec.name,
            symbol=symbol,
            timeframe=tf,
            backend=self.name,
            data=data,
            equity_curve=eq,
            returns=ret,
            positions=pd.Series(0.0, index=data.index),
            trades=[],
            summary=summary,
        )


class _StubParityVerifier:
    def __init__(self, *, passed: bool = True) -> None:
        self.passed = passed
        self.seen_ends: list[pd.Timestamp] = []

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
        del spec, symbol, timeframe, params, execution, fast_result
        self.seen_ends.append(data.index[-1])
        return ParityReport(
            passed=self.passed,
            reference_name='pynecore',
            candidate_name='stub',
            reference_trades=20,
            candidate_trades=20 if self.passed else 15,
            matched_trades=20 if self.passed else 15,
            trade_count_match=self.passed,
            timing_match_rate=1.0 if self.passed else 0.75,
            max_price_diff_bps=0.2 if self.passed else 15.0,
            net_return_diff=0.0001 if self.passed else 0.05,
        )


class _StubOptionModel:
    name = 'stub_bs'

    def simulate(
        self,
        underlying_result: BacktestResult,
        config: OptionOverlayConfig | None = None,
        *,
        iv_series: pd.Series | None = None,
    ) -> OptionOverlayResult:
        del iv_series
        cfg = config or OptionOverlayConfig()
        summary = PerformanceSummary(
            total_return=0.25,
            sharpe_ratio=1.8,
            max_drawdown=-0.12,
            profit_factor=1.7,
            num_trades=underlying_result.summary.num_trades,
            timeframe=underlying_result.timeframe,
        )
        return OptionOverlayResult(
            config=cfg,
            underlying_result=underlying_result,
            option_trades=[],
            option_equity_curve=underlying_result.equity_curve,
            option_returns=underlying_result.returns,
            option_summary=summary,
        )


def test_protocols_satisfied_and_no_forbidden_imports():
    assert isinstance(_StubEngine(), BacktestEngine)
    assert isinstance(_StubParityVerifier(), ParityVerifier)
    assert isinstance(_StubOptionModel(), OptionModel)

    rsi_dir = Path(__file__).resolve().parents[1] / 'src' / 'quanteval' / 'rsi'
    forbidden = ('quanteval.engine', 'quanteval.options', 'quanteval.pine')
    for py_file in rsi_dir.glob('*.py'):
        tree = ast.parse(py_file.read_text(encoding='utf-8'))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(forbidden), f'{py_file}: {alias.name}'
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(forbidden), f'{py_file}: {node.module}'


def test_psr_and_dsr_monotonicity_and_bounds():
    rng = np.random.default_rng(123)
    positive = pd.Series(rng.normal(0.0012, 0.01, size=500))
    negative = pd.Series(rng.normal(-0.0015, 0.01, size=500))
    flat = pd.Series(np.zeros(100))

    psr_pos = probabilistic_sharpe_ratio(positive, benchmark_sr=0.0, bars_per_year=252.0)
    psr_neg = probabilistic_sharpe_ratio(negative, benchmark_sr=0.0, bars_per_year=252.0)
    psr_high_bench = probabilistic_sharpe_ratio(positive, benchmark_sr=3.0, bars_per_year=252.0)

    assert 0.5 < psr_pos <= 1.0
    assert 0.0 <= psr_neg < 0.5
    assert psr_high_bench < psr_pos
    assert probabilistic_sharpe_ratio(flat) == 0.0
    assert probabilistic_sharpe_ratio(pd.Series([0.01, 0.02])) == 0.0
    assert 0.0 <= probabilistic_sharpe_ratio(pd.Series([0.01, 0.02, -0.005])) <= 1.0

    dsr_1 = deflated_sharpe_ratio(positive, n_trials=1, bars_per_year=252.0)
    assert math.isclose(dsr_1, psr_pos, rel_tol=1e-9)

    trial_counts = [1, 2, 5, 20, 100, 1000]
    dsr_values = [
        deflated_sharpe_ratio(positive, n_trials=n, bars_per_year=252.0) for n in trial_counts
    ]
    for val in dsr_values:
        assert 0.0 <= val <= 1.0
    assert all(dsr_values[i] > dsr_values[i + 1] for i in range(len(dsr_values) - 1))

    with pytest.raises(ValueError):
        deflated_sharpe_ratio(positive, n_trials=0)


def test_parameter_stability_score():
    identical = [{'fast': 9, 'slow': 21, 'use_filter': True}] * 4
    tight = [{'fast': 9, 'slow': 21}, {'fast': 10, 'slow': 22}, {'fast': 9, 'slow': 20}]
    wild = [{'fast': 3, 'slow': 10}, {'fast': 30, 'slow': 95}, {'fast': 5, 'slow': 80}]

    assert parameter_stability_score([]) == 0.0
    assert parameter_stability_score([{'fast': 9}]) == 1.0
    assert parameter_stability_score(identical) == 1.0
    assert 0.0 <= parameter_stability_score(wild) < parameter_stability_score(tight) < 1.0


@pytest.mark.parametrize('anchored', [False, True])
def test_purged_walk_forward_splits_zero_overlap_and_embargo(anchored):
    splits = purged_walk_forward_splits(
        1000, n_splits=4, train_ratio=0.6, embargo_bars=7, anchored=anchored
    )
    assert len(splits) == 4

    prev_test_stop = -1
    prev_train_stop = -1
    for train_sl, test_sl in splits:
        assert 0 <= train_sl.start < train_sl.stop
        assert test_sl.start - train_sl.stop == 7
        assert test_sl.start < test_sl.stop <= 1000
        assert set(range(train_sl.start, train_sl.stop)).isdisjoint(
            range(test_sl.start, test_sl.stop)
        )
        assert test_sl.start >= prev_test_stop
        if anchored:
            assert train_sl.start == 0
            assert train_sl.stop > prev_train_stop
        prev_test_stop = test_sl.stop
        prev_train_stop = train_sl.stop

    assert splits[-1][1].stop == 1000

    with pytest.raises(ValueError):
        purged_walk_forward_splits(10, n_splits=5, embargo_bars=8)


def test_experiment_ledger_jsonl_sqlite_lineage_and_diagnose(tmp_path):
    ledger = ExperimentLedger(tmp_path / 'ledger')

    root = ledger.record(
        LedgerEntry(
            run_id='run_root',
            strategy_name='ema_cross',
            spec_hash='aaaa1111',
            symbol='QQQ',
            timeframe=Timeframe.M5,
            stage='screen',
            verdict='REJECTED',
            is_summary={'sharpe_ratio': 0.3, 'max_drawdown': -0.32, 'num_trades': 10},
            failure_reasons=[
                'Stage 1 failed: num_trades=10 < min_trades=30',
                'Stage 1 failed: max_drawdown=-0.3200 < max_drawdown=-0.2500',
            ],
        )
    )
    child = ledger.record(
        LedgerEntry(
            run_id='run_child',
            parent_id=root.run_id,
            strategy_name='ema_cross',
            spec_hash='bbbb2222',
            mutation_op='mutate_risk_stops',
            symbol='QQQ',
            timeframe='5m',
            stage='wfa',
            verdict='SCREENED',
            is_summary={'sharpe_ratio': 1.4},
            oos_summary={'sharpe_ratio': 1.2},
            deflated_sharpe=0.72,
        )
    )
    grandchild = ledger.record(
        LedgerEntry(
            run_id='run_final',
            parent_id=child.run_id,
            strategy_name='ema_cross',
            spec_hash='cccc3333',
            mutation_op='add_confirmation_filter',
            symbol='QQQ',
            timeframe='5m',
            stage='promoted',
            verdict='PROMOTED',
            is_summary={'sharpe_ratio': 1.9},
            oos_summary={'sharpe_ratio': 1.7},
            holdout_summary={'sharpe_ratio': 1.5, 'num_trades': 14},
            deflated_sharpe=0.88,
            parity_passed=True,
        )
    )

    assert root.trial_number == 1
    assert grandchild.trial_number == 3
    assert ledger.trial_count() == 3
    assert ledger.trial_count('ema_cross') == 3
    assert ledger.trial_count('other') == 0
    assert ledger.holdout_access_count('QQQ', Timeframe.M5) == 1
    assert ledger.holdout_access_count('SPY', '5m') == 0

    chain = ledger.lineage(grandchild.run_id)
    assert [e.run_id for e in chain] == ['run_root', 'run_child', 'run_final']

    top = ledger.leaderboard(metric='sharpe_ratio', limit=2)
    assert [e.run_id for e in top] == ['run_final', 'run_child']

    rejected = ledger.list_entries(strategy_name='ema_cross', verdict='REJECTED')
    assert [e.run_id for e in rejected] == ['run_root']

    diag = ledger.diagnose(root.run_id)
    assert diag['passed'] is False
    assert 'mutate_risk_stops' in diag['suggested_mutations']
    assert 'jitter_param' in diag['suggested_mutations']
    assert len(diag['recommendations']) >= 2

    with pytest.raises(GateError):
        ledger.record(LedgerEntry(run_id='run_root', strategy_name='ema_cross', spec_hash='dup'))

    ledger.sqlite_path.unlink()
    rebuilt = ExperimentLedger(tmp_path / 'ledger')
    assert rebuilt.trial_count() == 3
    assert rebuilt.get('run_final') is not None
    assert rebuilt.holdout_access_count('QQQ', '5m') == 1


def test_gate_config_presets():
    intraday = GateConfig.preset('intraday')
    swing = GateConfig.preset('swing')
    strict = GateConfig.preset('strict')

    assert strict.min_sharpe > intraday.min_sharpe > swing.min_sharpe
    assert strict.require_parity is True
    assert intraday.require_parity is False

    with pytest.raises(GateError):
        GateConfig.preset('unknown')  # type: ignore[arg-type]


def test_promotion_pipeline_promote_and_holdout_isolation(
    qqq_5m_bars, spy_5m_bars, sample_ema_cross_strategy, tmp_path
):
    ledger = ExperimentLedger(tmp_path / 'ledger')
    cfg = GateConfig(
        min_trades=20,
        min_sharpe=0.5,
        min_oos_sharpe=0.5,
        min_stress_2x_sharpe=0.3,
        min_deflated_sharpe=0.5,
        require_parity=True,
        holdout_fraction=0.20,
        min_holdout_trades=5,
    )
    split_idx = len(qqq_5m_bars) - int(round(len(qqq_5m_bars) * cfg.holdout_fraction))
    holdout_start = qqq_5m_bars.index[split_idx]

    engine = _StubEngine(
        sharpe=2.5,
        stress_sharpe=1.8,
        sibling_sharpe=1.2,
        holdout_sharpe=1.4,
        return_mean=0.0010,
        return_std=0.0020,
        holdout_start=holdout_start,
    )
    parity = _StubParityVerifier(passed=True)
    options = _StubOptionModel()

    pipeline = PromotionPipeline(
        engine,
        ledger=ledger,
        parity_verifier=parity,
        option_model=options,
        config=cfg,
    )

    screened = pipeline.evaluate(
        sample_ema_cross_strategy,
        qqq_5m_bars,
        symbol='QQQ',
        sibling_data=spy_5m_bars,
        unlock_holdout=False,
        include_options=True,
    )
    assert isinstance(screened, EvaluationReport)
    assert screened.verdict == 'SCREENED'
    assert screened.holdout_summary is None
    assert screened.option_summary is not None
    assert screened.parity_report is not None and screened.parity_report.passed
    assert ledger.holdout_access_count('QQQ', Timeframe.M5) == 0
    assert all(c['end'] < holdout_start for c in engine.calls)
    assert all(end < holdout_start for end in parity.seen_ends)

    promoted = pipeline.evaluate(
        sample_ema_cross_strategy,
        qqq_5m_bars,
        symbol='QQQ',
        sibling_data=spy_5m_bars,
        sibling_symbol='SPY',
        unlock_holdout=True,
        parent_id=screened.ledger_run_id,
    )
    assert promoted.verdict == 'PROMOTED'
    assert promoted.holdout_summary is not None
    assert promoted.sibling_summary is not None
    assert promoted.deflated_sharpe is not None
    assert ledger.holdout_access_count('QQQ', Timeframe.M5) == 1
    assert any(c['start'] >= holdout_start for c in engine.calls)
    assert any(c['slippage_bps'] == pytest.approx(2.0) for c in engine.calls)


def test_promotion_pipeline_reject_paths_protect_holdout(
    qqq_5m_bars, sample_ema_cross_strategy, tmp_path
):
    ledger = ExperimentLedger(tmp_path / 'ledger')
    cfg = GateConfig(min_trades=30, min_sharpe=0.8, min_stress_2x_sharpe=0.5, require_parity=True)
    split_idx = len(qqq_5m_bars) - int(round(len(qqq_5m_bars) * cfg.holdout_fraction))
    holdout_start = qqq_5m_bars.index[split_idx]

    weak_s1 = _StubEngine(sharpe=0.1, num_trades=5, holdout_start=holdout_start)
    rep1 = PromotionPipeline(weak_s1, ledger=ledger, config=cfg).evaluate(
        sample_ema_cross_strategy, qqq_5m_bars
    )
    assert rep1.verdict == 'REJECTED'
    assert len(rep1.stage_results) == 1
    assert rep1.holdout_summary is None
    assert all(c['end'] < holdout_start for c in weak_s1.calls)
    assert ledger.holdout_access_count('QQQ', Timeframe.M5) == 0

    weak_s2 = _StubEngine(
        sharpe=2.0,
        stress_sharpe=-0.2,
        return_mean=0.0010,
        return_std=0.0020,
        holdout_start=holdout_start,
    )
    rep2 = PromotionPipeline(
        weak_s2,
        ledger=ledger,
        parity_verifier=_StubParityVerifier(passed=False),
        config=cfg,
    ).evaluate(sample_ema_cross_strategy, qqq_5m_bars)
    assert rep2.verdict == 'REJECTED'
    assert len(rep2.stage_results) == 2
    assert rep2.holdout_summary is None
    assert any('stress_2x_sharpe' in r for r in rep2.failure_reasons)
    assert any('parity' in r for r in rep2.failure_reasons)
    assert all(c['end'] < holdout_start for c in weak_s2.calls)
    assert ledger.holdout_access_count('QQQ', Timeframe.M5) == 0

    weak_s3 = _StubEngine(
        sharpe=2.5,
        stress_sharpe=1.5,
        holdout_sharpe=-0.4,
        return_mean=0.0010,
        return_std=0.0020,
        holdout_start=holdout_start,
    )
    rep3 = PromotionPipeline(
        weak_s3,
        ledger=ledger,
        parity_verifier=_StubParityVerifier(passed=True),
        config=cfg,
    ).evaluate(sample_ema_cross_strategy, qqq_5m_bars)
    assert rep3.verdict == 'REJECTED'
    assert len(rep3.stage_results) == 3
    assert rep3.holdout_summary is not None
    assert ledger.holdout_access_count('QQQ', Timeframe.M5) == 1

    fresh_ledger = ExperimentLedger(tmp_path / 'fresh_dsr')
    crowded_ledger = ExperimentLedger(tmp_path / 'crowded_dsr')
    for i in range(100):
        crowded_ledger.record(
            LedgerEntry(
                run_id=f'prior_{i}',
                strategy_name='ema_cross',
                spec_hash=f'hash_{i}',
            )
        )
    dsr_cfg = GateConfig(min_trades=10, min_sharpe=0.2, min_oos_sharpe=0.2, min_deflated_sharpe=0.0)
    mod_engine = _StubEngine(sharpe=1.5, stress_sharpe=1.0, return_mean=0.00018, return_std=0.0020)
    r_fresh = PromotionPipeline(mod_engine, ledger=fresh_ledger, config=dsr_cfg).evaluate(
        sample_ema_cross_strategy, qqq_5m_bars, unlock_holdout=False
    )
    r_crowded = PromotionPipeline(mod_engine, ledger=crowded_ledger, config=dsr_cfg).evaluate(
        sample_ema_cross_strategy, qqq_5m_bars, unlock_holdout=False
    )
    assert r_fresh.deflated_sharpe is not None and r_crowded.deflated_sharpe is not None
    assert r_crowded.deflated_sharpe < r_fresh.deflated_sharpe


def test_oos_trade_aggregation_in_pipeline(qqq_5m_bars, sample_ema_cross_strategy):
    class _TradeEngine(_StubEngine):
        def run(
            self,
            spec,
            data,
            *,
            symbol='QQQ',
            timeframe=None,
            params=None,
            execution=None,
            htf_data=None,
            benchmark_data=None,
        ):
            res = super().run(
                spec,
                data,
                symbol=symbol,
                timeframe=timeframe,
                params=params,
                execution=execution,
                htf_data=htf_data,
                benchmark_data=benchmark_data,
            )
            res.trades = [
                Trade(
                    trade_id=1,
                    symbol=symbol,
                    side=Side.LONG,
                    entry_time=data.index[0],
                    exit_time=data.index[1],
                    entry_price=500.0,
                    exit_price=505.0,
                    qty=10.0,
                    gross_pnl=50.0,
                    commission=1.0,
                    slippage=0.5,
                    net_pnl=48.5,
                    return_pct=0.0097,
                    bars_held=1,
                    duration_minutes=5.0,
                    exit_reason=ExitReason.SIGNAL,
                ),
                Trade(
                    trade_id=2,
                    symbol=symbol,
                    side=Side.SHORT,
                    entry_time=data.index[2],
                    exit_time=data.index[3],
                    entry_price=505.0,
                    exit_price=507.0,
                    qty=10.0,
                    gross_pnl=-20.0,
                    commission=1.0,
                    slippage=0.5,
                    net_pnl=-21.5,
                    return_pct=-0.0043,
                    bars_held=1,
                    duration_minutes=5.0,
                    exit_reason=ExitReason.STOP_LOSS,
                ),
            ]
            return res

    cfg = GateConfig(min_trades=10, min_sharpe=0.2, min_oos_sharpe=0.2, min_deflated_sharpe=0.0)
    report = PromotionPipeline(
        _TradeEngine(sharpe=2.0, stress_sharpe=1.0, return_mean=0.001, return_std=0.002),
        config=cfg,
    ).evaluate(sample_ema_cross_strategy, qqq_5m_bars, unlock_holdout=False)
    assert report.oos_summary is not None
    assert report.oos_summary.num_trades == cfg.wfa_splits * 2
    assert report.oos_summary.profit_factor == pytest.approx(48.5 / 21.5, rel=1e-4)


def test_all_ast_mutators_produce_valid_specs(sample_ema_cross_strategy):
    rng = random.Random(7)
    base_no_mtf = StrategySpec(
        name='simple_ma_5m',
        timeframe=Timeframe.M5,
        params={'fast': ParamSpec(type='int', default=10, min=3, max=30, step=1)},
        lets={
            'f': ta.ema(close, param('fast')).build(),
            's': ta.sma(close, 30).build(),
        },
        long_entry=ref('f').crosses_above(ref('s')).build(),
        short_entry=ref('f').crosses_below(ref('s')).build(),
        risk=RiskConfig(stop_loss_pct=0.01, take_profit_pct=0.02),
        session=SessionConfig(flatten_eod=False),
        costs=CostConfig.retail_zero_commission(),
    )

    for op in MUTATION_OPS:
        res = mutate_spec(sample_ema_cross_strategy, rng=rng, op=op)
        validated = StrategySpec.model_validate(res.spec.model_dump(mode='python'))
        assert res.mutation_op == op
        assert res.parent_hash == sample_ema_cross_strategy.content_hash()
        assert validated.content_hash() != sample_ema_cross_strategy.content_hash()

    added_mtf = mutate_spec(base_no_mtf, rng=random.Random(1), op='toggle_mtf_filter')
    assert len(added_mtf.spec.referenced_timeframes()) == 1
    assert added_mtf.spec.referenced_timeframes()[0].minutes > base_no_mtf.timeframe.minutes

    cur = sample_ema_cross_strategy
    for i in range(25):
        mut = mutate_spec(cur, rng=random.Random(i), op='mutate_risk_stops')
        risk = mut.spec.risk
        assert not (risk.stop_loss_pct is not None and risk.stop_loss_atr_mult is not None)
        assert not (risk.take_profit_pct is not None and risk.take_profit_atr_mult is not None)
        assert not (risk.trailing_stop_pct is not None and risk.trailing_stop_atr_mult is not None)
        cur = mut.spec

    toggled_eod = mutate_spec(base_no_mtf, rng=random.Random(2), op='toggle_eod_flatten')
    assert toggled_eod.spec.session.flatten_eod is True

    daily_spec = StrategySpec(
        name='daily_ma',
        timeframe=Timeframe.D1,
        long_entry=(close > ta.sma(close, 20)).build(),
    )
    daily_mtf = mutate_spec(daily_spec, rng=random.Random(3), op='toggle_mtf_filter')
    assert daily_mtf.spec.referenced_timeframes() == []

    typed_params_spec = StrategySpec(
        name='typed_params',
        timeframe=Timeframe.M5,
        params={
            'mult': ParamSpec(type='float', default=2.0, min=1.0, max=3.0, step=0.25),
            'invert': ParamSpec(type='bool', default=False),
        },
        long_entry=(close > ta.sma(close, 10)).build(),
    )
    for seed in range(6):
        j = mutate_spec(typed_params_spec, rng=random.Random(seed), op='jitter_param')
        assert j.spec.content_hash() != typed_params_spec.content_hash()

    conf_descs = {
        mutate_spec(base_no_mtf, rng=random.Random(s), op='add_confirmation_filter').description
        for s in range(10)
    }
    assert any('RSI' in d for d in conf_descs)
    assert any('rel_vol' in d for d in conf_descs)

    with pytest.raises(ValueError):
        mutate_spec(sample_ema_cross_strategy, op='nonexistent')


def test_search_engine_param_and_mutate_search(qqq_5m_bars, sample_ema_cross_strategy, tmp_path):
    ledger = ExperimentLedger(tmp_path / 'search_ledger')
    engine = _StubEngine(sharpe=1.5)
    search = SearchEngine(engine, ledger=ledger)

    grid_results = search.param_search(
        sample_ema_cross_strategy, qqq_5m_bars, mode='grid', budget=6, seed=42
    )
    assert len(grid_results) == 6
    assert grid_results[0].score >= grid_results[-1].score

    rand_results = search.param_search(
        sample_ema_cross_strategy, qqq_5m_bars, mode='random', budget=5, seed=99
    )
    assert len(rand_results) == 5
    assert rand_results[0].score >= rand_results[-1].score

    mut_results = search.mutate_search(
        sample_ema_cross_strategy,
        qqq_5m_bars,
        budget=8,
        generations=3,
        elite_k=2,
        seed=123,
    )
    assert len(mut_results) == 8
    assert mut_results[0].score >= mut_results[-1].score
    assert ledger.trial_count() == 6 + 5 + 8

    for cand in mut_results:
        StrategySpec.model_validate(cand.spec.model_dump(mode='python'))
        assert cand.run_id is not None

    deep_lineages = [ledger.lineage(c.run_id) for c in mut_results if c.run_id]
    assert any(len(chain) >= 2 for chain in deep_lineages)
