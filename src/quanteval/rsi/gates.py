"""Three-stage anti-overfitting promotion gates and sealed holdout lockbox."""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from quanteval.contracts import BacktestEngine, OptionModel, ParityVerifier
from quanteval.dsl.spec import StrategySpec
from quanteval.exceptions import GateError
from quanteval.rsi.ledger import (
    ExperimentLedger,
    LedgerEntry,
    LedgerStage,
    suggest_mutations_from_failures,
)
from quanteval.rsi.statistics import deflated_sharpe_ratio, purged_walk_forward_splits
from quanteval.types import (
    BacktestResult,
    ExecutionConfig,
    ParityReport,
    PerformanceSummary,
    Side,
    Timeframe,
)


class GateConfig(BaseModel):
    """Thresholds governing the 3-stage strategy promotion pipeline."""

    model_config = ConfigDict(extra='forbid')

    # Stage 1: Dev Screen
    min_trades: int = Field(default=30, ge=0)
    max_drawdown: float = Field(default=-0.25, ge=-1.0, le=0.0)
    min_profit_factor: float = Field(default=1.10, ge=0.0)
    min_sharpe: float = Field(default=0.50)
    min_expectancy: float = Field(default=0.0)

    # Stage 2: Purged Walk-Forward OOS + 2x Cost Stress + Deflated Sharpe + Parity
    wfa_splits: int = Field(default=4, ge=1)
    wfa_train_ratio: float = Field(default=0.6, gt=0.0, lt=1.0)
    embargo_bars: int = Field(default=5, ge=0)
    anchored: bool = False
    min_oos_sharpe: float = Field(default=0.50)
    min_oos_profit_factor: float = Field(default=1.05, ge=0.0)
    max_oos_drawdown: float = Field(default=-0.25, ge=-1.0, le=0.0)
    max_is_oos_degradation: float = Field(default=0.50, ge=0.0, le=2.0)
    min_stress_2x_sharpe: float = Field(default=0.25)
    min_deflated_sharpe: float = Field(default=0.50, ge=0.0, le=1.0)
    require_parity: bool = False

    # Stage 3: Cross-Symbol Transfer + Sealed Holdout Lockbox
    holdout_fraction: float = Field(default=0.20, gt=0.0, lt=0.5)
    min_sibling_sharpe: float = Field(default=0.25)
    min_holdout_sharpe: float = Field(default=0.30)
    max_holdout_drawdown: float = Field(default=-0.25, ge=-1.0, le=0.0)
    min_holdout_trades: int = Field(default=5, ge=0)

    @classmethod
    def preset(cls, name: Literal['intraday', 'swing', 'strict']) -> GateConfig:
        """Return a named threshold preset for intraday, swing, or strict promotion."""
        presets: dict[str, dict[str, Any]] = {
            'intraday': {
                'min_trades': 40,
                'max_drawdown': -0.20,
                'min_profit_factor': 1.15,
                'min_sharpe': 0.75,
                'min_expectancy': 0.0,
                'wfa_splits': 4,
                'wfa_train_ratio': 0.6,
                'embargo_bars': 10,
                'anchored': False,
                'min_oos_sharpe': 0.50,
                'min_oos_profit_factor': 1.05,
                'max_oos_drawdown': -0.20,
                'max_is_oos_degradation': 0.50,
                'min_stress_2x_sharpe': 0.30,
                'min_deflated_sharpe': 0.60,
                'require_parity': False,
                'holdout_fraction': 0.20,
                'min_sibling_sharpe': 0.30,
                'min_holdout_sharpe': 0.40,
                'max_holdout_drawdown': -0.20,
                'min_holdout_trades': 8,
            },
            'swing': {
                'min_trades': 20,
                'max_drawdown': -0.25,
                'min_profit_factor': 1.10,
                'min_sharpe': 0.50,
                'min_expectancy': 0.0,
                'wfa_splits': 4,
                'wfa_train_ratio': 0.6,
                'embargo_bars': 5,
                'anchored': True,
                'min_oos_sharpe': 0.40,
                'min_oos_profit_factor': 1.05,
                'max_oos_drawdown': -0.25,
                'max_is_oos_degradation': 0.55,
                'min_stress_2x_sharpe': 0.25,
                'min_deflated_sharpe': 0.55,
                'require_parity': False,
                'holdout_fraction': 0.20,
                'min_sibling_sharpe': 0.20,
                'min_holdout_sharpe': 0.30,
                'max_holdout_drawdown': -0.25,
                'min_holdout_trades': 4,
            },
            'strict': {
                'min_trades': 50,
                'max_drawdown': -0.15,
                'min_profit_factor': 1.25,
                'min_sharpe': 1.00,
                'min_expectancy': 0.0,
                'wfa_splits': 5,
                'wfa_train_ratio': 0.6,
                'embargo_bars': 10,
                'anchored': True,
                'min_oos_sharpe': 0.80,
                'min_oos_profit_factor': 1.15,
                'max_oos_drawdown': -0.15,
                'max_is_oos_degradation': 0.35,
                'min_stress_2x_sharpe': 0.50,
                'min_deflated_sharpe': 0.80,
                'require_parity': True,
                'holdout_fraction': 0.20,
                'min_sibling_sharpe': 0.50,
                'min_holdout_sharpe': 0.60,
                'max_holdout_drawdown': -0.15,
                'min_holdout_trades': 10,
            },
        }
        if name not in presets:
            supported = ', '.join(sorted(presets))
            raise GateError(f"Unknown gate preset '{name}'. Supported: {supported}")
        return cls(**presets[name])


class StageResult(BaseModel):
    """Outcome and individual checks for one promotion gate stage."""

    model_config = ConfigDict(extra='forbid')

    stage: str
    passed: bool
    checks: dict[str, bool] = Field(default_factory=dict)
    metrics: dict[str, Any] = Field(default_factory=dict)
    failure_reasons: list[str] = Field(default_factory=list)


class EvaluationReport(BaseModel):
    """Complete structured report returned by ``PromotionPipeline.evaluate``."""

    model_config = ConfigDict(extra='forbid')

    strategy_name: str
    spec_hash: str
    symbol: str
    timeframe: Timeframe
    verdict: Literal['PROMOTED', 'REJECTED', 'SCREENED']
    stage_results: list[StageResult] = Field(default_factory=list)
    failure_reasons: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)
    is_summary: PerformanceSummary | None = None
    oos_summary: PerformanceSummary | None = None
    stress_2x_summary: PerformanceSummary | None = None
    sibling_summary: PerformanceSummary | None = None
    holdout_summary: PerformanceSummary | None = None
    deflated_sharpe: float | None = None
    parity_report: ParityReport | None = None
    option_summary: PerformanceSummary | None = None
    ledger_run_id: str | None = None


def _aggregate_oos_summary(
    fold_results: list[BacktestResult],
    *,
    timeframe: Timeframe,
    risk_free_rate: float,
) -> tuple[PerformanceSummary, pd.Series]:
    """Combine out-of-sample WFA fold results into one ``PerformanceSummary`` and return series."""
    if not fold_results:
        return PerformanceSummary(timeframe=timeframe), pd.Series(dtype=float)

    return_parts = [res.returns.dropna() for res in fold_results if len(res.returns) > 0]
    oos_returns = pd.concat(return_parts) if return_parts else pd.Series(dtype=float)
    summaries = [res.summary for res in fold_results]

    bars_per_year = timeframe.bars_per_year
    rf_bar = risk_free_rate / bars_per_year
    n_bars = len(oos_returns)

    if n_bars >= 2 and float(oos_returns.std(ddof=1)) > 1e-12:
        mean_r = float(oos_returns.mean())
        std_r = float(oos_returns.std(ddof=1))
        annual_vol = std_r * math.sqrt(bars_per_year)
        sharpe_ratio = (mean_r - rf_bar) / std_r * math.sqrt(bars_per_year)

        downside = oos_returns[oos_returns < rf_bar] - rf_bar
        downside_std = float(np.sqrt(np.mean(downside**2))) if len(downside) > 0 else 0.0
        sortino_ratio = (
            (mean_r - rf_bar) / downside_std * math.sqrt(bars_per_year)
            if downside_std > 1e-12
            else 0.0
        )

        equity = (1.0 + oos_returns).cumprod()
        total_return = float(equity.iloc[-1] - 1.0)
        years = n_bars / bars_per_year
        cagr = (
            float((1.0 + total_return) ** (1.0 / years) - 1.0)
            if years > 0.0 and (1.0 + total_return) > 0.0
            else -1.0
        )
        drawdowns = equity / equity.cummax() - 1.0
        max_drawdown = float(drawdowns.min())
        calmar_ratio = float(cagr / abs(max_drawdown)) if max_drawdown < -1e-12 else 0.0
    else:
        total_return = float(np.mean([s.total_return for s in summaries]))
        cagr = float(np.mean([s.cagr for s in summaries]))
        annual_vol = float(np.mean([s.annual_volatility for s in summaries]))
        sharpe_ratio = float(np.mean([s.sharpe_ratio for s in summaries]))
        sortino_ratio = float(np.mean([s.sortino_ratio for s in summaries]))
        max_drawdown = float(min(s.max_drawdown for s in summaries))
        calmar_ratio = float(np.mean([s.calmar_ratio for s in summaries]))

    all_trades = [trade for res in fold_results for trade in res.trades]
    if all_trades:
        wins = [t for t in all_trades if t.net_pnl > 0.0]
        losses = [t for t in all_trades if t.net_pnl < 0.0]
        gross_win = sum(t.net_pnl for t in wins)
        gross_loss = abs(sum(t.net_pnl for t in losses))
        if gross_loss > 0.0:
            profit_factor = gross_win / gross_loss
        elif gross_win > 0.0:
            profit_factor = 999.0
        else:
            profit_factor = 0.0
        num_trades = len(all_trades)
        long_trades = sum(1 for t in all_trades if t.side == Side.LONG)
        short_trades = sum(1 for t in all_trades if t.side == Side.SHORT)
        win_rate = len(wins) / num_trades
        expectancy = float(np.mean([t.net_pnl for t in all_trades]))
        avg_win_pct = float(np.mean([t.return_pct for t in wins])) if wins else 0.0
        avg_loss_pct = float(np.mean([t.return_pct for t in losses])) if losses else 0.0
        payoff_ratio = abs(avg_win_pct / avg_loss_pct) if abs(avg_loss_pct) > 1e-12 else 0.0
        avg_bars_held = float(np.mean([t.bars_held for t in all_trades]))
        avg_duration_minutes = float(np.mean([t.duration_minutes for t in all_trades]))
        total_commission = float(sum(t.commission for t in all_trades))
        total_slippage = float(sum(t.slippage for t in all_trades))
    else:
        num_trades = int(sum(s.num_trades for s in summaries))
        long_trades = int(sum(s.long_trades for s in summaries))
        short_trades = int(sum(s.short_trades for s in summaries))
        profit_factor = float(np.mean([s.profit_factor for s in summaries]))
        win_rate = float(np.mean([s.win_rate for s in summaries]))
        expectancy = float(np.mean([s.expectancy for s in summaries]))
        avg_win_pct = float(np.mean([s.avg_win_pct for s in summaries]))
        avg_loss_pct = float(np.mean([s.avg_loss_pct for s in summaries]))
        payoff_ratio = float(np.mean([s.payoff_ratio for s in summaries]))
        avg_bars_held = float(np.mean([s.avg_bars_held for s in summaries]))
        avg_duration_minutes = float(np.mean([s.avg_duration_minutes for s in summaries]))
        total_commission = float(sum(s.total_commission for s in summaries))
        total_slippage = float(sum(s.total_slippage for s in summaries))

    summary = PerformanceSummary(
        total_return=total_return,
        cagr=cagr,
        annual_volatility=annual_vol,
        sharpe_ratio=sharpe_ratio,
        sortino_ratio=sortino_ratio,
        calmar_ratio=calmar_ratio,
        max_drawdown=max_drawdown,
        profit_factor=profit_factor,
        expectancy=expectancy,
        win_rate=win_rate,
        avg_win_pct=avg_win_pct,
        avg_loss_pct=avg_loss_pct,
        payoff_ratio=payoff_ratio,
        num_trades=num_trades,
        long_trades=long_trades,
        short_trades=short_trades,
        avg_bars_held=avg_bars_held,
        avg_duration_minutes=avg_duration_minutes,
        total_commission=total_commission,
        total_slippage=total_slippage,
        bars_count=n_bars if n_bars > 0 else int(sum(s.bars_count for s in summaries)),
        timeframe=timeframe,
    )
    return summary, oos_returns


class PromotionPipeline:
    """Three-stage anti-overfitting promotion harness decoupled via Protocols."""

    def __init__(
        self,
        engine: BacktestEngine,
        *,
        ledger: ExperimentLedger | None = None,
        parity_verifier: ParityVerifier | None = None,
        option_model: OptionModel | None = None,
        config: GateConfig | None = None,
    ) -> None:
        self.engine = engine
        self.ledger = ledger
        self.parity_verifier = parity_verifier
        self.option_model = option_model
        self.config = config or GateConfig()

    def _split_dev_holdout(self, data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Carve off chronological sealed holdout slice before any dev/WFA evaluation."""
        n = len(data)
        if n < 4:
            raise GateError(f'Insufficient data length ({n}) to split dev and holdout slices')
        holdout_len = max(1, int(round(n * self.config.holdout_fraction)))
        split_idx = n - holdout_len
        if split_idx < 2 or holdout_len < 1:
            raise GateError(
                f'Invalid dev/holdout split for n={n}, holdout_fraction={self.config.holdout_fraction}'
            )
        return data.iloc[:split_idx].copy(), data.iloc[split_idx:].copy()

    def _finalize(
        self,
        *,
        spec: StrategySpec,
        symbol: str,
        timeframe: Timeframe,
        verdict: Literal['PROMOTED', 'REJECTED', 'SCREENED'],
        ledger_stage: LedgerStage,
        stage_results: list[StageResult],
        failure_reasons: list[str],
        is_summary: PerformanceSummary | None,
        oos_summary: PerformanceSummary | None,
        stress_2x_summary: PerformanceSummary | None,
        sibling_summary: PerformanceSummary | None,
        holdout_summary: PerformanceSummary | None,
        deflated_sharpe: float | None,
        parity_report: ParityReport | None,
        option_summary: PerformanceSummary | None,
        hypothesis: str,
        parent_id: str | None,
        mutation_op: str | None,
    ) -> EvaluationReport:
        parity_passed = None if parity_report is None else parity_report.passed
        _, recommendations = suggest_mutations_from_failures(
            failure_reasons,
            parity_passed=parity_passed,
        )

        ledger_run_id: str | None = None
        if self.ledger is not None:
            entry = LedgerEntry(
                parent_id=parent_id,
                strategy_name=spec.name,
                spec_hash=spec.content_hash(),
                hypothesis=hypothesis,
                mutation_op=mutation_op,
                symbol=symbol,
                timeframe=timeframe.value,
                stage=ledger_stage,
                verdict=verdict,
                params=spec.default_params(),
                is_summary=is_summary.model_dump(mode='json') if is_summary else None,
                oos_summary=oos_summary.model_dump(mode='json') if oos_summary else None,
                holdout_summary=holdout_summary.model_dump(mode='json')
                if holdout_summary
                else None,
                option_summary=option_summary.model_dump(mode='json') if option_summary else None,
                parity_passed=parity_passed,
                deflated_sharpe=deflated_sharpe,
                failure_reasons=list(failure_reasons),
                spec_yaml=spec.to_yaml(),
            )
            recorded = self.ledger.record(entry)
            ledger_run_id = recorded.run_id

        return EvaluationReport(
            strategy_name=spec.name,
            spec_hash=spec.content_hash(),
            symbol=symbol,
            timeframe=timeframe,
            verdict=verdict,
            stage_results=stage_results,
            failure_reasons=failure_reasons,
            recommendations=recommendations,
            is_summary=is_summary,
            oos_summary=oos_summary,
            stress_2x_summary=stress_2x_summary,
            sibling_summary=sibling_summary,
            holdout_summary=holdout_summary,
            deflated_sharpe=deflated_sharpe,
            parity_report=parity_report,
            option_summary=option_summary,
            ledger_run_id=ledger_run_id,
        )

    def evaluate(
        self,
        spec: StrategySpec,
        primary_data: pd.DataFrame,
        *,
        symbol: str = 'QQQ',
        sibling_data: pd.DataFrame | None = None,
        sibling_symbol: str = 'SPY',
        timeframe: Timeframe | None = None,
        execution: ExecutionConfig | None = None,
        hypothesis: str = '',
        parent_id: str | None = None,
        mutation_op: str | None = None,
        unlock_holdout: bool = True,
        include_options: bool = False,
    ) -> EvaluationReport:
        """Run the 3-stage promotion pipeline with strict sealed-holdout isolation."""
        cfg = self.config
        tf = timeframe or spec.timeframe
        exec_cfg = (
            execution
            if execution is not None
            else ExecutionConfig(costs=spec.costs, session=spec.session, risk=spec.risk)
        )

        # Carve off chronological holdout BEFORE Stages 1 & 2 so they never see holdout bars.
        dev_data, holdout_data = self._split_dev_holdout(primary_data)

        stage_results: list[StageResult] = []
        all_failures: list[str] = []
        option_summary: PerformanceSummary | None = None

        # ---------------- Stage 1: Dev Screen ----------------
        dev_result = self.engine.run(
            spec,
            dev_data,
            symbol=symbol,
            timeframe=tf,
            execution=exec_cfg,
        )
        is_summary = dev_result.summary

        if include_options and self.option_model is not None:
            option_res = self.option_model.simulate(dev_result)
            option_summary = option_res.option_summary

        s1_checks = {
            'min_trades': is_summary.num_trades >= cfg.min_trades,
            'max_drawdown': is_summary.max_drawdown >= cfg.max_drawdown,
            'min_profit_factor': is_summary.profit_factor >= cfg.min_profit_factor,
            'min_sharpe': is_summary.sharpe_ratio >= cfg.min_sharpe,
            'min_expectancy': is_summary.expectancy >= cfg.min_expectancy,
        }
        s1_failures: list[str] = []
        if not s1_checks['min_trades']:
            s1_failures.append(
                f'Stage 1 failed: num_trades={is_summary.num_trades} < min_trades={cfg.min_trades}'
            )
        if not s1_checks['max_drawdown']:
            s1_failures.append(
                f'Stage 1 failed: max_drawdown={is_summary.max_drawdown:.4f} < '
                f'max_drawdown={cfg.max_drawdown:.4f}'
            )
        if not s1_checks['min_profit_factor']:
            s1_failures.append(
                f'Stage 1 failed: profit_factor={is_summary.profit_factor:.3f} < '
                f'min_profit_factor={cfg.min_profit_factor:.3f}'
            )
        if not s1_checks['min_sharpe']:
            s1_failures.append(
                f'Stage 1 failed: sharpe_ratio={is_summary.sharpe_ratio:.3f} < '
                f'min_sharpe={cfg.min_sharpe:.3f}'
            )
        if not s1_checks['min_expectancy']:
            s1_failures.append(
                f'Stage 1 failed: expectancy={is_summary.expectancy:.4f} < '
                f'min_expectancy={cfg.min_expectancy:.4f}'
            )

        s1_passed = all(s1_checks.values())
        stage_results.append(
            StageResult(
                stage='screen',
                passed=s1_passed,
                checks=s1_checks,
                metrics={
                    'num_trades': is_summary.num_trades,
                    'max_drawdown': is_summary.max_drawdown,
                    'profit_factor': is_summary.profit_factor,
                    'sharpe_ratio': is_summary.sharpe_ratio,
                    'expectancy': is_summary.expectancy,
                },
                failure_reasons=s1_failures,
            )
        )
        all_failures.extend(s1_failures)

        if not s1_passed:
            return self._finalize(
                spec=spec,
                symbol=symbol,
                timeframe=tf,
                verdict='REJECTED',
                ledger_stage='screen',
                stage_results=stage_results,
                failure_reasons=all_failures,
                is_summary=is_summary,
                oos_summary=None,
                stress_2x_summary=None,
                sibling_summary=None,
                holdout_summary=None,
                deflated_sharpe=None,
                parity_report=None,
                option_summary=option_summary,
                hypothesis=hypothesis,
                parent_id=parent_id,
                mutation_op=mutation_op,
            )

        # ---------------- Stage 2: Purged WFA + 2x Stress + DSR + Parity ----------------
        try:
            splits = purged_walk_forward_splits(
                len(dev_data),
                n_splits=cfg.wfa_splits,
                train_ratio=cfg.wfa_train_ratio,
                embargo_bars=cfg.embargo_bars,
                anchored=cfg.anchored,
            )
        except ValueError as exc:
            raise GateError(f'Unable to construct purged WFA splits: {exc}') from exc

        fold_results = [
            self.engine.run(
                spec,
                dev_data.iloc[test_slice],
                symbol=symbol,
                timeframe=tf,
                execution=exec_cfg,
            )
            for _train_slice, test_slice in splits
        ]
        oos_summary, oos_returns = _aggregate_oos_summary(
            fold_results,
            timeframe=tf,
            risk_free_rate=exec_cfg.risk_free_rate,
        )

        stress_exec = exec_cfg.model_copy(update={'costs': exec_cfg.costs.scaled(2.0)})
        stress_result = self.engine.run(
            spec,
            dev_data,
            symbol=symbol,
            timeframe=tf,
            execution=stress_exec,
        )
        stress_2x_summary = stress_result.summary

        n_trials = (self.ledger.trial_count() + 1) if self.ledger is not None else 1
        dsr_series = oos_returns if len(oos_returns) >= 3 else dev_result.returns
        dsr = deflated_sharpe_ratio(
            dsr_series,
            n_trials=n_trials,
            bars_per_year=tf.bars_per_year,
        )

        parity_report: ParityReport | None = None
        if self.parity_verifier is not None:
            parity_report = self.parity_verifier.verify(
                spec,
                dev_data,
                symbol=symbol,
                timeframe=tf,
                execution=exec_cfg,
                fast_result=dev_result,
            )

        if is_summary.sharpe_ratio > 0.0:
            degradation = max(
                0.0,
                (is_summary.sharpe_ratio - oos_summary.sharpe_ratio) / is_summary.sharpe_ratio,
            )
        else:
            degradation = 0.0

        s2_checks: dict[str, bool] = {
            'min_oos_sharpe': oos_summary.sharpe_ratio >= cfg.min_oos_sharpe,
            'min_oos_profit_factor': oos_summary.profit_factor >= cfg.min_oos_profit_factor,
            'max_oos_drawdown': oos_summary.max_drawdown >= cfg.max_oos_drawdown,
            'max_is_oos_degradation': degradation <= cfg.max_is_oos_degradation,
            'min_stress_2x_sharpe': stress_2x_summary.sharpe_ratio >= cfg.min_stress_2x_sharpe,
            'min_deflated_sharpe': dsr >= cfg.min_deflated_sharpe,
        }
        if cfg.require_parity:
            s2_checks['parity'] = parity_report is not None and parity_report.passed

        s2_failures: list[str] = []
        if not s2_checks['min_oos_sharpe']:
            s2_failures.append(
                f'Stage 2 failed: oos_sharpe={oos_summary.sharpe_ratio:.3f} < '
                f'min_oos_sharpe={cfg.min_oos_sharpe:.3f}'
            )
        if not s2_checks['min_oos_profit_factor']:
            s2_failures.append(
                f'Stage 2 failed: oos_profit_factor={oos_summary.profit_factor:.3f} < '
                f'min_oos_profit_factor={cfg.min_oos_profit_factor:.3f}'
            )
        if not s2_checks['max_oos_drawdown']:
            s2_failures.append(
                f'Stage 2 failed: oos_max_drawdown={oos_summary.max_drawdown:.4f} < '
                f'max_oos_drawdown={cfg.max_oos_drawdown:.4f}'
            )
        if not s2_checks['max_is_oos_degradation']:
            s2_failures.append(
                f'Stage 2 failed: is_oos_degradation={degradation:.3f} > '
                f'max_is_oos_degradation={cfg.max_is_oos_degradation:.3f}'
            )
        if not s2_checks['min_stress_2x_sharpe']:
            s2_failures.append(
                f'Stage 2 failed: stress_2x_sharpe={stress_2x_summary.sharpe_ratio:.3f} < '
                f'min_stress_2x_sharpe={cfg.min_stress_2x_sharpe:.3f}'
            )
        if not s2_checks['min_deflated_sharpe']:
            s2_failures.append(
                f'Stage 2 failed: deflated_sharpe={dsr:.3f} < '
                f'min_deflated_sharpe={cfg.min_deflated_sharpe:.3f} (n_trials={n_trials})'
            )
        if cfg.require_parity and not s2_checks['parity']:
            if parity_report is None:
                s2_failures.append(
                    'Stage 2 failed: parity required but no parity_verifier was provided'
                )
            else:
                s2_failures.append(
                    f'Stage 2 failed: parity check failed '
                    f'(matched={parity_report.matched_trades}/{parity_report.reference_trades})'
                )

        s2_passed = all(s2_checks.values())
        stage_results.append(
            StageResult(
                stage='wfa',
                passed=s2_passed,
                checks=s2_checks,
                metrics={
                    'oos_sharpe': oos_summary.sharpe_ratio,
                    'oos_profit_factor': oos_summary.profit_factor,
                    'oos_max_drawdown': oos_summary.max_drawdown,
                    'is_oos_degradation': degradation,
                    'stress_2x_sharpe': stress_2x_summary.sharpe_ratio,
                    'deflated_sharpe': dsr,
                    'n_trials': n_trials,
                    'parity_passed': None if parity_report is None else parity_report.passed,
                },
                failure_reasons=s2_failures,
            )
        )
        all_failures.extend(s2_failures)

        if not s2_passed:
            return self._finalize(
                spec=spec,
                symbol=symbol,
                timeframe=tf,
                verdict='REJECTED',
                ledger_stage='wfa',
                stage_results=stage_results,
                failure_reasons=all_failures,
                is_summary=is_summary,
                oos_summary=oos_summary,
                stress_2x_summary=stress_2x_summary,
                sibling_summary=None,
                holdout_summary=None,
                deflated_sharpe=dsr,
                parity_report=parity_report,
                option_summary=option_summary,
                hypothesis=hypothesis,
                parent_id=parent_id,
                mutation_op=mutation_op,
            )

        if not unlock_holdout:
            return self._finalize(
                spec=spec,
                symbol=symbol,
                timeframe=tf,
                verdict='SCREENED',
                ledger_stage='wfa',
                stage_results=stage_results,
                failure_reasons=all_failures,
                is_summary=is_summary,
                oos_summary=oos_summary,
                stress_2x_summary=stress_2x_summary,
                sibling_summary=None,
                holdout_summary=None,
                deflated_sharpe=dsr,
                parity_report=parity_report,
                option_summary=option_summary,
                hypothesis=hypothesis,
                parent_id=parent_id,
                mutation_op=mutation_op,
            )

        # ---------------- Stage 3: Cross-Symbol Transfer + Sealed Holdout ----------------
        sibling_summary: PerformanceSummary | None = None
        s3_checks: dict[str, bool] = {}
        s3_failures: list[str] = []

        if sibling_data is not None:
            sibling_result = self.engine.run(
                spec,
                sibling_data,
                symbol=sibling_symbol,
                timeframe=tf,
                execution=exec_cfg,
            )
            sibling_summary = sibling_result.summary
            s3_checks['min_sibling_sharpe'] = sibling_summary.sharpe_ratio >= cfg.min_sibling_sharpe
            if not s3_checks['min_sibling_sharpe']:
                s3_failures.append(
                    f'Stage 3 failed: sibling ({sibling_symbol}) sharpe='
                    f'{sibling_summary.sharpe_ratio:.3f} < '
                    f'min_sibling_sharpe={cfg.min_sibling_sharpe:.3f}'
                )

        holdout_result = self.engine.run(
            spec,
            holdout_data,
            symbol=symbol,
            timeframe=tf,
            execution=exec_cfg,
        )
        holdout_summary = holdout_result.summary

        s3_checks['min_holdout_sharpe'] = holdout_summary.sharpe_ratio >= cfg.min_holdout_sharpe
        s3_checks['max_holdout_drawdown'] = holdout_summary.max_drawdown >= cfg.max_holdout_drawdown
        s3_checks['min_holdout_trades'] = holdout_summary.num_trades >= cfg.min_holdout_trades

        if not s3_checks['min_holdout_sharpe']:
            s3_failures.append(
                f'Stage 3 failed: holdout_sharpe={holdout_summary.sharpe_ratio:.3f} < '
                f'min_holdout_sharpe={cfg.min_holdout_sharpe:.3f}'
            )
        if not s3_checks['max_holdout_drawdown']:
            s3_failures.append(
                f'Stage 3 failed: holdout_max_drawdown={holdout_summary.max_drawdown:.4f} < '
                f'max_holdout_drawdown={cfg.max_holdout_drawdown:.4f}'
            )
        if not s3_checks['min_holdout_trades']:
            s3_failures.append(
                f'Stage 3 failed: holdout_trades={holdout_summary.num_trades} < '
                f'min_holdout_trades={cfg.min_holdout_trades}'
            )

        s3_passed = all(s3_checks.values())
        stage_results.append(
            StageResult(
                stage='holdout',
                passed=s3_passed,
                checks=s3_checks,
                metrics={
                    'sibling_sharpe': None
                    if sibling_summary is None
                    else sibling_summary.sharpe_ratio,
                    'holdout_sharpe': holdout_summary.sharpe_ratio,
                    'holdout_max_drawdown': holdout_summary.max_drawdown,
                    'holdout_trades': holdout_summary.num_trades,
                },
                failure_reasons=s3_failures,
            )
        )
        all_failures.extend(s3_failures)

        verdict: Literal['PROMOTED', 'REJECTED'] = 'PROMOTED' if s3_passed else 'REJECTED'
        ledger_stage: LedgerStage = 'promoted' if s3_passed else 'holdout'

        return self._finalize(
            spec=spec,
            symbol=symbol,
            timeframe=tf,
            verdict=verdict,
            ledger_stage=ledger_stage,
            stage_results=stage_results,
            failure_reasons=all_failures,
            is_summary=is_summary,
            oos_summary=oos_summary,
            stress_2x_summary=stress_2x_summary,
            sibling_summary=sibling_summary,
            holdout_summary=holdout_summary,
            deflated_sharpe=dsr,
            parity_report=parity_report,
            option_summary=option_summary,
            hypothesis=hypothesis,
            parent_id=parent_id,
            mutation_op=mutation_op,
        )
