"""Recursive Self-Improvement (RSI) research harness: statistics, ledger, gates, and search."""

from quanteval.rsi.gates import EvaluationReport, GateConfig, PromotionPipeline, StageResult
from quanteval.rsi.ledger import ExperimentLedger, LedgerEntry
from quanteval.rsi.search import (
    MUTATION_OPS,
    MutationResult,
    SearchCandidate,
    SearchEngine,
    mutate_spec,
)
from quanteval.rsi.statistics import (
    deflated_sharpe_ratio,
    parameter_stability_score,
    probabilistic_sharpe_ratio,
    purged_walk_forward_splits,
)

__all__ = [
    'MUTATION_OPS',
    'EvaluationReport',
    'ExperimentLedger',
    'GateConfig',
    'LedgerEntry',
    'MutationResult',
    'PromotionPipeline',
    'SearchCandidate',
    'SearchEngine',
    'StageResult',
    'deflated_sharpe_ratio',
    'mutate_spec',
    'parameter_stability_score',
    'probabilistic_sharpe_ratio',
    'purged_walk_forward_splits',
]
