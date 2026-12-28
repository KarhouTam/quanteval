"""Append-only JSONL + synchronized SQLite experiment ledger for QuantEval RSI."""

from __future__ import annotations

import math
import sqlite3
import uuid
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from quanteval.exceptions import GateError
from quanteval.types import PerformanceSummary, Timeframe

LedgerStage = Literal['backtest', 'screen', 'wfa', 'holdout', 'promoted', 'rejected']


def _default_run_id() -> str:
    return uuid.uuid4().hex[:12]


def _default_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


class LedgerEntry(BaseModel):
    """Structured record of a single backtest, search trial, or promotion evaluation."""

    model_config = ConfigDict(extra='forbid')

    run_id: str = Field(default_factory=_default_run_id)
    timestamp: str = Field(default_factory=_default_timestamp)
    parent_id: str | None = None
    strategy_name: str
    spec_hash: str
    hypothesis: str = ''
    mutation_op: str | None = None
    symbol: str = 'QQQ'
    timeframe: str = '5m'
    stage: LedgerStage = 'backtest'
    verdict: str = 'RECORDED'
    trial_number: int = 0
    params: dict[str, Any] = Field(default_factory=dict)
    is_summary: dict[str, Any] | None = None
    oos_summary: dict[str, Any] | None = None
    holdout_summary: dict[str, Any] | None = None
    option_summary: dict[str, Any] | None = None
    parity_passed: bool | None = None
    deflated_sharpe: float | None = None
    failure_reasons: list[str] = Field(default_factory=list)
    spec_yaml: str | None = None
    artifacts: dict[str, Any] = Field(default_factory=dict)

    @field_validator('timeframe', mode='before')
    @classmethod
    def _normalize_timeframe(cls, value: Any) -> str:
        if isinstance(value, Timeframe):
            return value.value
        return str(value)

    @field_validator(
        'is_summary', 'oos_summary', 'holdout_summary', 'option_summary', mode='before'
    )
    @classmethod
    def _normalize_summary(cls, value: Any) -> dict[str, Any] | None:
        if isinstance(value, PerformanceSummary):
            return value.model_dump(mode='json')
        return value


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS ledger_entries (
    run_id TEXT PRIMARY KEY,
    timestamp TEXT NOT NULL,
    parent_id TEXT,
    strategy_name TEXT NOT NULL,
    spec_hash TEXT NOT NULL,
    mutation_op TEXT,
    symbol TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    stage TEXT NOT NULL,
    verdict TEXT NOT NULL,
    trial_number INTEGER NOT NULL,
    parity_passed INTEGER,
    deflated_sharpe REAL,
    has_holdout INTEGER NOT NULL DEFAULT 0,
    entry_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_ledger_strategy ON ledger_entries (strategy_name);
CREATE INDEX IF NOT EXISTS idx_ledger_stage ON ledger_entries (stage);
CREATE INDEX IF NOT EXISTS idx_ledger_verdict ON ledger_entries (verdict);
CREATE INDEX IF NOT EXISTS idx_ledger_parent ON ledger_entries (parent_id);
CREATE INDEX IF NOT EXISTS idx_ledger_holdout ON ledger_entries (symbol, timeframe, has_holdout);
"""


def _extract_metric(
    entry: LedgerEntry,
    metric: str,
    *,
    stage: str | None = None,
) -> float | None:
    """Extract a numeric ranking metric from a ledger entry."""
    if metric == 'deflated_sharpe':
        val = entry.deflated_sharpe
        return None if val is None or not math.isfinite(val) else float(val)

    if stage == 'holdout':
        summaries = (entry.holdout_summary, entry.oos_summary, entry.is_summary)
    else:
        summaries = (entry.oos_summary, entry.holdout_summary, entry.is_summary)

    for summary in summaries:
        if summary and metric in summary and summary[metric] is not None:
            raw = summary[metric]
            if isinstance(raw, (int, float)) and not isinstance(raw, bool):
                val = float(raw)
                if math.isfinite(val):
                    return val
    return None


def suggest_mutations_from_failures(
    failure_reasons: list[str],
    *,
    parity_passed: bool | None = None,
) -> tuple[list[str], list[str]]:
    """Map gate failure reasons to actionable mutation operators and recommendations."""
    suggested_ops: list[str] = []
    recommendations: list[str] = []

    def _add_op(op: str) -> None:
        if op not in suggested_ops:
            suggested_ops.append(op)

    def _add_rec(text: str) -> None:
        if text not in recommendations:
            recommendations.append(text)

    if parity_passed is False:
        _add_rec('Resolve engine/Pine parity discrepancies before further strategy search.')

    for reason in failure_reasons:
        low = reason.lower()
        if 'parity' in low:
            _add_rec('Inspect ParityReport diffs and align DSL/engine execution semantics.')
        if 'trade' in low:
            _add_op('jitter_param')
            _add_rec('Relax entry frequency via parameter tuning to increase trade sample size.')
        if 'drawdown' in low:
            _add_op('mutate_risk_stops')
            _add_op('toggle_eod_flatten')
            _add_rec('Tighten stop-loss/trailing-stop controls or enable EOD flatten.')
        if 'degradation' in low or 'oos' in low:
            _add_op('toggle_mtf_filter')
            _add_op('jitter_param')
            _add_rec(
                'Reduce overfitting by adding a higher-timeframe regime filter or simplifying.'
            )
        if 'stress' in low or '2x' in low:
            _add_op('add_confirmation_filter')
            _add_op('jitter_param')
            _add_rec('Filter low-conviction trades to improve cost resilience under 2x slippage.')
        if 'deflated' in low or 'dsr' in low:
            _add_op('toggle_mtf_filter')
            _add_op('add_confirmation_filter')
            _add_rec('Strengthen edge or test fewer redundant trials to improve Deflated Sharpe.')
        if 'sibling' in low or 'holdout' in low:
            _add_op('toggle_mtf_filter')
            _add_op('swap_ma_type')
            _add_rec('Improve cross-symbol and out-of-sample generalization before re-testing.')
        if (
            'sharpe' in low
            or 'profit_factor' in low
            or 'profit factor' in low
            or 'expectancy' in low
        ):
            _add_op('add_confirmation_filter')
            _add_op('swap_ma_type')
            _add_rec('Add RSI/volume confirmation or swap moving-average smoothing to boost edge.')

    if failure_reasons and not suggested_ops and parity_passed is not False:
        _add_op('jitter_param')
        _add_op('mutate_risk_stops')

    return suggested_ops, recommendations


class ExperimentLedger:
    """Append-only JSONL experiment store backed by a synchronized SQLite index."""

    def __init__(self, root_dir: str | Path = 'runs/ledger') -> None:
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = self.root_dir / 'ledger.jsonl'
        self.sqlite_path = self.root_dir / 'ledger.sqlite'
        self._init_db()
        self._sync_from_jsonl()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.sqlite_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with closing(self._connect()) as conn:
            conn.executescript(_SCHEMA_SQL)
            conn.commit()

    def _insert_row(self, conn: sqlite3.Connection, entry: LedgerEntry) -> None:
        has_holdout = 1 if (entry.holdout_summary is not None or entry.stage == 'holdout') else 0
        parity_int = None if entry.parity_passed is None else (1 if entry.parity_passed else 0)
        conn.execute(
            """
            INSERT INTO ledger_entries (
                run_id, timestamp, parent_id, strategy_name, spec_hash, mutation_op,
                symbol, timeframe, stage, verdict, trial_number, parity_passed,
                deflated_sharpe, has_holdout, entry_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                entry.run_id,
                entry.timestamp,
                entry.parent_id,
                entry.strategy_name,
                entry.spec_hash,
                entry.mutation_op,
                entry.symbol,
                entry.timeframe,
                entry.stage,
                entry.verdict,
                entry.trial_number,
                parity_int,
                entry.deflated_sharpe,
                has_holdout,
                entry.model_dump_json(),
            ),
        )

    def _sync_from_jsonl(self) -> None:
        """Rebuild missing SQLite rows from the append-only JSONL log."""
        if not self.jsonl_path.exists():
            return

        with closing(self._connect()) as conn:
            existing_ids = {
                row['run_id'] for row in conn.execute('SELECT run_id FROM ledger_entries')
            }
            inserted = False
            with self.jsonl_path.open('r', encoding='utf-8') as fh:
                for line in fh:
                    raw = line.strip()
                    if not raw:
                        continue
                    entry = LedgerEntry.model_validate_json(raw)
                    if entry.run_id not in existing_ids:
                        self._insert_row(conn, entry)
                        existing_ids.add(entry.run_id)
                        inserted = True
            if inserted:
                conn.commit()

    def record(self, entry: LedgerEntry) -> LedgerEntry:
        """Append ``entry`` to ``ledger.jsonl`` and index it in ``ledger.sqlite``."""
        if self.get(entry.run_id) is not None:
            raise GateError(f"Duplicate ledger run_id '{entry.run_id}'")

        recorded = entry
        if recorded.trial_number <= 0:
            recorded = recorded.model_copy(update={'trial_number': self.trial_count() + 1})

        payload = recorded.model_dump_json()
        with self.jsonl_path.open('a', encoding='utf-8') as fh:
            fh.write(payload + '\n')
            fh.flush()

        with closing(self._connect()) as conn:
            self._insert_row(conn, recorded)
            conn.commit()

        return recorded

    def get(self, run_id: str) -> LedgerEntry | None:
        """Fetch a single ``LedgerEntry`` by ``run_id``."""
        with closing(self._connect()) as conn:
            row = conn.execute(
                'SELECT entry_json FROM ledger_entries WHERE run_id = ?',
                (run_id,),
            ).fetchone()
        if row is None:
            return None
        return LedgerEntry.model_validate_json(row['entry_json'])

    def list_entries(
        self,
        strategy_name: str | None = None,
        stage: str | None = None,
        verdict: str | None = None,
        limit: int = 50,
        *,
        symbol: str | None = None,
        timeframe: str | Timeframe | None = None,
    ) -> list[LedgerEntry]:
        """List ledger entries filtered by metadata, newest first."""
        clauses: list[str] = []
        params: list[Any] = []

        if strategy_name is not None:
            clauses.append('strategy_name = ?')
            params.append(strategy_name)
        if stage is not None:
            clauses.append('stage = ?')
            params.append(stage)
        if verdict is not None:
            clauses.append('verdict = ?')
            params.append(verdict)
        if symbol is not None:
            clauses.append('symbol = ?')
            params.append(symbol)
        if timeframe is not None:
            tf_str = timeframe.value if isinstance(timeframe, Timeframe) else str(timeframe)
            clauses.append('timeframe = ?')
            params.append(tf_str)

        sql = 'SELECT entry_json FROM ledger_entries'
        if clauses:
            sql += ' WHERE ' + ' AND '.join(clauses)
        sql += ' ORDER BY trial_number DESC, rowid DESC LIMIT ?'
        params.append(limit)

        with closing(self._connect()) as conn:
            rows = conn.execute(sql, params).fetchall()
        return [LedgerEntry.model_validate_json(row['entry_json']) for row in rows]

    def leaderboard(
        self,
        metric: str = 'sharpe_ratio',
        stage: str | None = None,
        limit: int = 20,
    ) -> list[LedgerEntry]:
        """Return top entries ranked descending by ``metric``."""
        sql = 'SELECT entry_json FROM ledger_entries'
        params: list[Any] = []
        if stage is not None:
            sql += ' WHERE stage = ?'
            params.append(stage)

        with closing(self._connect()) as conn:
            rows = conn.execute(sql, params).fetchall()

        scored: list[tuple[float, int, LedgerEntry]] = []
        for row in rows:
            entry = LedgerEntry.model_validate_json(row['entry_json'])
            score = _extract_metric(entry, metric, stage=stage)
            if score is not None:
                scored.append((score, entry.trial_number, entry))

        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [item[2] for item in scored[:limit]]

    def lineage(self, run_id: str) -> list[LedgerEntry]:
        """Walk the ``parent_id`` chain and return entries ordered from root ancestor to ``run_id``."""
        chain: list[LedgerEntry] = []
        visited: set[str] = set()
        current_id: str | None = run_id

        while current_id is not None and current_id not in visited:
            visited.add(current_id)
            entry = self.get(current_id)
            if entry is None:
                break
            chain.append(entry)
            current_id = entry.parent_id

        chain.reverse()
        return chain

    def trial_count(self, strategy_name: str | None = None) -> int:
        """Count total recorded trials (optionally scoped to a single strategy)."""
        with closing(self._connect()) as conn:
            if strategy_name is None:
                row = conn.execute('SELECT COUNT(*) AS cnt FROM ledger_entries').fetchone()
            else:
                row = conn.execute(
                    'SELECT COUNT(*) AS cnt FROM ledger_entries WHERE strategy_name = ?',
                    (strategy_name,),
                ).fetchone()
        return int(row['cnt']) if row is not None else 0

    def holdout_access_count(self, symbol: str, timeframe: str | Timeframe) -> int:
        """Count how many recorded runs have accessed the sealed holdout for ``(symbol, timeframe)``."""
        tf_str = timeframe.value if isinstance(timeframe, Timeframe) else str(timeframe)
        with closing(self._connect()) as conn:
            row = conn.execute(
                """
                SELECT COUNT(*) AS cnt
                FROM ledger_entries
                WHERE symbol = ? AND timeframe = ? AND has_holdout = 1
                """,
                (symbol, tf_str),
            ).fetchone()
        return int(row['cnt']) if row is not None else 0

    def diagnose(self, run_id: str) -> dict[str, Any]:
        """Return a structured failure diagnosis and suggested next mutations for AI agents."""
        entry = self.get(run_id)
        if entry is None:
            raise GateError(f"Run '{run_id}' not found in ledger")

        suggested_ops, recommendations = suggest_mutations_from_failures(
            entry.failure_reasons,
            parity_passed=entry.parity_passed,
        )

        return {
            'run_id': entry.run_id,
            'strategy_name': entry.strategy_name,
            'spec_hash': entry.spec_hash,
            'stage': entry.stage,
            'verdict': entry.verdict,
            'passed': entry.verdict == 'PROMOTED',
            'trial_number': entry.trial_number,
            'failure_reasons': list(entry.failure_reasons),
            'metrics': {
                'is': entry.is_summary,
                'oos': entry.oos_summary,
                'holdout': entry.holdout_summary,
                'option': entry.option_summary,
                'deflated_sharpe': entry.deflated_sharpe,
                'parity_passed': entry.parity_passed,
            },
            'suggested_mutations': suggested_ops,
            'recommendations': recommendations,
        }
