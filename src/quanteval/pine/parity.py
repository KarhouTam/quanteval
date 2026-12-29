"""Parity verification against PyneCore and TradingView Strategy Tester CSV exports."""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Any

import pandas as pd

from quanteval.dsl.registry import DEFAULT_REGISTRY, ComponentRegistry
from quanteval.dsl.spec import StrategySpec
from quanteval.exceptions import ParityError
from quanteval.pine.pyne_backend import PyneCoreBackend
from quanteval.types import (
    US_EASTERN,
    BacktestResult,
    ExecutionConfig,
    ExitReason,
    ParityDiff,
    ParityReport,
    Side,
    Timeframe,
)

_NUM_CLEAN_RE = re.compile(r'[,$%€£¥\s]')


def _parse_tv_float(raw: str | None, default: float = 0.0) -> float:
    if raw is None:
        return default
    text = raw.strip().replace('−', '-').replace('–', '-')
    if not text or text.lower() in {'n/a', 'na', '-', '--'}:
        return default
    cleaned = _NUM_CLEAN_RE.sub('', text)
    try:
        return float(cleaned)
    except ValueError:
        return default


def _parse_tv_timestamp(raw: str, timezone: str = US_EASTERN) -> pd.Timestamp:
    ts = pd.Timestamp(raw.strip())
    if ts.tzinfo is None:
        return ts.tz_localize(timezone)
    return ts.tz_convert(timezone)


def _find_column(fieldnames: list[str], *candidates: str) -> str | None:
    lower_map = {name.strip().lower(): name for name in fieldnames}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    for cand in candidates:
        for low, orig in lower_map.items():
            if low.startswith(cand):
                return orig
    return None


def _bar_distance(
    ts_a: pd.Timestamp,
    ts_b: pd.Timestamp,
    index: pd.DatetimeIndex,
    timeframe: Timeframe,
) -> int:
    if len(index) > 0:
        tz = index.tz
        a = ts_a.tz_convert(tz) if (tz is not None and ts_a.tzinfo is not None) else ts_a
        b = ts_b.tz_convert(tz) if (tz is not None and ts_b.tzinfo is not None) else ts_b
        pos_a = int(index.searchsorted(a))
        pos_b = int(index.searchsorted(b))
        return abs(pos_a - pos_b)
    bar_sec = max(60, timeframe.minutes * 60)
    return int(round(abs((ts_a - ts_b).total_seconds()) / bar_sec))


def _price_diff_bps(ref_price: float, cand_price: float) -> float:
    if ref_price <= 0.0:
        return 0.0 if cand_price <= 0.0 else float('inf')
    return abs(cand_price - ref_price) / ref_price * 10_000.0


class TradingViewParityChecker:
    """Compares BacktestResults against PyneCore or TradingView Strategy Tester CSV exports.

    Implements the ``ParityVerifier`` protocol.
    """

    def __init__(self, registry: ComponentRegistry | None = None) -> None:
        self._registry = registry if registry is not None else DEFAULT_REGISTRY
        self._pyne_backend = PyneCoreBackend(registry=self._registry)

    def compare_results(
        self,
        reference: BacktestResult,
        candidate: BacktestResult,
        *,
        price_tol_bps: float = 20.0,
        timing_tol_bars: int = 1,
        return_tol: float = 0.05,
    ) -> ParityReport:
        """Compare two BacktestResult objects across trades, timing, fill prices, and returns."""
        ref_trades = list(reference.trades)
        cand_trades = list(candidate.trades)
        diffs: list[ParityDiff] = []
        notes: list[str] = []

        ref_has_eod = any(t.exit_reason is ExitReason.END_OF_DATA for t in ref_trades)
        cand_has_eod = any(t.exit_reason is ExitReason.END_OF_DATA for t in cand_trades)
        if ref_has_eod != cand_has_eod:
            if ref_has_eod:
                dropped = sum(1 for t in ref_trades if t.exit_reason is ExitReason.END_OF_DATA)
                ref_trades = [t for t in ref_trades if t.exit_reason is not ExitReason.END_OF_DATA]
                notes.append(f'Excluded {dropped} synthetic end_of_data trade(s) from reference')
            else:
                dropped = sum(1 for t in cand_trades if t.exit_reason is ExitReason.END_OF_DATA)
                cand_trades = [
                    t for t in cand_trades if t.exit_reason is not ExitReason.END_OF_DATA
                ]
                notes.append(f'Excluded {dropped} synthetic end_of_data trade(s) from candidate')

        ref_count = len(ref_trades)
        cand_count = len(cand_trades)
        trade_count_match = ref_count == cand_count

        if not trade_count_match:
            diffs.append(
                ParityDiff(
                    trade_index=-1,
                    field='trade_count',
                    reference_value=ref_count,
                    candidate_value=cand_count,
                    delta=float(cand_count - ref_count),
                    note=f'Expected {ref_count} trades, got {cand_count}',
                )
            )

        index = candidate.data.index if len(candidate.data) > 0 else reference.data.index
        tf = candidate.timeframe
        paired = min(ref_count, cand_count)
        timing_matches = 0
        full_matches = 0
        max_bps = 0.0

        for i in range(paired):
            rt = ref_trades[i]
            ct = cand_trades[i]
            trade_ok = True
            timing_ok = True

            if rt.side != ct.side:
                trade_ok = False
                timing_ok = False
                diffs.append(
                    ParityDiff(
                        trade_index=i,
                        field='side',
                        reference_value=rt.side.value,
                        candidate_value=ct.side.value,
                        note='Direction mismatch',
                    )
                )

            entry_delta = _bar_distance(rt.entry_time, ct.entry_time, index, tf)
            if entry_delta > timing_tol_bars:
                trade_ok = False
                timing_ok = False
                diffs.append(
                    ParityDiff(
                        trade_index=i,
                        field='entry_time',
                        reference_value=str(rt.entry_time),
                        candidate_value=str(ct.entry_time),
                        delta=float(entry_delta),
                        note=f'Entry bar offset {entry_delta} > tol {timing_tol_bars}',
                    )
                )

            exit_delta = _bar_distance(rt.exit_time, ct.exit_time, index, tf)
            if exit_delta > timing_tol_bars:
                trade_ok = False
                timing_ok = False
                diffs.append(
                    ParityDiff(
                        trade_index=i,
                        field='exit_time',
                        reference_value=str(rt.exit_time),
                        candidate_value=str(ct.exit_time),
                        delta=float(exit_delta),
                        note=f'Exit bar offset {exit_delta} > tol {timing_tol_bars}',
                    )
                )

            entry_bps = _price_diff_bps(rt.entry_price, ct.entry_price)
            exit_bps = _price_diff_bps(rt.exit_price, ct.exit_price)
            max_bps = max(max_bps, entry_bps, exit_bps)

            if entry_bps > price_tol_bps:
                trade_ok = False
                diffs.append(
                    ParityDiff(
                        trade_index=i,
                        field='entry_price',
                        reference_value=rt.entry_price,
                        candidate_value=ct.entry_price,
                        delta=entry_bps,
                        note=f'Entry price diff {entry_bps:.2f} bps > {price_tol_bps:.2f} bps',
                    )
                )
            if exit_bps > price_tol_bps:
                trade_ok = False
                diffs.append(
                    ParityDiff(
                        trade_index=i,
                        field='exit_price',
                        reference_value=rt.exit_price,
                        candidate_value=ct.exit_price,
                        delta=exit_bps,
                        note=f'Exit price diff {exit_bps:.2f} bps > {price_tol_bps:.2f} bps',
                    )
                )

            if timing_ok:
                timing_matches += 1
            if trade_ok:
                full_matches += 1

        denom = max(ref_count, cand_count)
        timing_match_rate = (timing_matches / denom) if denom > 0 else 1.0

        net_return_diff = abs(candidate.summary.total_return - reference.summary.total_return)
        if net_return_diff > return_tol:
            diffs.append(
                ParityDiff(
                    trade_index=-1,
                    field='total_return',
                    reference_value=reference.summary.total_return,
                    candidate_value=candidate.summary.total_return,
                    delta=net_return_diff,
                    note=f'Total return diff {net_return_diff:.4f} > tol {return_tol:.4f}',
                )
            )

        passed = (
            trade_count_match
            and max_bps <= price_tol_bps
            and net_return_diff <= return_tol
            and len(diffs) == 0
        )
        if passed:
            notes.append(
                f'Parity passed: {full_matches}/{denom} trades matched '
                f'(max price diff {max_bps:.2f} bps, return diff {net_return_diff:.4f})'
            )

        return ParityReport(
            passed=passed,
            reference_name=f'{reference.backend}:{reference.strategy_name}',
            candidate_name=f'{candidate.backend}:{candidate.strategy_name}',
            reference_trades=ref_count,
            candidate_trades=cand_count,
            matched_trades=full_matches,
            trade_count_match=trade_count_match,
            timing_match_rate=timing_match_rate,
            max_price_diff_bps=max_bps,
            net_return_diff=net_return_diff,
            diffs=diffs,
            notes=notes,
        )

    @staticmethod
    def parse_tradingview_trades_csv(
        path: str | Path, *, timezone: str = US_EASTERN
    ) -> list[dict[str, Any]]:
        """Parse a TradingView Strategy Tester 'List of Trades' CSV export into paired trades."""
        csv_path = Path(path)
        if not csv_path.exists():
            raise ParityError(f'TradingView trades CSV does not exist: {csv_path}')

        with csv_path.open('r', encoding='utf-8-sig', newline='') as fh:
            reader = csv.DictReader(fh)
            if not reader.fieldnames:
                raise ParityError(f'TradingView trades CSV has no header row: {csv_path}')
            fields = list(reader.fieldnames)

            col_id = _find_column(fields, 'trade #', 'trade#', 'trade')
            col_type = _find_column(fields, 'type')
            col_signal = _find_column(fields, 'signal')
            col_dt = _find_column(fields, 'date/time', 'date and time', 'time', 'date')
            col_price = _find_column(fields, 'price usd', 'price')
            col_qty = _find_column(fields, 'contracts', 'position size (qty)', 'quantity', 'qty')
            col_pnl = _find_column(fields, 'profit usd', 'net p&l usd', 'p&l usd', 'profit')
            col_ret = _find_column(fields, 'profit %', 'net p&l %', 'p&l %')
            col_mfe = _find_column(fields, 'run-up %', 'favorable excursion %')
            col_mae = _find_column(fields, 'drawdown %', 'adverse excursion %')

            if not (col_id and col_type and col_dt and col_price):
                raise ParityError(
                    'TradingView CSV missing required columns '
                    f'(Trade #, Type, Date/Time, Price). Found: {fields}'
                )

            grouped: dict[int, dict[str, dict[str, str]]] = {}
            for row in reader:
                raw_id = (row.get(col_id) or '').strip()
                if not raw_id:
                    continue
                try:
                    tid = int(float(raw_id))
                except ValueError as exc:
                    raise ParityError(f"Invalid Trade # '{raw_id}' in {csv_path}") from exc
                row_type = (row.get(col_type) or '').strip().lower()
                bucket = grouped.setdefault(tid, {})
                if 'entry' in row_type:
                    bucket['entry'] = row
                elif 'exit' in row_type:
                    bucket['exit'] = row

        parsed: list[dict[str, Any]] = []
        for tid in sorted(grouped):
            pair = grouped[tid]
            if 'entry' not in pair or 'exit' not in pair:
                continue  # Skip open trade without matching exit
            e_row = pair['entry']
            x_row = pair['exit']
            e_type = (e_row.get(col_type) or '').strip().lower()
            side = Side.SHORT if 'short' in e_type else Side.LONG
            entry_price = _parse_tv_float(e_row.get(col_price))
            exit_price = _parse_tv_float(x_row.get(col_price))
            qty = abs(_parse_tv_float(e_row.get(col_qty) if col_qty else None, default=1.0))
            net_pnl = _parse_tv_float(x_row.get(col_pnl) if col_pnl else None, default=0.0)
            ret_raw = _parse_tv_float(x_row.get(col_ret) if col_ret else None, default=float('nan'))
            if pd.isna(ret_raw):
                if entry_price > 0.0:
                    direction = 1.0 if side is Side.LONG else -1.0
                    return_pct = direction * (exit_price - entry_price) / entry_price
                else:
                    return_pct = 0.0
            else:
                return_pct = ret_raw / 100.0

            mfe_pct = _parse_tv_float(x_row.get(col_mfe) if col_mfe else None, default=0.0) / 100.0
            mae_val = _parse_tv_float(x_row.get(col_mae) if col_mae else None, default=0.0)
            mae_pct = -abs(mae_val) / 100.0

            parsed.append(
                {
                    'trade_id': tid,
                    'side': side,
                    'entry_signal': (e_row.get(col_signal) or '').strip() if col_signal else '',
                    'exit_signal': (x_row.get(col_signal) or '').strip() if col_signal else '',
                    'entry_time': _parse_tv_timestamp(e_row[col_dt], timezone=timezone),
                    'exit_time': _parse_tv_timestamp(x_row[col_dt], timezone=timezone),
                    'entry_price': entry_price,
                    'exit_price': exit_price,
                    'qty': qty,
                    'net_pnl': net_pnl,
                    'return_pct': return_pct,
                    'mfe_pct': mfe_pct,
                    'mae_pct': mae_pct,
                }
            )
        return parsed

    def verify_against_tradingview_csv(
        self,
        candidate: BacktestResult,
        csv_path: str | Path,
        *,
        price_tol_bps: float = 20.0,
        timing_tol_bars: int = 1,
        return_tol: float = 0.05,
        initial_capital: float | None = None,
    ) -> ParityReport:
        """Verify a candidate BacktestResult against a TradingView 'List of Trades' CSV."""
        tv_trades = self.parse_tradingview_trades_csv(csv_path)
        cand_trades = candidate.trades
        ref_count = len(tv_trades)
        cand_count = len(cand_trades)
        trade_count_match = ref_count == cand_count

        diffs: list[ParityDiff] = []
        notes: list[str] = []
        if not trade_count_match:
            diffs.append(
                ParityDiff(
                    trade_index=-1,
                    field='trade_count',
                    reference_value=ref_count,
                    candidate_value=cand_count,
                    delta=float(cand_count - ref_count),
                    note=f'TradingView CSV has {ref_count} trades, candidate has {cand_count}',
                )
            )

        index = candidate.data.index
        tf = candidate.timeframe
        paired = min(ref_count, cand_count)
        timing_matches = 0
        full_matches = 0
        max_bps = 0.0

        for i in range(paired):
            tv = tv_trades[i]
            ct = cand_trades[i]
            trade_ok = True
            timing_ok = True

            if tv['side'] != ct.side:
                trade_ok = False
                timing_ok = False
                diffs.append(
                    ParityDiff(
                        trade_index=i,
                        field='side',
                        reference_value=tv['side'].value,
                        candidate_value=ct.side.value,
                        note='Direction mismatch against TradingView CSV',
                    )
                )

            entry_delta = _bar_distance(tv['entry_time'], ct.entry_time, index, tf)
            if entry_delta > timing_tol_bars:
                trade_ok = False
                timing_ok = False
                diffs.append(
                    ParityDiff(
                        trade_index=i,
                        field='entry_time',
                        reference_value=str(tv['entry_time']),
                        candidate_value=str(ct.entry_time),
                        delta=float(entry_delta),
                        note=f'Entry bar offset {entry_delta} > tol {timing_tol_bars}',
                    )
                )

            exit_delta = _bar_distance(tv['exit_time'], ct.exit_time, index, tf)
            if exit_delta > timing_tol_bars:
                trade_ok = False
                timing_ok = False
                diffs.append(
                    ParityDiff(
                        trade_index=i,
                        field='exit_time',
                        reference_value=str(tv['exit_time']),
                        candidate_value=str(ct.exit_time),
                        delta=float(exit_delta),
                        note=f'Exit bar offset {exit_delta} > tol {timing_tol_bars}',
                    )
                )

            entry_bps = _price_diff_bps(tv['entry_price'], ct.entry_price)
            exit_bps = _price_diff_bps(tv['exit_price'], ct.exit_price)
            max_bps = max(max_bps, entry_bps, exit_bps)

            if entry_bps > price_tol_bps:
                trade_ok = False
                diffs.append(
                    ParityDiff(
                        trade_index=i,
                        field='entry_price',
                        reference_value=tv['entry_price'],
                        candidate_value=ct.entry_price,
                        delta=entry_bps,
                        note=f'Entry price diff {entry_bps:.2f} bps > {price_tol_bps:.2f} bps',
                    )
                )
            if exit_bps > price_tol_bps:
                trade_ok = False
                diffs.append(
                    ParityDiff(
                        trade_index=i,
                        field='exit_price',
                        reference_value=tv['exit_price'],
                        candidate_value=ct.exit_price,
                        delta=exit_bps,
                        note=f'Exit price diff {exit_bps:.2f} bps > {price_tol_bps:.2f} bps',
                    )
                )

            if timing_ok:
                timing_matches += 1
            if trade_ok:
                full_matches += 1

        # Compute TradingView net return from PnL vs initial capital, or compound return_pct
        init_cap = initial_capital or float(candidate.metadata.get('initial_capital', 0.0))
        if init_cap <= 0.0 and len(candidate.equity_curve) > 0:
            init_cap = float(candidate.equity_curve.iloc[0])
        total_tv_pnl = sum(t['net_pnl'] for t in tv_trades)
        if init_cap > 0.0 and any(t['net_pnl'] != 0.0 for t in tv_trades):
            tv_total_return = total_tv_pnl / init_cap
        else:
            comp = 1.0
            for t in tv_trades:
                comp *= 1.0 + t['return_pct']
            tv_total_return = comp - 1.0

        net_return_diff = abs(candidate.summary.total_return - tv_total_return)
        if net_return_diff > return_tol:
            diffs.append(
                ParityDiff(
                    trade_index=-1,
                    field='total_return',
                    reference_value=tv_total_return,
                    candidate_value=candidate.summary.total_return,
                    delta=net_return_diff,
                    note=f'Return diff {net_return_diff:.4f} > tol {return_tol:.4f}',
                )
            )

        denom = max(ref_count, cand_count)
        timing_match_rate = (timing_matches / denom) if denom > 0 else 1.0
        passed = (
            trade_count_match
            and max_bps <= price_tol_bps
            and net_return_diff <= return_tol
            and len(diffs) == 0
        )
        if passed:
            notes.append(
                f'TradingView CSV parity passed: {full_matches}/{denom} trades matched '
                f'(max price diff {max_bps:.2f} bps)'
            )

        return ParityReport(
            passed=passed,
            reference_name=f'tradingview_csv:{Path(csv_path).name}',
            candidate_name=f'{candidate.backend}:{candidate.strategy_name}',
            reference_trades=ref_count,
            candidate_trades=cand_count,
            matched_trades=full_matches,
            trade_count_match=trade_count_match,
            timing_match_rate=timing_match_rate,
            max_price_diff_bps=max_bps,
            net_return_diff=net_return_diff,
            diffs=diffs,
            notes=notes,
        )

    def verify_against_pynecore(
        self,
        spec: StrategySpec,
        data: pd.DataFrame,
        fast_result: BacktestResult,
        *,
        symbol: str = 'QQQ',
        timeframe: Timeframe | None = None,
        params: dict[str, Any] | None = None,
        execution: ExecutionConfig | None = None,
        price_tol_bps: float = 20.0,
        timing_tol_bars: int = 1,
        return_tol: float = 0.05,
    ) -> ParityReport:
        """Run ``spec`` on real PyneCoreBackend and compare against ``fast_result``."""
        pyne_result = self._pyne_backend.run(
            spec,
            data,
            symbol=symbol,
            timeframe=timeframe,
            params=params,
            execution=execution,
        )
        return self.compare_results(
            pyne_result,
            fast_result,
            price_tol_bps=price_tol_bps,
            timing_tol_bars=timing_tol_bars,
            return_tol=return_tol,
        )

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
        """``ParityVerifier`` protocol entry point."""
        if fast_result is None:
            raise ParityError(
                'verify() requires fast_result (BacktestResult from candidate engine)'
            )
        return self.verify_against_pynecore(
            spec,
            data,
            fast_result,
            symbol=symbol,
            timeframe=timeframe,
            params=params,
            execution=execution,
        )
