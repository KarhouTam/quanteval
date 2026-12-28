"""Self-contained HTML tearsheet report generator with inline SVG charts."""

from __future__ import annotations

import html
import math
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from quanteval.types import (
    BacktestResult,
    OptionOverlayResult,
    PerformanceSummary,
    Side,
)

if TYPE_CHECKING:
    from quanteval.rsi.gates import EvaluationReport


def _esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def _fmt_pct(value: float | None, digits: int = 2) -> str:
    if value is None or not math.isfinite(value):
        return 'N/A'
    return f'{value * 100.0:+.{digits}f}%' if value != 0.0 else f'{0.0:.{digits}f}%'


def _fmt_pct_unsigned(value: float | None, digits: int = 2) -> str:
    if value is None or not math.isfinite(value):
        return 'N/A'
    return f'{value * 100.0:.{digits}f}%'


def _fmt_float(value: float | None, digits: int = 2) -> str:
    if value is None or not math.isfinite(value):
        return 'N/A'
    return f'{value:.{digits}f}'


def _fmt_currency(value: float | None, signed: bool = False) -> str:
    if value is None or not math.isfinite(value):
        return 'N/A'
    if signed:
        return f'${value:+,.2f}'
    return f'${value:,.2f}'


def _fmt_ts(ts: object) -> str:
    if isinstance(ts, pd.Timestamp):
        if ts.hour == 0 and ts.minute == 0 and ts.second == 0:
            return ts.strftime('%Y-%m-%d')
        return ts.strftime('%Y-%m-%d %H:%M')
    return str(ts)


def _downsample_indices(n: int, max_points: int = 360) -> np.ndarray:
    if n <= max_points:
        return np.arange(n, dtype=int)
    idx = np.linspace(0, n - 1, max_points, dtype=int)
    idx = np.unique(np.concatenate(([0], idx, [n - 1])))
    return idx


def _build_polyline(
    xs: np.ndarray,
    ys: np.ndarray,
    *,
    x_min: float,
    x_span: float,
    y_min: float,
    y_span: float,
    left: float,
    top: float,
    plot_w: float,
    plot_h: float,
) -> str:
    pts: list[str] = []
    for x_val, y_val in zip(xs, ys):
        if not math.isfinite(float(y_val)):
            continue
        px = left + ((float(x_val) - x_min) / x_span) * plot_w
        py = top + (1.0 - (float(y_val) - y_min) / y_span) * plot_h
        pts.append(f'{px:.1f},{py:.1f}')
    return ' '.join(pts)


def _render_equity_svg(
    equity: pd.Series,
    benchmark: pd.Series | None = None,
    option_equity: pd.Series | None = None,
) -> str:
    if equity.empty:
        return '<div class="empty-chart">No equity curve data available.</div>'

    width, height = 920.0, 290.0
    left, right, top, bottom = 74.0, 20.0, 22.0, 38.0
    plot_w = width - left - right
    plot_h = height - top - bottom

    n = len(equity)
    sample_idx = _downsample_indices(n)
    xs = sample_idx.astype(float)
    eq_vals = equity.to_numpy(dtype=float)[sample_idx]

    series_list: list[tuple[str, str, str, np.ndarray]] = [
        ('Strategy', '#2563eb', '', eq_vals),
    ]
    if benchmark is not None and len(benchmark) == n:
        bm_vals = benchmark.to_numpy(dtype=float)[sample_idx]
        series_list.append(('Buy &amp; Hold', '#64748b', 'stroke-dasharray="5,4"', bm_vals))
    if option_equity is not None and len(option_equity) == n:
        opt_vals = option_equity.to_numpy(dtype=float)[sample_idx]
        series_list.append(('Option Overlay', '#9333ea', '', opt_vals))

    finite_vals = np.concatenate(
        [vals[np.isfinite(vals)] for _, _, _, vals in series_list if np.isfinite(vals).any()]
    )
    if finite_vals.size == 0:
        return '<div class="empty-chart">No finite equity values available.</div>'

    raw_min = float(np.min(finite_vals))
    raw_max = float(np.max(finite_vals))
    pad = (raw_max - raw_min) * 0.08 if raw_max > raw_min else max(abs(raw_min) * 0.05, 1.0)
    y_min = raw_min - pad
    y_max = raw_max + pad
    y_span = max(y_max - y_min, 1e-9)
    x_min = 0.0
    x_span = max(float(n - 1), 1.0)

    svg_parts: list[str] = [
        f'<svg viewBox="0 0 {int(width)} {int(height)}" class="chart-svg" '
        'role="img" aria-label="Equity Curve">',
    ]

    # Horizontal gridlines & Y ticks
    n_ticks = 5
    for k in range(n_ticks):
        frac = k / (n_ticks - 1)
        y_val = y_min + frac * y_span
        py = top + (1.0 - frac) * plot_h
        svg_parts.append(
            f'<line x1="{left:.1f}" y1="{py:.1f}" x2="{width - right:.1f}" y2="{py:.1f}" '
            'class="grid-line" />'
        )
        svg_parts.append(
            f'<text x="{left - 8:.1f}" y="{py + 4:.1f}" text-anchor="end" '
            f'class="axis-label">${y_val:,.0f}</text>'
        )

    # X-axis date ticks (start, mid, end)
    tick_positions = sorted({0, n // 2, n - 1})
    for idx_pos in tick_positions:
        px = left + (float(idx_pos) / x_span) * plot_w
        anchor = 'start' if idx_pos == 0 else ('end' if idx_pos == n - 1 else 'middle')
        label = _esc(_fmt_ts(equity.index[idx_pos]))
        svg_parts.append(
            f'<text x="{px:.1f}" y="{height - 10:.1f}" text-anchor="{anchor}" '
            f'class="axis-label">{label}</text>'
        )

    # Polylines
    for _label, color, extra_attr, vals in series_list:
        points = _build_polyline(
            xs,
            vals,
            x_min=x_min,
            x_span=x_span,
            y_min=y_min,
            y_span=y_span,
            left=left,
            top=top,
            plot_w=plot_w,
            plot_h=plot_h,
        )
        if points:
            svg_parts.append(
                f'<polyline fill="none" stroke="{color}" stroke-width="2" '
                f'{extra_attr} points="{points}" />'
            )

    svg_parts.append('</svg>')

    legend_items = ''.join(
        f'<span class="legend-item"><span class="legend-swatch" style="background:{color}"></span>'
        f'{label}</span>'
        for label, color, _, _ in series_list
    )
    return f'<div class="chart-legend">{legend_items}</div>' + '\n'.join(svg_parts)


def _render_drawdown_svg(equity: pd.Series) -> str:
    if equity.empty:
        return '<div class="empty-chart">No drawdown data available.</div>'

    eq = equity.to_numpy(dtype=float)
    running_max = np.maximum.accumulate(np.where(np.isfinite(eq), eq, 0.0))
    with np.errstate(divide='ignore', invalid='ignore'):
        dd = np.where(running_max > 0.0, eq / running_max - 1.0, 0.0)
    dd = np.minimum(dd, 0.0)

    width, height = 920.0, 195.0
    left, right, top, bottom = 74.0, 20.0, 18.0, 36.0
    plot_w = width - left - right
    plot_h = height - top - bottom

    n = len(dd)
    sample_idx = _downsample_indices(n)
    xs = sample_idx.astype(float)
    dd_vals = dd[sample_idx]

    min_dd = float(np.min(dd_vals)) if dd_vals.size > 0 else 0.0
    y_min = min(min_dd * 1.12, -0.01)
    y_max = 0.0
    y_span = max(y_max - y_min, 1e-6)
    x_span = max(float(n - 1), 1.0)

    svg_parts: list[str] = [
        f'<svg viewBox="0 0 {int(width)} {int(height)}" class="chart-svg" '
        'role="img" aria-label="Drawdown Curve">',
    ]

    n_ticks = 4
    for k in range(n_ticks):
        frac = k / (n_ticks - 1)
        y_val = y_min + frac * y_span
        py = top + (1.0 - frac) * plot_h
        svg_parts.append(
            f'<line x1="{left:.1f}" y1="{py:.1f}" x2="{width - right:.1f}" y2="{py:.1f}" '
            'class="grid-line" />'
        )
        svg_parts.append(
            f'<text x="{left - 8:.1f}" y="{py + 4:.1f}" text-anchor="end" '
            f'class="axis-label">{y_val * 100.0:.1f}%</text>'
        )

    tick_positions = sorted({0, n // 2, n - 1})
    for idx_pos in tick_positions:
        px = left + (float(idx_pos) / x_span) * plot_w
        anchor = 'start' if idx_pos == 0 else ('end' if idx_pos == n - 1 else 'middle')
        label = _esc(_fmt_ts(equity.index[idx_pos]))
        svg_parts.append(
            f'<text x="{px:.1f}" y="{height - 10:.1f}" text-anchor="{anchor}" '
            f'class="axis-label">{label}</text>'
        )

    line_pts = _build_polyline(
        xs,
        dd_vals,
        x_min=0.0,
        x_span=x_span,
        y_min=y_min,
        y_span=y_span,
        left=left,
        top=top,
        plot_w=plot_w,
        plot_h=plot_h,
    )
    if line_pts:
        zero_y = top
        x_first = left
        x_last = left + (float(sample_idx[-1]) / x_span) * plot_w
        area_pts = f'{x_first:.1f},{zero_y:.1f} {line_pts} {x_last:.1f},{zero_y:.1f}'
        svg_parts.append(f'<polygon fill="rgba(220, 38, 38, 0.22)" points="{area_pts}" />')
        svg_parts.append(
            f'<polyline fill="none" stroke="#dc2626" stroke-width="1.8" points="{line_pts}" />'
        )

    svg_parts.append('</svg>')
    return '\n'.join(svg_parts)


def _metric_card(label: str, value: str, *, sub: str = '', tone: str = '') -> str:
    tone_cls = f' {tone}' if tone else ''
    sub_html = f'<div class="card-sub">{_esc(sub)}</div>' if sub else ''
    return (
        f'<div class="card">'
        f'<div class="card-label">{_esc(label)}</div>'
        f'<div class="card-value{tone_cls}">{_esc(value)}</div>'
        f'{sub_html}'
        f'</div>'
    )


def _tone_sign(val: float | None) -> str:
    if val is None or not math.isfinite(val):
        return ''
    if val > 0.0:
        return 'pos'
    if val < 0.0:
        return 'neg'
    return ''


def _render_kpi_cards(summary: PerformanceSummary) -> str:
    cards = [
        _metric_card(
            'Total Return',
            _fmt_pct(summary.total_return),
            sub=f'Benchmark: {_fmt_pct(summary.benchmark_return)}'
            if summary.benchmark_return is not None
            else '',
            tone=_tone_sign(summary.total_return),
        ),
        _metric_card('CAGR', _fmt_pct(summary.cagr), tone=_tone_sign(summary.cagr)),
        _metric_card(
            'Sharpe Ratio',
            _fmt_float(summary.sharpe_ratio),
            sub=f'Sortino: {_fmt_float(summary.sortino_ratio)}',
            tone=_tone_sign(summary.sharpe_ratio),
        ),
        _metric_card(
            'Max Drawdown',
            _fmt_pct(summary.max_drawdown),
            sub=(
                f'{summary.max_drawdown_duration_bars} bars '
                f'({summary.max_drawdown_duration_hours:.1f}h)'
            ),
            tone='neg' if summary.max_drawdown < 0 else '',
        ),
        _metric_card(
            'Profit Factor',
            _fmt_float(summary.profit_factor),
            sub=f'Calmar: {_fmt_float(summary.calmar_ratio)}',
        ),
        _metric_card(
            'Win Rate',
            _fmt_pct_unsigned(summary.win_rate),
            sub=f'Payoff: {_fmt_float(summary.payoff_ratio)}x',
        ),
        _metric_card(
            'Closed Trades',
            str(summary.num_trades),
            sub=f'Long: {summary.long_trades} / Short: {summary.short_trades}',
        ),
        _metric_card(
            'Expectancy / Trade',
            _fmt_currency(summary.expectancy, signed=True),
            sub=f'Avg Hold: {summary.avg_bars_held:.1f} bars',
            tone=_tone_sign(summary.expectancy),
        ),
        _metric_card(
            'Exposure',
            _fmt_pct_unsigned(summary.exposure_pct),
            sub=f'Ann Vol: {_fmt_pct_unsigned(summary.annual_volatility)}',
        ),
        _metric_card(
            'Transaction Costs',
            _fmt_currency(summary.total_commission + summary.total_slippage),
            sub=(
                f'Comm: {_fmt_currency(summary.total_commission)} | '
                f'Slip: {_fmt_currency(summary.total_slippage)}'
            ),
        ),
    ]
    if summary.alpha is not None:
        cards.append(
            _metric_card(
                'Alpha (Ann.)',
                _fmt_pct(summary.alpha),
                sub=f'Info Ratio: {_fmt_float(summary.information_ratio)}',
                tone=_tone_sign(summary.alpha),
            )
        )
    return '<div class="cards-grid">' + '\n'.join(cards) + '</div>'


def _render_option_overlay_section(option_result: OptionOverlayResult) -> str:
    u = option_result.underlying_result.summary
    o = option_result.option_summary
    cfg = option_result.config
    skipped = int(option_result.metadata.get('skipped_trades', 0))

    rows = [
        ('Total Return', _fmt_pct(u.total_return), _fmt_pct(o.total_return)),
        ('CAGR', _fmt_pct(u.cagr), _fmt_pct(o.cagr)),
        ('Sharpe Ratio', _fmt_float(u.sharpe_ratio), _fmt_float(o.sharpe_ratio)),
        ('Sortino Ratio', _fmt_float(u.sortino_ratio), _fmt_float(o.sortino_ratio)),
        ('Max Drawdown', _fmt_pct(u.max_drawdown), _fmt_pct(o.max_drawdown)),
        ('Profit Factor', _fmt_float(u.profit_factor), _fmt_float(o.profit_factor)),
        ('Win Rate', _fmt_pct_unsigned(u.win_rate), _fmt_pct_unsigned(o.win_rate)),
        ('Closed Trades', str(u.num_trades), f'{o.num_trades} (skipped: {skipped})'),
        (
            'Expectancy / Trade',
            _fmt_currency(u.expectancy, signed=True),
            _fmt_currency(o.expectancy, signed=True),
        ),
        (
            'Commissions &amp; Spread/Slippage',
            _fmt_currency(u.total_commission + u.total_slippage),
            _fmt_currency(o.total_commission + o.total_slippage),
        ),
    ]

    tbody = '\n'.join(
        f'<tr><td>{label}</td><td class="num">{_esc(uv)}</td><td class="num">{_esc(ov)}</td></tr>'
        for label, uv, ov in rows
    )

    cfg_meta = (
        f'Delta: {cfg.target_delta:.2f} &middot; DTE: {cfg.dte}d &middot; '
        f'IV Mode: {_esc(cfg.iv_mode)} &middot; Max Risk/Trade: {cfg.max_risk_pct * 100:.1f}% '
        f'&middot; Spread: {cfg.spread_bps:.0f} bps &middot; '
        f'Comm: ${cfg.commission_per_contract:.2f}/contract'
    )

    return (
        '<section class="panel">'
        '<h2>Option Overlay Comparison (Black-Scholes)</h2>'
        f'<p class="muted">{cfg_meta}</p>'
        '<div class="table-wrap"><table>'
        '<thead><tr><th>Metric</th><th class="num">Underlying</th>'
        '<th class="num">Option Overlay</th></tr></thead>'
        f'<tbody>{tbody}</tbody>'
        '</table></div>'
        '</section>'
    )


def _render_evaluation_section(evaluation: EvaluationReport) -> str:
    verdict_cls = {
        'PROMOTED': 'badge-pass',
        'SCREENED': 'badge-warn',
        'REJECTED': 'badge-fail',
    }.get(evaluation.verdict, 'badge-neutral')

    meta_bits: list[str] = [
        f'Verdict: <span class="badge {verdict_cls}">{_esc(evaluation.verdict)}</span>',
        f'Spec Hash: <code>{_esc(evaluation.spec_hash)}</code>',
    ]
    if evaluation.ledger_run_id:
        meta_bits.append(f'Ledger Run: <code>{_esc(evaluation.ledger_run_id)}</code>')
    if evaluation.deflated_sharpe is not None:
        meta_bits.append(f'Deflated Sharpe: <strong>{evaluation.deflated_sharpe:.3f}</strong>')
    if evaluation.parity_report is not None:
        p = evaluation.parity_report
        p_cls = 'badge-pass' if p.passed else 'badge-fail'
        p_txt = 'PASS' if p.passed else 'FAIL'
        meta_bits.append(
            f'Parity: <span class="badge {p_cls}">{p_txt}</span> '
            f'({p.matched_trades}/{p.reference_trades} trades, '
            f'{p.max_price_diff_bps:.1f} bps max diff)'
        )

    stage_rows: list[str] = []
    for sr in evaluation.stage_results:
        badge = (
            '<span class="badge badge-pass">PASS</span>'
            if sr.passed
            else '<span class="badge badge-fail">FAIL</span>'
        )
        checks_html = ', '.join(
            f'<span class="{"pos" if ok else "neg"}">{"&#10003;" if ok else "&#10007;"} '
            f'{_esc(k)}</span>'
            for k, ok in sr.checks.items()
        )
        metrics_html = ', '.join(
            f'{_esc(k)}={v:.3f}' if isinstance(v, float) else f'{_esc(k)}={_esc(v)}'
            for k, v in sr.metrics.items()
            if v is not None
        )
        stage_rows.append(
            f'<tr><td><strong>{_esc(sr.stage)}</strong></td>'
            f'<td>{badge}</td>'
            f'<td>{checks_html}</td>'
            f'<td class="muted">{metrics_html}</td></tr>'
        )

    stages_table = ''
    if stage_rows:
        stages_table = (
            '<div class="table-wrap"><table>'
            '<thead><tr><th>Stage</th><th>Status</th><th>Checks</th><th>Metrics</th></tr></thead>'
            f'<tbody>{"".join(stage_rows)}</tbody>'
            '</table></div>'
        )

    failures_html = ''
    if evaluation.failure_reasons:
        items = ''.join(f'<li>{_esc(r)}</li>' for r in evaluation.failure_reasons)
        failures_html = f'<h3>Failure Reasons</h3><ul class="diag-list fail-list">{items}</ul>'

    recs_html = ''
    if evaluation.recommendations:
        items = ''.join(f'<li>{_esc(r)}</li>' for r in evaluation.recommendations)
        recs_html = f'<h3>Recommendations</h3><ul class="diag-list">{items}</ul>'

    return (
        '<section class="panel">'
        '<h2>Promotion Gate Evaluation</h2>'
        f'<div class="meta-row">{" &nbsp;&middot;&nbsp; ".join(meta_bits)}</div>'
        f'{stages_table}'
        f'{failures_html}'
        f'{recs_html}'
        '</section>'
    )


def _render_trades_section(result: BacktestResult, *, max_rows: int = 500) -> str:
    total = len(result.trades)
    if total == 0:
        return (
            '<section class="panel">'
            '<h2>Closed Trades</h2>'
            '<p class="muted">No closed trades recorded during this backtest.</p>'
            '</section>'
        )

    shown = result.trades[:max_rows]
    rows: list[str] = []
    for t in shown:
        side_cls = 'badge-long' if t.side is Side.LONG else 'badge-short'
        pnl_cls = _tone_sign(t.net_pnl)
        rows.append(
            '<tr>'
            f'<td class="num">{t.trade_id}</td>'
            f'<td><span class="badge {side_cls}">{_esc(t.side.value.upper())}</span></td>'
            f'<td>{_esc(_fmt_ts(t.entry_time))}</td>'
            f'<td>{_esc(_fmt_ts(t.exit_time))}</td>'
            f'<td class="num">{t.entry_price:,.2f}</td>'
            f'<td class="num">{t.exit_price:,.2f}</td>'
            f'<td class="num">{t.qty:,.2f}</td>'
            f'<td class="num {pnl_cls}">{_esc(_fmt_currency(t.net_pnl, signed=True))}</td>'
            f'<td class="num {pnl_cls}">{_esc(_fmt_pct(t.return_pct))}</td>'
            f'<td class="num">{t.bars_held}</td>'
            f'<td class="num">{_esc(_fmt_pct(t.mfe_pct))}</td>'
            f'<td class="num">{_esc(_fmt_pct(t.mae_pct))}</td>'
            f'<td><code>{_esc(t.exit_reason.value)}</code></td>'
            '</tr>'
        )

    note = (
        f'<p class="muted">Showing first {max_rows} of {total} closed trades.</p>'
        if total > max_rows
        else f'<p class="muted">{total} closed trade(s).</p>'
    )

    return (
        '<section class="panel">'
        '<h2>Closed Trades</h2>'
        f'{note}'
        '<div class="table-wrap"><table>'
        '<thead><tr>'
        '<th class="num">#</th><th>Side</th><th>Entry</th><th>Exit</th>'
        '<th class="num">Entry Px</th><th class="num">Exit Px</th><th class="num">Qty</th>'
        '<th class="num">Net PnL</th><th class="num">Return</th><th class="num">Bars</th>'
        '<th class="num">MFE</th><th class="num">MAE</th><th>Reason</th>'
        '</tr></thead>'
        f'<tbody>{"".join(rows)}</tbody>'
        '</table></div>'
        '</section>'
    )


_CSS = """
:root {
  --bg: #f8fafc;
  --panel: #ffffff;
  --border: #e2e8f0;
  --text: #0f172a;
  --muted: #64748b;
  --grid: #e2e8f0;
  --pos: #15803d;
  --neg: #dc2626;
  --accent: #2563eb;
  --code-bg: #f1f5f9;
}
@media (prefers-color-scheme: dark) {
  :root {
    --bg: #0b1120;
    --panel: #111827;
    --border: #1f2937;
    --text: #f1f5f9;
    --muted: #94a3b8;
    --grid: #1f2937;
    --pos: #4ade80;
    --neg: #f87171;
    --accent: #60a5fa;
    --code-bg: #1e293b;
  }
}
* { box-sizing: border-box; }
body {
  margin: 0;
  padding: 24px 16px 48px;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  background: var(--bg);
  color: var(--text);
  line-height: 1.5;
}
.container { max-width: 1120px; margin: 0 auto; }
header.hero {
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 20px 24px;
  margin-bottom: 18px;
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
}
header.hero h1 { margin: 0 0 4px; font-size: 1.45rem; }
.meta-row { color: var(--muted); font-size: 0.88rem; }
.muted { color: var(--muted); font-size: 0.88rem; margin: 0 0 12px; }
.panel {
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 18px 22px;
  margin-bottom: 18px;
}
.panel h2 { margin: 0 0 12px; font-size: 1.08rem; }
.panel h3 { margin: 14px 0 8px; font-size: 0.95rem; }
.cards-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(185px, 1fr));
  gap: 12px;
  margin-bottom: 18px;
}
.card {
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 14px 16px;
}
.card-label { font-size: 0.78rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
.card-value { font-size: 1.32rem; font-weight: 700; margin-top: 4px; }
.card-sub { font-size: 0.78rem; color: var(--muted); margin-top: 2px; }
.pos { color: var(--pos); }
.neg { color: var(--neg); }
.chart-svg { width: 100%; height: auto; display: block; }
.grid-line { stroke: var(--grid); stroke-width: 1; }
.axis-label { fill: var(--muted); font-size: 11px; font-family: ui-monospace, SFMono-Regular, monospace; }
.chart-legend { display: flex; gap: 16px; margin-bottom: 8px; font-size: 0.84rem; color: var(--muted); }
.legend-item { display: inline-flex; align-items: center; gap: 6px; }
.legend-swatch { width: 12px; height: 3px; display: inline-block; border-radius: 2px; }
.empty-chart { padding: 28px; text-align: center; color: var(--muted); }
.table-wrap { overflow-x: auto; }
table { width: 100%; border-collapse: collapse; font-size: 0.86rem; }
th, td { padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: left; white-space: nowrap; }
th { font-weight: 600; color: var(--muted); font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.03em; }
.num { text-align: right; font-variant-numeric: tabular-nums; }
code { background: var(--code-bg); padding: 2px 5px; border-radius: 4px; font-size: 0.82rem; }
.badge { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 0.74rem; font-weight: 700; letter-spacing: 0.03em; }
.badge-pass, .badge-long { background: rgba(21, 128, 61, 0.16); color: var(--pos); }
.badge-fail, .badge-short { background: rgba(220, 38, 38, 0.16); color: var(--neg); }
.badge-warn { background: rgba(217, 119, 6, 0.18); color: #d97706; }
.badge-neutral { background: var(--code-bg); color: var(--muted); }
.diag-list { margin: 4px 0 0; padding-left: 20px; font-size: 0.88rem; }
.fail-list li { color: var(--neg); }
footer { text-align: center; color: var(--muted); font-size: 0.78rem; margin-top: 24px; }
"""


def generate_html_report(
    result: BacktestResult,
    *,
    option_result: OptionOverlayResult | None = None,
    evaluation: EvaluationReport | None = None,
    title: str | None = None,
) -> str:
    """Render a self-contained HTML tearsheet with inline SVG equity & drawdown charts."""
    page_title = title or f'{result.strategy_name} — {result.symbol} ({result.timeframe.value})'

    date_range = 'N/A'
    if not result.equity_curve.empty:
        start_s = _fmt_ts(result.equity_curve.index[0])
        end_s = _fmt_ts(result.equity_curve.index[-1])
        date_range = f'{start_s} &rarr; {end_s}'

    verdict_badge = ''
    if evaluation is not None:
        v_cls = {
            'PROMOTED': 'badge-pass',
            'SCREENED': 'badge-warn',
            'REJECTED': 'badge-fail',
        }.get(evaluation.verdict, 'badge-neutral')
        verdict_badge = f'<span class="badge {v_cls}">{_esc(evaluation.verdict)}</span>'

    option_equity = option_result.option_equity_curve if option_result is not None else None
    equity_svg = _render_equity_svg(
        result.equity_curve,
        benchmark=result.benchmark_equity,
        option_equity=option_equity,
    )
    dd_svg = _render_drawdown_svg(result.equity_curve)

    sections: list[str] = [
        _render_kpi_cards(result.summary),
        '<section class="panel"><h2>Equity Curve</h2>' + equity_svg + '</section>',
        '<section class="panel"><h2>Drawdown</h2>' + dd_svg + '</section>',
    ]
    if option_result is not None:
        sections.append(_render_option_overlay_section(option_result))
    if evaluation is not None:
        sections.append(_render_evaluation_section(evaluation))
    sections.append(_render_trades_section(result))

    return (
        '<!DOCTYPE html>\n'
        '<html lang="en">\n'
        '<head>\n'
        '  <meta charset="utf-8" />\n'
        '  <meta name="viewport" content="width=device-width, initial-scale=1" />\n'
        f'  <title>{_esc(page_title)}</title>\n'
        f'  <style>{_CSS}</style>\n'
        '</head>\n'
        '<body>\n'
        '  <div class="container">\n'
        '    <header class="hero">\n'
        '      <div>\n'
        f'        <h1>{_esc(page_title)}</h1>\n'
        '        <div class="meta-row">'
        f'Strategy: <strong>{_esc(result.strategy_name)}</strong> &middot; '
        f'Symbol: <strong>{_esc(result.symbol)}</strong> &middot; '
        f'Timeframe: <code>{_esc(result.timeframe.value)}</code> &middot; '
        f'Backend: <code>{_esc(result.backend)}</code> &middot; '
        f'Bars: {result.summary.bars_count:,} &middot; '
        f'Range: {date_range}'
        '        </div>\n'
        '      </div>\n'
        f'      <div>{verdict_badge}</div>\n'
        '    </header>\n'
        f'    {"".join(sections)}\n'
        '    <footer>Generated by QuantEval v2.0 (self-contained SVG tearsheet)</footer>\n'
        '  </div>\n'
        '</body>\n'
        '</html>\n'
    )


def save_html_report(
    result: BacktestResult,
    output_path: str | Path,
    *,
    option_result: OptionOverlayResult | None = None,
    evaluation: EvaluationReport | None = None,
    title: str | None = None,
) -> Path:
    """Generate and write a self-contained HTML tearsheet to ``output_path``."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    html_text = generate_html_report(
        result,
        option_result=option_result,
        evaluation=evaluation,
        title=title,
    )
    out.write_text(html_text, encoding='utf-8')
    return out
