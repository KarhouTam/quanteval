"""Agent-first Typer CLI for QuantEval v2.0."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd
import typer
import yaml
from pydantic import ValidationError
from rich.console import Console
from rich.table import Table

from quanteval.dsl import (
    DEFAULT_REGISTRY,
    ComponentRegistry,
    IndicatorSpec,
    StrategySpec,
    export_json_schemas,
)
from quanteval.exceptions import DataError, DSLError, QuantEvalError
from quanteval.types import (
    BacktestResult,
    CostConfig,
    ExecutionConfig,
    OptionOverlayConfig,
    OptionOverlayResult,
    Timeframe,
)

if TYPE_CHECKING:
    from quanteval.contracts import OptionModel
    from quanteval.engine import FastBacktestEngine
    from quanteval.pine.pyne_backend import PyneCoreBackend
    from quanteval.pine.validator import PineValidationResult

app = typer.Typer(
    name='quanteval',
    help='US equities & options quantitative research, RSI search, and Pine v6 CLI.',
    no_args_is_help=True,
    pretty_exceptions_enable=False,
)
data_app = typer.Typer(help='Fetch, import, resample, and inspect US market OHLCV data.')
schema_app = typer.Typer(help='Export JSON Schemas for DSL specifications.')
pine_app = typer.Typer(help='Compile DSL specs to Pine Script v6 / @pyne and verify parity.')
ledger_app = typer.Typer(help='Query, inspect, and diagnose the RSI experiment ledger.')
library_app = typer.Typer(
    help='Browse and inspect composable indicator and strategy library specs.'
)

app.add_typer(data_app, name='data')
app.add_typer(schema_app, name='schema')
app.add_typer(pine_app, name='pine')
app.add_typer(ledger_app, name='ledger')
app.add_typer(library_app, name='library')


def _make_option_overlay(default_config: OptionOverlayConfig) -> OptionModel:
    from quanteval.options import BlackScholesOptionOverlay

    class _ConfiguredOptionOverlay(BlackScholesOptionOverlay):
        def simulate(
            self,
            underlying_result: BacktestResult,
            config: OptionOverlayConfig | None = None,
            *,
            iv_series: pd.Series | None = None,
        ) -> OptionOverlayResult:
            return super().simulate(
                underlying_result,
                config=config if config is not None else default_config,
                iv_series=iv_series,
            )

    return _ConfiguredOptionOverlay()


def _resolve_costs(
    base_costs: CostConfig,
    *,
    cost_preset: str | None = None,
    slippage_bps: float | None = None,
    stop_slippage_mult: float | None = None,
    commission_per_share: float | None = None,
    min_commission: float | None = None,
) -> CostConfig:
    costs = CostConfig.preset(cost_preset) if cost_preset is not None else base_costs
    updates: dict[str, float] = {}
    if slippage_bps is not None:
        updates['slippage_bps'] = slippage_bps
    if stop_slippage_mult is not None:
        updates['stop_slippage_mult'] = stop_slippage_mult
    if commission_per_share is not None:
        updates['commission_per_share'] = commission_per_share
    if min_commission is not None:
        updates['min_commission'] = min_commission
    return costs.model_copy(update=updates) if updates else costs


def _resolve_option_config(
    *,
    cost_preset: str | None,
    option_delta: float,
    option_dte: int,
    option_risk_pct: float,
    option_spread_bps: float | None = None,
    option_min_half_spread: float | None = None,
    option_commission: float | None = None,
) -> OptionOverlayConfig:
    overrides: dict[str, Any] = {
        'target_delta': option_delta,
        'dte': option_dte,
        'max_risk_pct': option_risk_pct,
    }
    if option_spread_bps is not None:
        overrides['spread_bps'] = option_spread_bps
    if option_min_half_spread is not None:
        overrides['min_half_spread'] = option_min_half_spread
    if option_commission is not None:
        overrides['commission_per_contract'] = option_commission
    if cost_preset is not None:
        return OptionOverlayConfig.for_broker(cost_preset, **overrides)
    return OptionOverlayConfig(**overrides)


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    return obj


def _emit_json(payload: Any) -> None:
    clean = _sanitize_json(payload)
    typer.echo(json.dumps(clean, indent=2, default=str))


def _fail(message: str, *, json_output: bool = False, extra: dict[str, Any] | None = None) -> None:
    if json_output:
        payload: dict[str, Any] = {'error': message}
        if extra:
            payload.update(extra)
        _emit_json(payload)
    else:
        typer.echo(f'Error: {message}', err=True)
    raise typer.Exit(code=1)


def _load_any_spec(spec_path: Path) -> IndicatorSpec | StrategySpec:
    if not spec_path.exists():
        raise DSLError(f'Spec file not found: {spec_path}')
    text = spec_path.read_text(encoding='utf-8')
    try:
        raw = json.loads(text) if spec_path.suffix.lower() == '.json' else yaml.safe_load(text)
    except Exception as exc:
        raise DSLError(f'Failed to parse {spec_path}: {exc}') from exc
    if not isinstance(raw, dict):
        raise DSLError(f'Spec file must deserialize to a mapping: {spec_path}')
    kind = raw.get('kind')
    if kind == 'indicator' or (kind is None and 'outputs' in raw):
        return IndicatorSpec.model_validate(raw)
    return StrategySpec.model_validate(raw)


def _load_strategy_spec(spec_path: Path) -> StrategySpec:
    if not spec_path.exists():
        raise DSLError(f'Strategy spec file not found: {spec_path}')
    return StrategySpec.load(spec_path)


def _load_bars(
    *,
    symbol: str,
    timeframe: Timeframe,
    data_path: Path | None,
    provider: str,
    cache_dir: Path,
    start: str | None,
    end: str | None,
    rth_only: bool = True,
    refresh: bool = False,
) -> pd.DataFrame:
    if data_path is not None:
        from quanteval.data import infer_bar_minutes, load_ohlcv_file, resample_bars
        from quanteval.data.providers import slice_ohlcv_frame

        df = load_ohlcv_file(data_path)
        if start is not None or end is not None:
            df = slice_ohlcv_frame(df, start=start, end=end)
        inferred_mins = infer_bar_minutes(df)
        if inferred_mins is not None and inferred_mins > timeframe.minutes + 1e-6:
            raise DataError(
                f'Cannot use coarser data (~{inferred_mins:g}m) for finer timeframe '
                f'{timeframe.value} ({timeframe.minutes}m)'
            )
        if inferred_mins is not None and inferred_mins < timeframe.minutes - 1e-6:
            df = resample_bars(df, timeframe, rth_only=rth_only)
        return df

    from quanteval.data import DataCatalog

    catalog = DataCatalog(cache_dir=cache_dir, default_provider=provider)
    return catalog.load_bars(
        symbol,
        timeframe,
        start=start,
        end=end,
        provider=provider,
        refresh=refresh,
        rth_only=rth_only,
    )


def _make_engine(backend: str) -> FastBacktestEngine | PyneCoreBackend:
    key = backend.strip().lower()
    if key == 'fast':
        from quanteval.engine import FastBacktestEngine

        return FastBacktestEngine()
    if key == 'pynecore':
        from quanteval.pine.pyne_backend import PyneCoreBackend

        return PyneCoreBackend()
    raise QuantEvalError(f"Unsupported backend '{backend}'. Expected 'fast' or 'pynecore'.")


def _dataframe_metadata(df: pd.DataFrame) -> dict[str, Any]:
    from quanteval.data import infer_timeframe

    inferred = infer_timeframe(df)
    return {
        'rows': len(df),
        'start': df.index[0].isoformat() if len(df) > 0 else None,
        'end': df.index[-1].isoformat() if len(df) > 0 else None,
        'inferred_timeframe': inferred.value if inferred is not None else None,
        'columns': list(df.columns),
    }


# ---------------------------------------------------------------------------
# data subcommands
# ---------------------------------------------------------------------------


@data_app.command('fetch')
def data_fetch(
    symbol: str = typer.Argument(..., help='US equity or ETF symbol (e.g. QQQ, SPY).'),
    tf: str = typer.Option('5m', '--tf', '--timeframe', help='Bar timeframe (1m, 5m, 1h, 4h, 1d).'),
    provider: str = typer.Option(
        'yfinance', '--provider', help='Data provider (yfinance, alpaca).'
    ),
    start: str | None = typer.Option(None, '--start', help='Inclusive start date/timestamp.'),
    end: str | None = typer.Option(None, '--end', help='Inclusive end date/timestamp.'),
    cache_dir: Path = typer.Option(Path('./data_cache'), '--cache-dir', help='Parquet cache dir.'),
    feed: str = typer.Option('sip', '--feed', help='Alpaca market data feed (sip, iex).'),
    adjustment: str = typer.Option(
        'split', '--adjustment', help='Alpaca price adjustment (split, all, raw).'
    ),
    refresh: bool = typer.Option(False, '--refresh/--no-refresh', help='Bypass local cache.'),
    rth_only: bool = typer.Option(True, '--rth-only/--no-rth-only', help='Filter to US RTH.'),
    out: Path | None = typer.Option(None, '--out', help='Optional output Parquet/CSV path.'),
    json_output: bool = typer.Option(False, '--json', help='Emit machine-readable JSON.'),
) -> None:
    """Fetch OHLCV bars from a provider and cache them in Parquet."""
    try:
        from quanteval.data import AlpacaProvider, DataCatalog

        timeframe = Timeframe.parse(tf)
        prov_key = provider.strip().lower()
        custom_providers: dict[str, Any] = {}
        if prov_key == 'alpaca':
            custom_providers['alpaca'] = AlpacaProvider(
                feed=feed.strip().lower(),
                adjustment=adjustment.strip().lower(),
                rth_only=rth_only,
            )
        catalog = DataCatalog(
            cache_dir=cache_dir,
            providers=custom_providers or None,
            default_provider=prov_key,
        )
        df = catalog.load_bars(
            symbol,
            timeframe,
            start=start,
            end=end,
            provider=provider,
            refresh=refresh,
            rth_only=rth_only,
        )
        if out is not None:
            out.parent.mkdir(parents=True, exist_ok=True)
            if out.suffix.lower() == '.csv':
                df.to_csv(out)
            else:
                df.to_parquet(out)

        payload = {
            'symbol': symbol.strip().upper(),
            'timeframe': timeframe.value,
            'provider': provider.strip().lower(),
            'out': str(out) if out is not None else None,
            **_dataframe_metadata(df),
        }
        if json_output:
            _emit_json(payload)
            return
        Console().print(
            f'Fetched {payload["rows"]} bars for {payload["symbol"]} ({payload["timeframe"]}) '
            f'[{payload["start"]} -> {payload["end"]}]'
        )
    except (QuantEvalError, ValueError) as exc:
        _fail(str(exc), json_output=json_output)


@data_app.command('import-file')
def data_import_file(
    path: Path = typer.Argument(..., help='Local Parquet or CSV (incl. TradingView export).'),
    symbol: str = typer.Option(..., '--symbol', '-s', help='Symbol name for catalog storage.'),
    tf: str = typer.Option('5m', '--tf', '--timeframe', help='Bar timeframe (1m, 5m, 1h, 4h, 1d).'),
    provider: str = typer.Option('local', '--provider', help='Catalog provider namespace.'),
    cache_dir: Path = typer.Option(Path('./data_cache'), '--cache-dir', help='Parquet cache dir.'),
    rth_only: bool = typer.Option(False, '--rth-only/--no-rth-only', help='Filter to US RTH.'),
    json_output: bool = typer.Option(False, '--json', help='Emit machine-readable JSON.'),
) -> None:
    """Import a local Parquet/CSV file into the Parquet bar catalog."""
    try:
        from quanteval.data import DataCatalog

        timeframe = Timeframe.parse(tf)
        catalog = DataCatalog(cache_dir=cache_dir)
        df = catalog.import_file(
            path,
            symbol=symbol,
            timeframe=timeframe,
            provider=provider,
            rth_only=rth_only,
        )
        payload = {
            'source': str(path),
            'symbol': symbol.strip().upper(),
            'timeframe': timeframe.value,
            'provider': provider.strip().lower(),
            'cache_path': str(catalog.store.path_for(provider, symbol, timeframe)),
            **_dataframe_metadata(df),
        }
        if json_output:
            _emit_json(payload)
            return
        Console().print(
            f'Imported {payload["rows"]} bars for {payload["symbol"]} ({payload["timeframe"]}) '
            f'into {payload["cache_path"]}'
        )
    except (QuantEvalError, ValueError) as exc:
        _fail(str(exc), json_output=json_output)


@data_app.command('resample')
def data_resample(
    path: Path = typer.Argument(..., help='Input OHLCV Parquet/CSV file.'),
    to: str = typer.Option(..., '--to', '--tf', help='Target timeframe (5m, 1h, 4h, 1d).'),
    out: Path | None = typer.Option(None, '--out', '-o', help='Output Parquet/CSV file.'),
    rth_only: bool = typer.Option(True, '--rth-only/--no-rth-only', help='Filter to US RTH.'),
    json_output: bool = typer.Option(False, '--json', help='Emit machine-readable JSON.'),
) -> None:
    """Resample an OHLCV file using TradingView-aligned 09:30 ET anchoring."""
    try:
        from quanteval.data import load_ohlcv_file, resample_bars

        target_tf = Timeframe.parse(to)
        raw_df = load_ohlcv_file(path)
        resampled = resample_bars(raw_df, target_tf, rth_only=rth_only)
        if out is not None:
            out.parent.mkdir(parents=True, exist_ok=True)
            if out.suffix.lower() == '.csv':
                resampled.to_csv(out)
            else:
                resampled.to_parquet(out)

        payload = {
            'source': str(path),
            'source_rows': len(raw_df),
            'target_timeframe': target_tf.value,
            'out': str(out) if out is not None else None,
            **_dataframe_metadata(resampled),
        }
        if json_output:
            _emit_json(payload)
            return
        Console().print(
            f'Resampled {len(raw_df)} -> {len(resampled)} bars at {target_tf.value}'
            + (f' (saved to {out})' if out else '')
        )
    except (QuantEvalError, ValueError) as exc:
        _fail(str(exc), json_output=json_output)


@data_app.command('inspect')
def data_inspect(
    cache_dir: Path = typer.Option(Path('./data_cache'), '--cache-dir', help='Parquet cache dir.'),
    provider: str | None = typer.Option(None, '--provider', help='Filter by provider.'),
    symbol: str | None = typer.Option(None, '--symbol', help='Filter by symbol.'),
    tf: str | None = typer.Option(None, '--tf', '--timeframe', help='Filter by timeframe.'),
    file: Path | None = typer.Option(None, '--file', help='Inspect a single local OHLCV file.'),
    json_output: bool = typer.Option(False, '--json', help='Emit machine-readable JSON.'),
) -> None:
    """Inspect cached datasets in the Parquet store or a single local OHLCV file."""
    try:
        from quanteval.data import DataCatalog, load_ohlcv_file

        if file is not None:
            df = load_ohlcv_file(file)
            payload = {'file': str(file), **_dataframe_metadata(df)}
            if json_output:
                _emit_json(payload)
                return
            Console().print(
                f'{file}: {payload["rows"]} rows ({payload["inferred_timeframe"]}) '
                f'[{payload["start"]} -> {payload["end"]}]'
            )
            return

        catalog = DataCatalog(cache_dir=cache_dir)
        entries = catalog.inspect_cache(provider=provider, symbol=symbol, timeframe=tf)
        payload = {'cache_dir': str(cache_dir), 'count': len(entries), 'entries': entries}
        if json_output:
            _emit_json(payload)
            return

        console = Console()
        if not entries:
            console.print(f'No cached datasets found in {cache_dir}')
            return
        table = Table(title='Cached Datasets')
        for col in ('Provider', 'Symbol', 'TF', 'Rows', 'Start', 'End'):
            table.add_column(col)
        for e in entries:
            table.add_row(
                str(e.get('provider', '')),
                str(e.get('symbol', '')),
                str(e.get('timeframe', '')),
                str(e.get('rows', '')),
                str(e.get('start', '')),
                str(e.get('end', '')),
            )
        console.print(table)
    except (QuantEvalError, ValueError) as exc:
        _fail(str(exc), json_output=json_output)


@data_app.command('pull')
def data_pull(
    provider: str | None = typer.Option(
        None, '--provider', help='Filter by cached provider (e.g. alpaca, yfinance).'
    ),
    symbol: str | None = typer.Option(None, '--symbol', '-s', help='Filter by symbol.'),
    tf: str | None = typer.Option(None, '--tf', '--timeframe', help='Filter by timeframe.'),
    end: str | None = typer.Option(None, '--end', help='Optional inclusive end date/timestamp.'),
    cache_dir: Path = typer.Option(Path('./data_cache'), '--cache-dir', help='Parquet cache dir.'),
    full_refresh_on_split: bool = typer.Option(
        False,
        '--full-refresh-on-split/--no-full-refresh-on-split',
        help='Automatically re-fetch the full cached span if overlap detects a split.',
    ),
    json_output: bool = typer.Option(False, '--json', help='Emit machine-readable JSON.'),
) -> None:
    """Incrementally pull the latest bars into existing cached Parquet datasets."""
    try:
        from quanteval.data import DataCatalog

        catalog = DataCatalog(cache_dir=cache_dir)
        results = catalog.sync(
            provider=provider,
            symbol=symbol,
            timeframe=tf,
            end=end,
            full_refresh_on_split=full_refresh_on_split,
        )
        updated_count = sum(1 for r in results if r['status'] in ('updated', 'rebuilt_split'))
        up_to_date_count = sum(1 for r in results if r['status'] == 'up_to_date')
        payload = {
            'cache_dir': str(cache_dir),
            'count': len(results),
            'updated': updated_count,
            'up_to_date': up_to_date_count,
            'results': results,
        }
        if json_output:
            _emit_json(payload)
            return

        console = Console()
        if not results:
            console.print(f'No cached datasets matched in {cache_dir}')
            return
        table = Table(title='Cache Pull Summary')
        for col in ('Provider', 'Symbol', 'TF', 'Status', '+Rows', 'Old End', 'New End'):
            table.add_column(col)
        for r in results:
            table.add_row(
                str(r['provider']),
                str(r['symbol']),
                str(r['timeframe']),
                str(r['status']),
                f'{int(r["added_rows"]):+d}',
                str(r['old_end']),
                str(r['new_end']),
            )
        console.print(table)
    except (QuantEvalError, ValueError) as exc:
        _fail(str(exc), json_output=json_output)


# ---------------------------------------------------------------------------
# schema subcommand
# ---------------------------------------------------------------------------


@schema_app.command('export')
def schema_export(
    out: Path | None = typer.Option(None, '--out', '-o', help='Optional directory to write files.'),
    json_output: bool = typer.Option(False, '--json', help='Emit machine-readable JSON.'),
) -> None:
    """Export JSON Schemas for IndicatorSpec, StrategySpec, and execution/option configs."""
    schemas = export_json_schemas(out)
    if out is None:
        _emit_json(schemas)
        return
    written = {name: str(out / f'{name}.schema.json') for name in schemas}
    if json_output:
        _emit_json({'output_dir': str(out), 'schemas': written})
        return
    Console().print(f'Exported {len(written)} JSON schemas to {out}')


def _load_library_registry(library_dir: Path | None) -> ComponentRegistry:
    if library_dir is None:
        return DEFAULT_REGISTRY
    registry = ComponentRegistry()
    registry.load_directory(library_dir)
    return registry


def _spec_role(spec: IndicatorSpec | StrategySpec) -> str | None:
    role = spec.metadata.get('role') or spec.metadata.get('archetype')
    return str(role) if role is not None else None


def _spec_timeframes(spec: IndicatorSpec | StrategySpec) -> list[str]:
    if isinstance(spec, StrategySpec):
        return [spec.timeframe.value]
    raw = spec.metadata.get('timeframes')
    if isinstance(raw, list):
        return [str(t) for t in raw]
    return []


def _timeframe_matches(timeframes: list[str], target_tf: str) -> bool:
    for tf_str in timeframes:
        try:
            if Timeframe.parse(tf_str).value == target_tf:
                return True
        except (DataError, ValueError):
            if tf_str.strip().lower() == target_tf:
                return True
    return False


def _indicator_snippets(spec: IndicatorSpec) -> tuple[str, str]:
    first_output = next(iter(spec.outputs), None)
    call_block: dict[str, Any] = {'kind': 'indicator', 'name': spec.name}
    if first_output is not None:
        call_block['output'] = first_output
    if spec.params:
        call_block['args'] = spec.default_params()
    let_name = f'{spec.name}_{first_output}' if first_output else spec.name
    yaml_snippet = yaml.safe_dump({'lets': {let_name: call_block}}, sort_keys=False).strip()

    py_args = [repr(spec.name)]
    if first_output is not None:
        py_args.append(f'output={first_output!r}')
    for pname, pspec in spec.params.items():
        py_args.append(f'{pname}={pspec.default!r}')
    python_snippet = f'indicator_call({", ".join(py_args)})'
    return yaml_snippet, python_snippet


def _render_params_table(console: Console, params: dict[str, Any]) -> None:
    if not params:
        return
    table = Table(title='Parameters')
    for col in ('Name', 'Type', 'Default', 'Min', 'Max', 'Step', 'Description'):
        table.add_column(col)
    for pname, pspec in params.items():
        table.add_row(
            pname,
            pspec.type,
            str(pspec.default),
            '-' if pspec.min is None else str(pspec.min),
            '-' if pspec.max is None else str(pspec.max),
            '-' if pspec.step is None else str(pspec.step),
            pspec.description,
        )
    console.print(table)


# ---------------------------------------------------------------------------
# library subcommands
# ---------------------------------------------------------------------------


@library_app.command('list')
def library_list(
    kind: str = typer.Option(
        'all', '--kind', help='Filter by spec kind: all, indicator, or strategy.'
    ),
    role: str | None = typer.Option(
        None, '--role', help='Filter by indicator role or strategy archetype.'
    ),
    tag: str | None = typer.Option(None, '--tag', help='Filter by tag (case-insensitive).'),
    tf: str | None = typer.Option(
        None, '--tf', '--timeframe', help='Filter by supported timeframe (1m, 5m, 1h, 4h, 1d).'
    ),
    library_dir: Path | None = typer.Option(
        None, '--library-dir', help='Optional custom library directory.'
    ),
    json_output: bool = typer.Option(False, '--json', help='Emit machine-readable JSON.'),
) -> None:
    """List composable indicator and strategy specs from the library."""
    try:
        kind_key = kind.strip().lower()
        if kind_key not in {'all', 'indicator', 'strategy'}:
            raise QuantEvalError(
                f"Unsupported kind '{kind}'. Expected 'all', 'indicator', or 'strategy'."
            )
        role_filter = role.strip().lower() if role else None
        tag_filter = tag.strip().lower() if tag else None
        tf_filter = Timeframe.parse(tf).value if tf else None

        registry = _load_library_registry(library_dir)
        items: list[dict[str, Any]] = []

        if kind_key in {'all', 'indicator'}:
            for name in registry.list_indicators():
                spec = registry.get_indicator(name)
                item_role = _spec_role(spec)
                timeframes = _spec_timeframes(spec)
                if role_filter and (item_role or '').strip().lower() != role_filter:
                    continue
                if tag_filter and not any(t.strip().lower() == tag_filter for t in spec.tags):
                    continue
                if tf_filter and not _timeframe_matches(timeframes, tf_filter):
                    continue
                path = registry.get_indicator_path(name)
                items.append(
                    {
                        'name': spec.name,
                        'kind': spec.kind,
                        'role': item_role,
                        'timeframes': timeframes,
                        'outputs': list(spec.outputs.keys()),
                        'tags': list(spec.tags),
                        'description': spec.description,
                        'path': str(path) if path is not None else None,
                    }
                )

        if kind_key in {'all', 'strategy'}:
            for name in registry.list_strategies():
                spec = registry.get_strategy(name)
                item_role = _spec_role(spec)
                timeframes = _spec_timeframes(spec)
                if role_filter and (item_role or '').strip().lower() != role_filter:
                    continue
                if tag_filter and not any(t.strip().lower() == tag_filter for t in spec.tags):
                    continue
                if tf_filter and not _timeframe_matches(timeframes, tf_filter):
                    continue
                path = registry.get_strategy_path(name)
                items.append(
                    {
                        'name': spec.name,
                        'kind': spec.kind,
                        'role': item_role,
                        'timeframes': timeframes,
                        'symbols': list(spec.symbols),
                        'tags': list(spec.tags),
                        'description': spec.description,
                        'path': str(path) if path is not None else None,
                    }
                )

        if json_output:
            _emit_json({'count': len(items), 'items': items})
            return

        console = Console()
        if not items:
            console.print('No matching library specs found.')
            return
        table = Table(title=f'QuantEval Library ({len(items)} specs)')
        table.add_column('Name', no_wrap=True)
        for col in ('Kind', 'Role', 'TFs', 'Outputs / Symbols', 'Tags'):
            table.add_column(col)
        for item in items:
            members = item['outputs'] if item['kind'] == 'indicator' else item['symbols']
            table.add_row(
                str(item['name']),
                str(item['kind']),
                str(item['role'] or '-'),
                ', '.join(item['timeframes']) or '-',
                ', '.join(members) or '-',
                ', '.join(item['tags']) or '-',
            )
        console.print(table)
    except (QuantEvalError, ValidationError, ValueError, yaml.YAMLError) as exc:
        _fail(str(exc), json_output=json_output)


@library_app.command('show')
def library_show(
    name: str = typer.Argument(..., help='Indicator or strategy name in the library.'),
    library_dir: Path | None = typer.Option(
        None, '--library-dir', help='Optional custom library directory.'
    ),
    json_output: bool = typer.Option(False, '--json', help='Emit machine-readable JSON.'),
) -> None:
    """Inspect a library indicator or strategy spec with parameters, outputs, and snippets."""
    try:
        registry = _load_library_registry(library_dir)
        if registry.has_indicator(name):
            ind_spec = registry.get_indicator(name)
            path = registry.get_indicator_path(name)
            meta_outputs = ind_spec.metadata.get('outputs')
            output_descs = meta_outputs if isinstance(meta_outputs, dict) else {}
            outputs = {
                out_name: str(output_descs.get(out_name, '')) for out_name in ind_spec.outputs
            }
            raw_pair = ind_spec.metadata.get('pair_with')
            pair_with = [str(p) for p in raw_pair] if isinstance(raw_pair, list) else []
            raw_notes = ind_spec.metadata.get('notes')
            notes = str(raw_notes) if raw_notes is not None else ''
            yaml_snippet, python_snippet = _indicator_snippets(ind_spec)
            payload: dict[str, Any] = {
                'name': ind_spec.name,
                'kind': ind_spec.kind,
                'description': ind_spec.description,
                'overlay': ind_spec.overlay,
                'role': ind_spec.metadata.get('role'),
                'timeframes': _spec_timeframes(ind_spec),
                'params': {k: v.model_dump(mode='json') for k, v in ind_spec.params.items()},
                'outputs': outputs,
                'pair_with': pair_with,
                'notes': notes,
                'tags': list(ind_spec.tags),
                'path': str(path) if path is not None else None,
                'yaml_snippet': yaml_snippet,
                'python_snippet': python_snippet,
            }
            if json_output:
                _emit_json(payload)
                return

            console = Console()
            console.print(
                f'[bold]{ind_spec.name}[/bold] (indicator | role={payload["role"] or "-"} | '
                f'overlay={ind_spec.overlay})'
            )
            if ind_spec.description:
                console.print(ind_spec.description)
            if payload['timeframes']:
                console.print(f'Timeframes: {", ".join(payload["timeframes"])}')
            if payload['tags']:
                console.print(f'Tags: {", ".join(payload["tags"])}')
            if payload['path']:
                console.print(f'Path: {payload["path"]}')
            _render_params_table(console, ind_spec.params)
            otable = Table(title='Outputs')
            otable.add_column('Output')
            otable.add_column('Description')
            for out_name, out_desc in outputs.items():
                otable.add_row(out_name, out_desc)
            console.print(otable)
            if pair_with:
                console.print(f'Pair with roles: {", ".join(pair_with)}')
            if notes:
                console.print(f'Notes: {notes}')
            console.print('Python snippet:\n' + python_snippet)
            console.print('YAML snippet:\n' + yaml_snippet)
            return

        if registry.has_strategy(name):
            strat_spec = registry.get_strategy(name)
            path = registry.get_strategy_path(name)
            raw_uses = strat_spec.metadata.get('uses_indicators')
            uses_indicators = [str(u) for u in raw_uses] if isinstance(raw_uses, list) else []
            raw_roles = strat_spec.metadata.get('roles_combined')
            roles_combined = [str(r) for r in raw_roles] if isinstance(raw_roles, list) else []
            payload = {
                'name': strat_spec.name,
                'kind': strat_spec.kind,
                'description': strat_spec.description,
                'archetype': strat_spec.metadata.get('archetype'),
                'symbols': list(strat_spec.symbols),
                'timeframe': strat_spec.timeframe.value,
                'params': {k: v.model_dump(mode='json') for k, v in strat_spec.params.items()},
                'uses_indicators': uses_indicators,
                'roles_combined': roles_combined,
                'risk': strat_spec.risk.model_dump(mode='json'),
                'session': strat_spec.session.model_dump(mode='json'),
                'tags': list(strat_spec.tags),
                'path': str(path) if path is not None else None,
            }
            if json_output:
                _emit_json(payload)
                return

            console = Console()
            console.print(
                f'[bold]{strat_spec.name}[/bold] (strategy | '
                f'archetype={payload["archetype"] or "-"} | '
                f'tf={strat_spec.timeframe.value} | symbols={", ".join(strat_spec.symbols)})'
            )
            if strat_spec.description:
                console.print(strat_spec.description)
            if uses_indicators:
                console.print(f'Uses indicators: {", ".join(uses_indicators)}')
            if roles_combined:
                console.print(f'Roles combined: {", ".join(roles_combined)}')
            if payload['tags']:
                console.print(f'Tags: {", ".join(payload["tags"])}')
            if payload['path']:
                console.print(f'Path: {payload["path"]}')
            _render_params_table(console, strat_spec.params)
            return

        _fail(f"Library spec '{name}' not found", json_output=json_output)
    except (QuantEvalError, ValidationError, ValueError, yaml.YAMLError) as exc:
        _fail(str(exc), json_output=json_output)


# ---------------------------------------------------------------------------
# validate command
# ---------------------------------------------------------------------------


@app.command('validate')
def validate_spec(
    spec_path: Path = typer.Argument(..., help='Path to IndicatorSpec or StrategySpec YAML/JSON.'),
    json_output: bool = typer.Option(False, '--json', help='Emit machine-readable JSON.'),
) -> None:
    """Validate an IndicatorSpec or StrategySpec and report its schema hash, params, and MTFs."""
    try:
        spec = _load_any_spec(spec_path)
    except (QuantEvalError, ValidationError, ValueError) as exc:
        _fail(str(exc), json_output=json_output, extra={'valid': False, 'path': str(spec_path)})
        return

    if isinstance(spec, StrategySpec):
        payload: dict[str, Any] = {
            'valid': True,
            'kind': spec.kind,
            'name': spec.name,
            'path': str(spec_path),
            'schema_hash': spec.content_hash(),
            'timeframe': spec.timeframe.value,
            'symbols': list(spec.symbols),
            'params': spec.default_params(),
            'mtf_timeframes': [
                t.value for t in spec.referenced_timeframes(registry=DEFAULT_REGISTRY)
            ],
            'has_escape_hatch': spec.escape_hatch is not None,
        }
    else:
        payload = {
            'valid': True,
            'kind': spec.kind,
            'name': spec.name,
            'path': str(spec_path),
            'schema_hash': spec.content_hash(),
            'overlay': spec.overlay,
            'params': spec.default_params(),
            'outputs': list(spec.outputs.keys()),
            'mtf_timeframes': [],
            'has_escape_hatch': spec.escape_hatch is not None,
        }

    if json_output:
        _emit_json(payload)
        return

    Console().print(
        f'VALID {payload["kind"]}: {payload["name"]} '
        f'(hash={payload["schema_hash"]}, params={list(payload["params"])}, '
        f'mtf={payload["mtf_timeframes"]})'
    )


# ---------------------------------------------------------------------------
# backtest command
# ---------------------------------------------------------------------------


@app.command('backtest')
def backtest(
    spec_path: Path = typer.Argument(..., help='Path to StrategySpec YAML/JSON file.'),
    symbol: str | None = typer.Option(None, '--symbol', help='Ticker symbol (default from spec).'),
    tf: str | None = typer.Option(None, '--tf', '--timeframe', help='Override bar timeframe.'),
    backend: str = typer.Option('fast', '--backend', help='Execution backend: fast or pynecore.'),
    data: Path | None = typer.Option(None, '--data', help='Local OHLCV Parquet/CSV path.'),
    provider: str = typer.Option('yfinance', '--provider', help='Data provider (yfinance|alpaca).'),
    cache_dir: Path = typer.Option(Path('./data_cache'), '--cache-dir', help='Parquet cache dir.'),
    start: str | None = typer.Option(None, '--start', help='Start date/timestamp.'),
    end: str | None = typer.Option(None, '--end', help='End date/timestamp.'),
    refresh: bool = typer.Option(False, '--refresh/--no-refresh', help='Bypass local cache.'),
    initial_capital: float = typer.Option(100_000.0, '--initial-capital', help='Starting capital.'),
    cost_preset: str | None = typer.Option(
        None, '--cost-preset', help='Broker cost preset: schwab|fosun.'
    ),
    slippage_bps: float | None = typer.Option(
        None, '--slippage-bps', help='Override one-way entry/exit slippage in bps.'
    ),
    stop_slippage_mult: float | None = typer.Option(
        None, '--stop-slippage-mult', help='Override stop-order slippage multiplier.'
    ),
    commission_per_share: float | None = typer.Option(
        None, '--commission-per-share', help='Override per-share commission/fee ($).'
    ),
    min_commission: float | None = typer.Option(
        None, '--min-commission', help='Override minimum commission/fee per order ($).'
    ),
    options: bool = typer.Option(
        False, '--options/--no-options', help='Run Black-Scholes overlay.'
    ),
    option_delta: float = typer.Option(0.60, '--option-delta', help='Target option abs(delta).'),
    option_dte: int = typer.Option(14, '--option-dte', help='Target option DTE in calendar days.'),
    option_risk_pct: float = typer.Option(
        0.05, '--option-risk-pct', help='Max equity fraction risked per option trade.'
    ),
    option_spread_bps: float | None = typer.Option(
        None, '--option-spread-bps', help='Override option round-trip spread in bps.'
    ),
    option_min_half_spread: float | None = typer.Option(
        None, '--option-min-half-spread', help='Override option min half-spread ($/share).'
    ),
    option_commission: float | None = typer.Option(
        None, '--option-commission', help='Override option commission/fee ($/contract).'
    ),
    ledger: Path | None = typer.Option(None, '--ledger', help='Optional ledger dir to log run.'),
    json_output: bool = typer.Option(False, '--json', help='Emit machine-readable JSON.'),
) -> None:
    """Run a single strategy backtest on FastBacktestEngine or PyneCoreBackend."""
    try:
        spec = _load_strategy_spec(spec_path)
        costs = _resolve_costs(
            spec.costs,
            cost_preset=cost_preset,
            slippage_bps=slippage_bps,
            stop_slippage_mult=stop_slippage_mult,
            commission_per_share=commission_per_share,
            min_commission=min_commission,
        )
        sym = (symbol or (spec.symbols[0] if spec.symbols else 'QQQ')).strip().upper()
        timeframe = Timeframe.parse(tf) if tf is not None else spec.timeframe
        df = _load_bars(
            symbol=sym,
            timeframe=timeframe,
            data_path=data,
            provider=provider,
            cache_dir=cache_dir,
            start=start,
            end=end,
            rth_only=spec.session.rth_only,
            refresh=refresh,
        )
        engine = _make_engine(backend)
        exec_cfg = ExecutionConfig(
            initial_capital=initial_capital,
            costs=costs,
            session=spec.session,
            risk=spec.risk,
        )
        result = engine.run(spec, df, symbol=sym, timeframe=timeframe, execution=exec_cfg)

        opt_result: OptionOverlayResult | None = None
        if options:
            from quanteval.options import BlackScholesOptionOverlay

            opt_cfg = _resolve_option_config(
                cost_preset=cost_preset,
                option_delta=option_delta,
                option_dte=option_dte,
                option_risk_pct=option_risk_pct,
                option_spread_bps=option_spread_bps,
                option_min_half_spread=option_min_half_spread,
                option_commission=option_commission,
            )
            opt_result = BlackScholesOptionOverlay().simulate(result, config=opt_cfg)

        ledger_run_id: str | None = None
        if ledger is not None:
            from quanteval.rsi import ExperimentLedger, LedgerEntry

            exp_ledger = ExperimentLedger(ledger)
            entry = LedgerEntry(
                strategy_name=spec.name,
                spec_hash=spec.content_hash(),
                symbol=sym,
                timeframe=timeframe.value,
                stage='backtest',
                verdict='RECORDED',
                params=spec.default_params(),
                is_summary=result.summary.model_dump(mode='json'),
                option_summary=(
                    opt_result.option_summary.model_dump(mode='json')
                    if opt_result is not None
                    else None
                ),
                spec_yaml=spec.to_yaml(),
            )
            ledger_run_id = exp_ledger.record(entry).run_id

        payload = result.to_report_dict()
        if opt_result is not None:
            payload['option_overlay'] = opt_result.to_report_dict()
        if ledger_run_id is not None:
            payload['ledger_run_id'] = ledger_run_id

        if json_output:
            _emit_json(payload)
            return

        console = Console()
        s = result.summary
        table = Table(title=f'Backtest: {spec.name} ({sym} {timeframe.value} | {result.backend})')
        table.add_column('Metric')
        table.add_column('Value', justify='right')
        table.add_row('Total Return', f'{s.total_return * 100:+.2f}%')
        table.add_row('CAGR', f'{s.cagr * 100:+.2f}%')
        table.add_row('Sharpe Ratio', f'{s.sharpe_ratio:.2f}')
        table.add_row('Max Drawdown', f'{s.max_drawdown * 100:.2f}%')
        table.add_row('Profit Factor', f'{s.profit_factor:.2f}')
        table.add_row('Win Rate', f'{s.win_rate * 100:.1f}%')
        table.add_row('Trades', f'{s.num_trades} (L:{s.long_trades} / S:{s.short_trades})')
        if opt_result is not None:
            os_ = opt_result.option_summary
            table.add_row('Option Total Return', f'{os_.total_return * 100:+.2f}%')
            table.add_row('Option Sharpe', f'{os_.sharpe_ratio:.2f}')
            table.add_row('Option Trades', str(os_.num_trades))
        console.print(table)
    except (QuantEvalError, ValidationError, ValueError) as exc:
        _fail(str(exc), json_output=json_output)


# ---------------------------------------------------------------------------
# evaluate command
# ---------------------------------------------------------------------------


@app.command('evaluate')
def evaluate(
    spec_path: Path = typer.Argument(..., help='Path to StrategySpec YAML/JSON file.'),
    symbol: str | None = typer.Option(None, '--symbol', help='Primary symbol (default from spec).'),
    sibling: str | None = typer.Option(
        None, '--sibling', help='Sibling transfer symbol (e.g. SPY).'
    ),
    tf: str | None = typer.Option(None, '--tf', '--timeframe', help='Override bar timeframe.'),
    preset: str = typer.Option('intraday', '--preset', help='Gate preset: intraday|swing|strict.'),
    data: Path | None = typer.Option(None, '--data', help='Primary OHLCV Parquet/CSV path.'),
    sibling_data: Path | None = typer.Option(
        None, '--sibling-data', help='Sibling OHLCV Parquet/CSV path.'
    ),
    provider: str = typer.Option('yfinance', '--provider', help='Data provider (yfinance|alpaca).'),
    cache_dir: Path = typer.Option(Path('./data_cache'), '--cache-dir', help='Parquet cache dir.'),
    start: str | None = typer.Option(None, '--start', help='Start date/timestamp.'),
    end: str | None = typer.Option(None, '--end', help='End date/timestamp.'),
    refresh: bool = typer.Option(False, '--refresh/--no-refresh', help='Bypass local cache.'),
    cost_preset: str | None = typer.Option(
        None, '--cost-preset', help='Broker cost preset: schwab|fosun.'
    ),
    slippage_bps: float | None = typer.Option(
        None, '--slippage-bps', help='Override one-way entry/exit slippage in bps.'
    ),
    stop_slippage_mult: float | None = typer.Option(
        None, '--stop-slippage-mult', help='Override stop-order slippage multiplier.'
    ),
    commission_per_share: float | None = typer.Option(
        None, '--commission-per-share', help='Override per-share commission/fee ($).'
    ),
    min_commission: float | None = typer.Option(
        None, '--min-commission', help='Override minimum commission/fee per order ($).'
    ),
    parity: bool = typer.Option(
        False, '--parity/--no-parity', help='Verify Fast vs PyneCore parity in Stage 2.'
    ),
    options: bool = typer.Option(False, '--options/--no-options', help='Include option overlay.'),
    option_delta: float = typer.Option(0.60, '--option-delta', help='Target option abs(delta).'),
    option_dte: int = typer.Option(14, '--option-dte', help='Target option DTE in calendar days.'),
    option_risk_pct: float = typer.Option(
        0.05, '--option-risk-pct', help='Max equity fraction risked per option trade.'
    ),
    option_spread_bps: float | None = typer.Option(
        None, '--option-spread-bps', help='Override option round-trip spread in bps.'
    ),
    option_min_half_spread: float | None = typer.Option(
        None, '--option-min-half-spread', help='Override option min half-spread ($/share).'
    ),
    option_commission: float | None = typer.Option(
        None, '--option-commission', help='Override option commission/fee ($/contract).'
    ),
    unlock_holdout: bool = typer.Option(
        True, '--unlock-holdout/--no-holdout', help='Evaluate Stage 3 sealed holdout.'
    ),
    hypothesis: str = typer.Option(
        '', '--hypothesis', help='Research hypothesis logged to ledger.'
    ),
    parent_id: str | None = typer.Option(None, '--parent-id', help='Parent ledger run_id.'),
    ledger: Path = typer.Option(Path('runs/ledger'), '--ledger', help='Experiment ledger dir.'),
    json_output: bool = typer.Option(False, '--json', help='Emit machine-readable JSON.'),
) -> None:
    """Run the 3-stage anti-overfitting promotion gate pipeline and record to the ledger."""
    try:
        from quanteval.engine import FastBacktestEngine
        from quanteval.rsi import ExperimentLedger, GateConfig, PromotionPipeline

        spec = _load_strategy_spec(spec_path)
        resolved_costs = _resolve_costs(
            spec.costs,
            cost_preset=cost_preset,
            slippage_bps=slippage_bps,
            stop_slippage_mult=stop_slippage_mult,
            commission_per_share=commission_per_share,
            min_commission=min_commission,
        )
        if resolved_costs != spec.costs:
            spec = spec.model_copy(update={'costs': resolved_costs})
        sym = (symbol or (spec.symbols[0] if spec.symbols else 'QQQ')).strip().upper()
        timeframe = Timeframe.parse(tf) if tf is not None else spec.timeframe
        gate_cfg = GateConfig.preset(preset.strip().lower())  # type: ignore[arg-type]
        if parity:
            gate_cfg = gate_cfg.model_copy(update={'require_parity': True})

        primary_df = _load_bars(
            symbol=sym,
            timeframe=timeframe,
            data_path=data,
            provider=provider,
            cache_dir=cache_dir,
            start=start,
            end=end,
            rth_only=spec.session.rth_only,
            refresh=refresh,
        )

        sib_sym = (sibling or ('SPY' if sym != 'SPY' else 'QQQ')).strip().upper()
        sib_df: pd.DataFrame | None = None
        if sibling_data is not None:
            sib_df = _load_bars(
                symbol=sib_sym,
                timeframe=timeframe,
                data_path=sibling_data,
                provider=provider,
                cache_dir=cache_dir,
                start=start,
                end=end,
                rth_only=spec.session.rth_only,
                refresh=refresh,
            )
        elif data is None and sibling is not None and sib_sym != sym:
            sib_df = _load_bars(
                symbol=sib_sym,
                timeframe=timeframe,
                data_path=None,
                provider=provider,
                cache_dir=cache_dir,
                start=start,
                end=end,
                rth_only=spec.session.rth_only,
                refresh=refresh,
            )

        exp_ledger = ExperimentLedger(ledger)
        parity_verifier = None
        if parity or gate_cfg.require_parity:
            from quanteval.pine.parity import TradingViewParityChecker

            parity_verifier = TradingViewParityChecker()
        option_model = (
            _make_option_overlay(
                _resolve_option_config(
                    cost_preset=cost_preset,
                    option_delta=option_delta,
                    option_dte=option_dte,
                    option_risk_pct=option_risk_pct,
                    option_spread_bps=option_spread_bps,
                    option_min_half_spread=option_min_half_spread,
                    option_commission=option_commission,
                )
            )
            if options
            else None
        )

        pipeline = PromotionPipeline(
            FastBacktestEngine(),
            ledger=exp_ledger,
            parity_verifier=parity_verifier,
            option_model=option_model,
            config=gate_cfg,
        )
        report = pipeline.evaluate(
            spec,
            primary_df,
            symbol=sym,
            sibling_data=sib_df,
            sibling_symbol=sib_sym,
            timeframe=timeframe,
            hypothesis=hypothesis,
            parent_id=parent_id,
            unlock_holdout=unlock_holdout,
            include_options=options,
        )
        payload = report.model_dump(mode='json')
        if json_output:
            _emit_json(payload)
            return

        console = Console()
        console.print(
            f'Evaluation [{report.verdict}] {spec.name} ({sym} {timeframe.value}) '
            f'run_id={report.ledger_run_id}'
        )
        table = Table(title='Promotion Stages')
        table.add_column('Stage')
        table.add_column('Passed')
        table.add_column('Failures')
        for sr in report.stage_results:
            table.add_row(sr.stage, 'PASS' if sr.passed else 'FAIL', '; '.join(sr.failure_reasons))
        console.print(table)
    except (QuantEvalError, ValidationError, ValueError) as exc:
        _fail(str(exc), json_output=json_output)


# ---------------------------------------------------------------------------
# search command
# ---------------------------------------------------------------------------


@app.command('search')
def search(
    spec_path: Path = typer.Argument(..., help='Seed StrategySpec YAML/JSON file.'),
    mode: str = typer.Option('mutate', '--mode', help='Search mode: mutate, grid, or random.'),
    budget: int = typer.Option(12, '--budget', help='Maximum candidate evaluations.'),
    generations: int = typer.Option(2, '--generations', help='Generations for mutate mode.'),
    elite_k: int = typer.Option(3, '--elite-k', help='Elites retained per generation.'),
    metric: str = typer.Option('sharpe_ratio', '--metric', help='PerformanceSummary metric.'),
    symbol: str | None = typer.Option(None, '--symbol', help='Ticker symbol (default from spec).'),
    tf: str | None = typer.Option(None, '--tf', '--timeframe', help='Override bar timeframe.'),
    data: Path | None = typer.Option(None, '--data', help='Local OHLCV Parquet/CSV path.'),
    provider: str = typer.Option('yfinance', '--provider', help='Data provider (yfinance|alpaca).'),
    cache_dir: Path = typer.Option(Path('./data_cache'), '--cache-dir', help='Parquet cache dir.'),
    start: str | None = typer.Option(None, '--start', help='Start date/timestamp.'),
    end: str | None = typer.Option(None, '--end', help='End date/timestamp.'),
    refresh: bool = typer.Option(False, '--refresh/--no-refresh', help='Bypass local cache.'),
    cost_preset: str | None = typer.Option(
        None, '--cost-preset', help='Broker cost preset: schwab|fosun.'
    ),
    slippage_bps: float | None = typer.Option(
        None, '--slippage-bps', help='Override one-way entry/exit slippage in bps.'
    ),
    stop_slippage_mult: float | None = typer.Option(
        None, '--stop-slippage-mult', help='Override stop-order slippage multiplier.'
    ),
    commission_per_share: float | None = typer.Option(
        None, '--commission-per-share', help='Override per-share commission/fee ($).'
    ),
    min_commission: float | None = typer.Option(
        None, '--min-commission', help='Override minimum commission/fee per order ($).'
    ),
    ledger: Path = typer.Option(Path('runs/ledger'), '--ledger', help='Experiment ledger dir.'),
    out_best: Path | None = typer.Option(None, '--out-best', help='Write best spec YAML/JSON.'),
    seed: int = typer.Option(42, '--seed', help='Deterministic random seed.'),
    json_output: bool = typer.Option(False, '--json', help='Emit machine-readable JSON.'),
) -> None:
    """Run evolutionary AST mutation search or parameter grid/random search."""
    try:
        spec = _load_strategy_spec(spec_path)
        resolved_costs = _resolve_costs(
            spec.costs,
            cost_preset=cost_preset,
            slippage_bps=slippage_bps,
            stop_slippage_mult=stop_slippage_mult,
            commission_per_share=commission_per_share,
            min_commission=min_commission,
        )
        if resolved_costs != spec.costs:
            spec = spec.model_copy(update={'costs': resolved_costs})
        sym = (symbol or (spec.symbols[0] if spec.symbols else 'QQQ')).strip().upper()
        timeframe = Timeframe.parse(tf) if tf is not None else spec.timeframe
        df = _load_bars(
            symbol=sym,
            timeframe=timeframe,
            data_path=data,
            provider=provider,
            cache_dir=cache_dir,
            start=start,
            end=end,
            rth_only=spec.session.rth_only,
            refresh=refresh,
        )
        from quanteval.engine import FastBacktestEngine
        from quanteval.rsi import ExperimentLedger, SearchEngine

        exp_ledger = ExperimentLedger(ledger)
        search_engine = SearchEngine(FastBacktestEngine(), ledger=exp_ledger)

        search_mode = mode.strip().lower()
        if search_mode == 'mutate':
            candidates = search_engine.mutate_search(
                spec,
                df,
                budget=budget,
                generations=generations,
                elite_k=elite_k,
                metric=metric,
                symbol=sym,
                timeframe=timeframe,
                seed=seed,
            )
        elif search_mode in {'grid', 'random'}:
            candidates = search_engine.param_search(
                spec,
                df,
                mode=search_mode,  # type: ignore[arg-type]
                budget=budget,
                metric=metric,
                symbol=sym,
                timeframe=timeframe,
                seed=seed,
            )
        else:
            raise QuantEvalError(
                f"Unsupported search mode '{mode}'. Expected 'mutate', 'grid', or 'random'."
            )

        if out_best is not None and candidates:
            candidates[0].spec.save(out_best)

        serialized = [
            {
                'run_id': c.run_id,
                'strategy_name': c.spec.name,
                'spec_hash': c.spec.content_hash(),
                'score': c.score,
                'mutation_op': c.mutation_op,
                'description': c.description,
                'parent_hash': c.parent_hash,
                'params': c.params,
                'summary': c.summary.model_dump(mode='json'),
            }
            for c in candidates
        ]
        payload = {
            'mode': search_mode,
            'metric': metric,
            'symbol': sym,
            'timeframe': timeframe.value,
            'budget': budget,
            'seed': seed,
            'count': len(serialized),
            'out_best': str(out_best) if (out_best is not None and candidates) else None,
            'best': serialized[0] if serialized else None,
            'candidates': serialized,
        }
        if json_output:
            _emit_json(payload)
            return

        console = Console()
        table = Table(title=f'Search ({search_mode}) — Top Candidates by {metric}')
        table.add_column('Rank', justify='right')
        table.add_column('Run ID')
        table.add_column('Op')
        table.add_column(metric, justify='right')
        table.add_column('Trades', justify='right')
        table.add_column('Description')
        for idx, c in enumerate(candidates[:10], start=1):
            table.add_row(
                str(idx),
                str(c.run_id or ''),
                str(c.mutation_op or ''),
                f'{c.score:.4f}' if math.isfinite(c.score) else 'N/A',
                str(c.summary.num_trades),
                c.description,
            )
        console.print(table)
    except (QuantEvalError, ValidationError, ValueError) as exc:
        _fail(str(exc), json_output=json_output)


# ---------------------------------------------------------------------------
# pine subcommands
# ---------------------------------------------------------------------------


@pine_app.command('compile')
def pine_compile(
    spec_path: Path = typer.Argument(..., help='Path to IndicatorSpec or StrategySpec YAML/JSON.'),
    mode: str = typer.Option(
        'strategy', '--mode', help='Pine output mode for StrategySpec: strategy or indicator.'
    ),
    target: str = typer.Option('pine', '--target', help='Compilation target: pine or pyne.'),
    reference_price: float | None = typer.Option(
        None,
        '--reference-price',
        help='Optional underlying reference price ($) to convert slippage_bps to ticks.',
    ),
    out: Path | None = typer.Option(None, '--out', '-o', help='Optional output script path.'),
    validate: bool = typer.Option(
        True, '--validate/--no-validate', help='Validate generated script.'
    ),
    json_output: bool = typer.Option(False, '--json', help='Emit machine-readable JSON.'),
) -> None:
    """Compile an IndicatorSpec or StrategySpec to TradingView Pine Script v6 or @pyne Python."""
    try:
        spec = _load_any_spec(spec_path)
        target_key = target.strip().lower()
        if target_key == 'pine':
            from quanteval.pine.pine_compiler import PineV6Compiler

            compiler = PineV6Compiler()
            code = (
                compiler.compile_indicator(spec)
                if isinstance(spec, IndicatorSpec)
                else compiler.compile_strategy(spec, mode=mode, reference_price=reference_price)
            )
        elif target_key == 'pyne':
            from quanteval.pine.pyne_compiler import PyneCoreCompiler

            pyne_compiler = PyneCoreCompiler()
            code = (
                pyne_compiler.compile_indicator(spec)
                if isinstance(spec, IndicatorSpec)
                else pyne_compiler.compile_strategy(spec, mode='strategy')
            )
        else:
            raise QuantEvalError(f"Unsupported target '{target}'. Expected 'pine' or 'pyne'.")

        validation: PineValidationResult | None = None
        if validate:
            from quanteval.pine.validator import PineV6Validator, PineValidationResult

            if target_key == 'pine':
                validation = PineV6Validator.validate(code)
            else:
                errors: list[str] = []
                if '@pyne' not in code:
                    errors.append('Missing @pyne marker')
                try:
                    compile(code, '<pyne>', 'exec')
                except SyntaxError as exc:
                    errors.append(f'Python syntax error: {exc}')
                validation = PineValidationResult(valid=len(errors) == 0, errors=errors)

        if out is not None:
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(code, encoding='utf-8')

        payload = {
            'spec_name': spec.name,
            'kind': spec.kind,
            'target': target_key,
            'mode': mode if isinstance(spec, StrategySpec) else 'indicator',
            'out': str(out) if out is not None else None,
            'validation': validation.model_dump(mode='json') if validation is not None else None,
            'code': code,
        }

        if validation is not None and not validation.valid:
            if json_output:
                _emit_json(payload)
            else:
                typer.echo('Validation failed:\n' + '\n'.join(validation.errors), err=True)
            raise typer.Exit(code=1)

        if json_output:
            _emit_json(payload)
            return

        if out is not None:
            Console().print(f'Compiled {spec.name} ({target_key}) -> {out}')
        else:
            typer.echo(code, nl=False)
    except (QuantEvalError, ValidationError, ValueError) as exc:
        _fail(str(exc), json_output=json_output)


@pine_app.command('verify-parity')
def pine_verify_parity(
    spec_path: Path = typer.Argument(..., help='Path to StrategySpec YAML/JSON file.'),
    data: Path | None = typer.Option(None, '--data', help='Local OHLCV Parquet/CSV path.'),
    tv_trades: Path | None = typer.Option(
        None, '--tv-trades', help='TradingView Strategy Tester List of Trades CSV.'
    ),
    symbol: str | None = typer.Option(None, '--symbol', help='Ticker symbol (default from spec).'),
    tf: str | None = typer.Option(None, '--tf', '--timeframe', help='Override bar timeframe.'),
    provider: str = typer.Option('yfinance', '--provider', help='Data provider (yfinance|alpaca).'),
    cache_dir: Path = typer.Option(Path('./data_cache'), '--cache-dir', help='Parquet cache dir.'),
    start: str | None = typer.Option(None, '--start', help='Start date/timestamp.'),
    end: str | None = typer.Option(None, '--end', help='End date/timestamp.'),
    refresh: bool = typer.Option(False, '--refresh/--no-refresh', help='Bypass local cache.'),
    price_tol_bps: float = typer.Option(20.0, '--price-tol-bps', help='Max fill price diff (bps).'),
    timing_tol_bars: int = typer.Option(1, '--timing-tol-bars', help='Max bar timing offset.'),
    return_tol: float = typer.Option(0.05, '--return-tol', help='Max total return abs diff.'),
    json_output: bool = typer.Option(False, '--json', help='Emit machine-readable JSON.'),
) -> None:
    """Verify FastBacktestEngine parity against PyneCoreBackend or TradingView CSV export."""
    try:
        spec = _load_strategy_spec(spec_path)
        sym = (symbol or (spec.symbols[0] if spec.symbols else 'QQQ')).strip().upper()
        timeframe = Timeframe.parse(tf) if tf is not None else spec.timeframe
        df = _load_bars(
            symbol=sym,
            timeframe=timeframe,
            data_path=data,
            provider=provider,
            cache_dir=cache_dir,
            start=start,
            end=end,
            rth_only=spec.session.rth_only,
            refresh=refresh,
        )
        from quanteval.engine import FastBacktestEngine
        from quanteval.pine.parity import TradingViewParityChecker

        fast_result = FastBacktestEngine().run(spec, df, symbol=sym, timeframe=timeframe)
        checker = TradingViewParityChecker()
        if tv_trades is not None:
            report = checker.verify_against_tradingview_csv(
                fast_result,
                tv_trades,
                price_tol_bps=price_tol_bps,
                timing_tol_bars=timing_tol_bars,
                return_tol=return_tol,
            )
        else:
            report = checker.verify_against_pynecore(
                spec,
                df,
                fast_result,
                symbol=sym,
                timeframe=timeframe,
                price_tol_bps=price_tol_bps,
                timing_tol_bars=timing_tol_bars,
                return_tol=return_tol,
            )

        payload = report.model_dump(mode='json')
        if json_output:
            _emit_json(payload)
            return

        status = 'PASS' if report.passed else 'FAIL'
        Console().print(
            f'Parity [{status}] {report.reference_name} vs {report.candidate_name}: '
            f'matched={report.matched_trades}/{report.reference_trades}, '
            f'max_price_diff={report.max_price_diff_bps:.2f} bps, '
            f'return_diff={report.net_return_diff:.4f}'
        )
    except (QuantEvalError, ValidationError, ValueError) as exc:
        _fail(str(exc), json_output=json_output)


# ---------------------------------------------------------------------------
# ledger subcommands
# ---------------------------------------------------------------------------


@ledger_app.command('list')
def ledger_list(
    ledger: Path = typer.Option(Path('runs/ledger'), '--ledger', help='Experiment ledger dir.'),
    strategy: str | None = typer.Option(None, '--strategy', help='Filter by strategy_name.'),
    stage: str | None = typer.Option(None, '--stage', help='Filter by stage.'),
    verdict: str | None = typer.Option(None, '--verdict', help='Filter by verdict.'),
    symbol: str | None = typer.Option(None, '--symbol', help='Filter by symbol.'),
    tf: str | None = typer.Option(None, '--tf', '--timeframe', help='Filter by timeframe.'),
    limit: int = typer.Option(50, '--limit', help='Maximum entries to return.'),
    json_output: bool = typer.Option(False, '--json', help='Emit machine-readable JSON.'),
) -> None:
    """List recorded experiments from the RSI ledger."""
    try:
        from quanteval.rsi import ExperimentLedger

        exp_ledger = ExperimentLedger(ledger)
        entries = exp_ledger.list_entries(
            strategy_name=strategy,
            stage=stage,
            verdict=verdict,
            limit=limit,
            symbol=symbol.strip().upper() if symbol else None,
            timeframe=Timeframe.parse(tf) if tf else None,
        )
        items = [e.model_dump(mode='json') for e in entries]
        if json_output:
            _emit_json({'ledger': str(ledger), 'count': len(items), 'entries': items})
            return

        console = Console()
        table = Table(title=f'Experiment Ledger ({len(entries)} entries)')
        for col in ('Trial', 'Run ID', 'Strategy', 'Symbol', 'TF', 'Stage', 'Verdict'):
            table.add_column(col)
        for e in entries:
            table.add_row(
                str(e.trial_number),
                e.run_id,
                e.strategy_name,
                e.symbol,
                e.timeframe,
                e.stage,
                e.verdict,
            )
        console.print(table)
    except (QuantEvalError, ValueError) as exc:
        _fail(str(exc), json_output=json_output)


@ledger_app.command('show')
def ledger_show(
    run_id: str = typer.Argument(..., help='Ledger run_id to inspect.'),
    ledger: Path = typer.Option(Path('runs/ledger'), '--ledger', help='Experiment ledger dir.'),
    json_output: bool = typer.Option(False, '--json', help='Emit machine-readable JSON.'),
) -> None:
    """Show full details of a single ledger entry."""
    try:
        from quanteval.rsi import ExperimentLedger

        exp_ledger = ExperimentLedger(ledger)
        entry = exp_ledger.get(run_id)
        if entry is None:
            _fail(f"Run '{run_id}' not found in ledger {ledger}", json_output=json_output)
            return
        payload = entry.model_dump(mode='json')
        if json_output:
            _emit_json(payload)
            return
        Console().print_json(json.dumps(payload, default=str))
    except (QuantEvalError, ValueError) as exc:
        _fail(str(exc), json_output=json_output)


@ledger_app.command('lineage')
def ledger_lineage(
    run_id: str = typer.Argument(..., help='Ledger run_id to trace ancestry.'),
    ledger: Path = typer.Option(Path('runs/ledger'), '--ledger', help='Experiment ledger dir.'),
    json_output: bool = typer.Option(False, '--json', help='Emit machine-readable JSON.'),
) -> None:
    """Show parent-to-child ancestry chain for a ledger run."""
    try:
        from quanteval.rsi import ExperimentLedger

        exp_ledger = ExperimentLedger(ledger)
        chain = exp_ledger.lineage(run_id)
        if not chain:
            _fail(f"Run '{run_id}' not found in ledger {ledger}", json_output=json_output)
            return
        items = [e.model_dump(mode='json') for e in chain]
        if json_output:
            _emit_json({'run_id': run_id, 'depth': len(items), 'lineage': items})
            return
        console = Console()
        for idx, e in enumerate(chain):
            prefix = '  ' * idx + ('-> ' if idx > 0 else '')
            console.print(
                f'{prefix}{e.run_id} ({e.strategy_name} | {e.stage} | {e.verdict} | '
                f'op={e.mutation_op})'
            )
    except (QuantEvalError, ValueError) as exc:
        _fail(str(exc), json_output=json_output)


@ledger_app.command('leaderboard')
def ledger_leaderboard(
    ledger: Path = typer.Option(Path('runs/ledger'), '--ledger', help='Experiment ledger dir.'),
    metric: str = typer.Option('sharpe_ratio', '--metric', help='Ranking metric.'),
    stage: str | None = typer.Option(None, '--stage', help='Optional stage filter.'),
    limit: int = typer.Option(20, '--limit', help='Maximum entries.'),
    json_output: bool = typer.Option(False, '--json', help='Emit machine-readable JSON.'),
) -> None:
    """Display top ledger runs ranked by a performance metric."""
    try:
        from quanteval.rsi import ExperimentLedger

        exp_ledger = ExperimentLedger(ledger)
        entries = exp_ledger.leaderboard(metric=metric, stage=stage, limit=limit)
        items = [e.model_dump(mode='json') for e in entries]
        if json_output:
            _emit_json({'metric': metric, 'stage': stage, 'count': len(items), 'entries': items})
            return

        console = Console()
        table = Table(title=f'Leaderboard by {metric}')
        for col in ('Rank', 'Run ID', 'Strategy', 'Stage', 'Verdict'):
            table.add_column(col)
        for rank, e in enumerate(entries, start=1):
            table.add_row(str(rank), e.run_id, e.strategy_name, e.stage, e.verdict)
        console.print(table)
    except (QuantEvalError, ValueError) as exc:
        _fail(str(exc), json_output=json_output)


@ledger_app.command('diagnose')
def ledger_diagnose(
    run_id: str = typer.Argument(..., help='Ledger run_id to diagnose.'),
    ledger: Path = typer.Option(Path('runs/ledger'), '--ledger', help='Experiment ledger dir.'),
    json_output: bool = typer.Option(False, '--json', help='Emit machine-readable JSON.'),
) -> None:
    """Return structured failure diagnostics and suggested next mutations for a run."""
    try:
        from quanteval.rsi import ExperimentLedger

        exp_ledger = ExperimentLedger(ledger)
        diag = exp_ledger.diagnose(run_id)
        if json_output:
            _emit_json(diag)
            return

        console = Console()
        console.print(
            f'Diagnosis for {diag["run_id"]} ({diag["strategy_name"]}): '
            f'stage={diag["stage"]} verdict={diag["verdict"]}'
        )
        if diag['failure_reasons']:
            console.print('Failures:')
            for r in diag['failure_reasons']:
                console.print(f'  - {r}')
        if diag['suggested_mutations']:
            console.print(f'Suggested mutations: {", ".join(diag["suggested_mutations"])}')
        if diag['recommendations']:
            console.print('Recommendations:')
            for rec in diag['recommendations']:
                console.print(f'  - {rec}')
    except (QuantEvalError, ValueError) as exc:
        _fail(str(exc), json_output=json_output)


# ---------------------------------------------------------------------------
# report command
# ---------------------------------------------------------------------------


@app.command('report')
def report(
    spec_path: Path = typer.Argument(..., help='Path to StrategySpec YAML/JSON file.'),
    out: Path = typer.Option(..., '--out', '-o', help='Output HTML tearsheet path.'),
    data: Path | None = typer.Option(None, '--data', help='Local OHLCV Parquet/CSV path.'),
    symbol: str | None = typer.Option(None, '--symbol', help='Ticker symbol (default from spec).'),
    tf: str | None = typer.Option(None, '--tf', '--timeframe', help='Override bar timeframe.'),
    backend: str = typer.Option('fast', '--backend', help='Execution backend: fast or pynecore.'),
    provider: str = typer.Option('yfinance', '--provider', help='Data provider (yfinance|alpaca).'),
    cache_dir: Path = typer.Option(Path('./data_cache'), '--cache-dir', help='Parquet cache dir.'),
    start: str | None = typer.Option(None, '--start', help='Start date/timestamp.'),
    end: str | None = typer.Option(None, '--end', help='End date/timestamp.'),
    refresh: bool = typer.Option(False, '--refresh/--no-refresh', help='Bypass local cache.'),
    cost_preset: str | None = typer.Option(
        None, '--cost-preset', help='Broker cost preset: schwab|fosun.'
    ),
    slippage_bps: float | None = typer.Option(
        None, '--slippage-bps', help='Override one-way entry/exit slippage in bps.'
    ),
    stop_slippage_mult: float | None = typer.Option(
        None, '--stop-slippage-mult', help='Override stop-order slippage multiplier.'
    ),
    commission_per_share: float | None = typer.Option(
        None, '--commission-per-share', help='Override per-share commission/fee ($).'
    ),
    min_commission: float | None = typer.Option(
        None, '--min-commission', help='Override minimum commission/fee per order ($).'
    ),
    options: bool = typer.Option(False, '--options/--no-options', help='Include option overlay.'),
    option_delta: float = typer.Option(0.60, '--option-delta', help='Target option abs(delta).'),
    option_dte: int = typer.Option(14, '--option-dte', help='Target option DTE in calendar days.'),
    option_risk_pct: float = typer.Option(
        0.05, '--option-risk-pct', help='Max equity fraction risked per option trade.'
    ),
    option_spread_bps: float | None = typer.Option(
        None, '--option-spread-bps', help='Override option round-trip spread in bps.'
    ),
    option_min_half_spread: float | None = typer.Option(
        None, '--option-min-half-spread', help='Override option min half-spread ($/share).'
    ),
    option_commission: float | None = typer.Option(
        None, '--option-commission', help='Override option commission/fee ($/contract).'
    ),
    title: str | None = typer.Option(None, '--title', help='Custom HTML report title.'),
    json_output: bool = typer.Option(False, '--json', help='Emit machine-readable JSON.'),
) -> None:
    """Run a backtest and save a self-contained HTML tearsheet report."""
    try:
        spec = _load_strategy_spec(spec_path)
        costs = _resolve_costs(
            spec.costs,
            cost_preset=cost_preset,
            slippage_bps=slippage_bps,
            stop_slippage_mult=stop_slippage_mult,
            commission_per_share=commission_per_share,
            min_commission=min_commission,
        )
        sym = (symbol or (spec.symbols[0] if spec.symbols else 'QQQ')).strip().upper()
        timeframe = Timeframe.parse(tf) if tf is not None else spec.timeframe
        df = _load_bars(
            symbol=sym,
            timeframe=timeframe,
            data_path=data,
            provider=provider,
            cache_dir=cache_dir,
            start=start,
            end=end,
            rth_only=spec.session.rth_only,
            refresh=refresh,
        )
        engine = _make_engine(backend)
        exec_cfg = ExecutionConfig(
            costs=costs,
            session=spec.session,
            risk=spec.risk,
        )
        result = engine.run(spec, df, symbol=sym, timeframe=timeframe, execution=exec_cfg)

        opt_result: OptionOverlayResult | None = None
        if options:
            from quanteval.options import BlackScholesOptionOverlay

            opt_cfg = _resolve_option_config(
                cost_preset=cost_preset,
                option_delta=option_delta,
                option_dte=option_dte,
                option_risk_pct=option_risk_pct,
                option_spread_bps=option_spread_bps,
                option_min_half_spread=option_min_half_spread,
                option_commission=option_commission,
            )
            opt_result = BlackScholesOptionOverlay().simulate(result, config=opt_cfg)

        from quanteval.reporting import save_html_report

        saved = save_html_report(result, out, option_result=opt_result, title=title)
        payload: dict[str, Any] = {
            'output_path': str(saved),
            **result.to_report_dict(),
        }
        if opt_result is not None:
            payload['option_overlay'] = opt_result.to_report_dict()

        if json_output:
            _emit_json(payload)
            return
        Console().print(f'Saved HTML report for {spec.name} ({sym} {timeframe.value}) to {saved}')
    except (QuantEvalError, ValidationError, ValueError) as exc:
        _fail(str(exc), json_output=json_output)


def main() -> None:
    """CLI entry point registered in pyproject.toml."""
    app()
