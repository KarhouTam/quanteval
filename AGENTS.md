# AGENTS.md

Authoritative guide for coding agents working in the **QuantEval v2.0** repository.

## Project Overview

QuantEval (`quanteval`) is a Python 3.11+ toolkit for US equities and options (`QQQ`, `SPY`, and liquid US tickers) quantitative strategy research, Recursive Self-Improvement (RSI), synthetic option overlays, and deterministic TradingView Pine Script v6 compilation/verification.

## Repository Layout

- `src/quanteval/`: Main package (`src/` layout).
  - `__init__.py`: Stable minimal public API surface (`__version__ = '2.0.0'`, core types, engines, compilers, option overlay, RSI harness, report helper).
  - `types.py`: Core domain models (`Timeframe`, `Side`, `ExitReason`, `CostConfig`, `SessionConfig`, `RiskConfig`, `ExecutionConfig`, `Trade`, `PerformanceSummary`, `BacktestResult`, `OptionOverlayConfig`, `OptionTrade`, `OptionOverlayResult`, `ParityDiff`, `ParityReport`, `validate_ohlcv_frame`).
  - `contracts.py`: Runtime-checkable Protocols (`MarketDataProvider`, `BacktestEngine`, `OptionModel`, `ParityVerifier`, `ScriptCompiler`).
  - `exceptions.py`: Typed exceptions (`QuantEvalError`, `DataError`, `DSLError`, `CompilationError`, `ExecutionError`, `ParityError`, `OptionPricingError`, `GateError`).
  - `data/`: `resampler.py` (`filter_rth`, `resample_bars`, `infer_timeframe`), `providers.py` (`YFinanceProvider`, `AlpacaProvider`, `LocalFileProvider`, `load_ohlcv_file`), `store.py` (`ParquetBarStore`), `catalog.py` (`DataCatalog`).
  - `dsl/`: `expr.py` (typed `Expr` AST), `spec.py` (`ParamSpec`, `EscapeHatchSpec`, `IndicatorSpec`, `StrategySpec`), `builder.py` (fluent `ta`, `mtf`, `param`, `ref`, series helpers), `registry.py` (`ComponentRegistry`, `DEFAULT_REGISTRY`), `schema.py` (`export_json_schemas`).
  - `indicators/`: `primitives.py` (38 Pine v6-exact vectorized primitives, `BUILTIN_INDICATORS`, `call_builtin_indicator`), `evaluator.py` (`DSLEvaluator`, `StrategyEvaluation`).
  - `engine/`: `fast_engine.py` (`FastBacktestEngine`), `metrics.py` (`compute_performance_summary`).
  - `pine/`: `pine_compiler.py` (`PineV6Compiler`), `pyne_compiler.py` (`PyneCoreCompiler`), `pyne_backend.py` (`PyneCoreBackend`), `validator.py` (`PineV6Validator`, `PineValidationResult`), `parity.py` (`TradingViewParityChecker`).
  - `options/`: `black_scholes.py` (`OptionGreeks`, `bs_price`, `bs_greeks`, `solve_strike_for_delta`, `estimate_realized_vol`), `overlay.py` (`BaseOptionModel`, `BlackScholesOptionOverlay`).
  - `rsi/`: `statistics.py` (`probabilistic_sharpe_ratio`, `deflated_sharpe_ratio`, `parameter_stability_score`, `purged_walk_forward_splits`), `ledger.py` (`LedgerEntry`, `ExperimentLedger`), `gates.py` (`GateConfig`, `StageResult`, `EvaluationReport`, `PromotionPipeline`), `search.py` (`MUTATION_OPS`, `mutate_spec`, `SearchEngine`).
  - `reporting/`: `html.py` (`generate_html_report`, `save_html_report`).
  - `cli/`: `app.py` (Typer CLI `app` / `main()`).
- `library/`: Schema-valid starter YAML specs (`library/indicators/*.yaml`, `library/strategies/*.yaml`).
- `tests/`: Pytest suite; see [tests/AGENTS.md](tests/AGENTS.md).
- `docs/`: `ARCHITECTURE.md`, `DSL_AND_PINE_PARITY.md`, `AGENT_RSI_WORKFLOW.md`.
- `.github/workflows/`: `ci.yml` (automated CI) and `release.yml` (manual-only PyPI release).
- `data_cache/` and `runs/`: Git-ignored local Parquet bar cache and experiment ledger artifacts.

## Development Commands

```bash
# Install package in editable mode with dev dependencies
python -m pip install -e ".[dev]"

# Lint and format check (Ruff)
ruff check .
ruff format --check .

# Run all pre-commit hooks (matches CI pre-commit job)
pre-commit run --all-files

# Run full unit & e2e test suite
pytest

# Build and validate distribution artifacts
python -m build
twine check dist/*
```

## Critical Architectural Invariants

1. **No look-ahead bias & causal MTF**:
   - Close-of-bar signals fill at the **next bar's open** by default (`ExecutionConfig.process_orders_on_close = False`). Never shift signals manually inside DSL expressions to simulate next-bar fills.
   - `MTFExpr` strictly requires `timeframe.minutes > base_timeframe.minutes`. `DSLEvaluator` projects completed HTF bars onto LTF bars strictly causally via `np.searchsorted(htf_ns, ltf_ns, side='left') - 1` (an HTF bar is invisible until after it closes).
   - `PineV6Compiler` emits `request.security(syminfo.tickerid, tf, expr[1], barmerge.gaps_off, barmerge.lookahead_on)` and `PineV6Validator` rejects any `barmerge.lookahead_on` lacking `[n>=1]` historical indexing. `PyneCoreCompiler` emits `barmerge.lookahead_off` (PyneCore's causal closed-bar mode).

2. **Canonical OHLCV & `America/New_York` `09:30`-anchored bar bucketing**:
   - `validate_ohlcv_frame` enforces a sorted, deduplicated `America/New_York` timezone-aware `DatetimeIndex` named `'timestamp'` and lowercase float columns `('open', 'high', 'low', 'close', 'volume')`.
   - Intraday resampling (`src/quanteval/data/resampler.py`, `src/quanteval/indicators/evaluator.py`, `src/quanteval/pine/pyne_backend.py`) anchors US equity bars to `09:30` ET wall-clock time across DST:
     - `5m`: `09:30, 09:35, ..., 15:55` (78 bars/day)
     - `1h`: `09:30, 10:30, 11:30, 12:30, 13:30, 14:30, 15:30` (7 bars/day)
     - `4h`: `09:30` (09:30–13:30) and `13:30` (13:30–16:00) (2 bars/day)
     - `1d`: anchored at `09:30` ET (1 bar/day)
   - Never resample from a coarser interval to a finer one (must raise `DataError`).

3. **Pine Script v6 math exactness**:
   - `ema` seeds on the SMA of the first `length` valid bars, then applies `alpha = 2 / (length + 1)`.
   - `rma` seeds on the SMA of the first `length` valid bars, then applies Wilder smoothing `alpha = 1 / length` (used by `rsi`, `atr`, `adx`).
   - `stdev`, `bbands`, and `zscore` use population standard deviation (`ddof=0`), NOT `ddof=1`.
   - `macd` histogram is `macd - signal`, NOT `2 * (macd - signal)`.
   - `supertrend` `direction` is `-1` (bullish) and `+1` (bearish).
   - `vwap` resets daily on `America/New_York` trading dates.

4. **Dual-Backend Hybrid parity & PyneCore runtime specifics**:
   - Both `FastBacktestEngine` (`name='fast'`) and `PyneCoreBackend` (`name='pynecore'`) implement `BacktestEngine`.
   - **Critical `margin_long=0, margin_short=0` invariant**: Both `PineV6Compiler` and `PyneCoreCompiler` emit `margin_long=0, margin_short=0` with `default_qty_type=strategy.percent_of_equity`. Removing this causes PyneCore/TradingView to reject market orders whenever 100% equity is sized at bar `t` close and bar `t+1` opens higher.
   - `pynesys-pynecore` `OHLCV` timestamps are **Unix milliseconds**, and `OHLCVWriter` v2 requires period `'1D'` (not bare `'D'`) for daily security feeds.
   - Short-circuit safety in `PyneCoreCompiler`: `and` / `or` / ternary branches hoist operands so stateful `ta.*` calls execute on every bar.

5. **Protocol boundaries & zero forbidden cross-imports**:
   - `src/quanteval/rsi/` must NEVER import from `engine/`, `options/`, or `pine/`; it depends solely on `contracts.py` Protocols (`BacktestEngine`, `OptionModel`, `ParityVerifier`).
   - `src/quanteval/options/` and `src/quanteval/pine/` must NEVER import from `engine/`.

6. **3-stage purged holdout discipline**:
   - `PromotionPipeline` slices off the final `holdout_fraction` (default `0.20`) chronologically *before* Stage 1 dev screening or Stage 2 purged walk-forward splits (which enforce exact `embargo_bars` gaps and zero train/test overlap).
   - `ExperimentLedger` persists append-only `ledger.jsonl` synced with `ledger.sqlite`, tracks total trials for Bailey & Lopez de Prado Deflated Sharpe (`n_trials = ledger.trial_count() + 1`), and logs sealed holdout accesses (`holdout_access_count`). Never bypass or mutate `ledger.jsonl` retroactively.

7. **CI & manual-only PyPI release workflow**:
   - `.github/workflows/ci.yml` runs `pre-commit run --all-files`, then across Python 3.11–3.13 runs `ruff check .`, `ruff format --check .`, `pytest`, and (on 3.13) `python -m build` + `twine check dist/*`.
   - `.github/workflows/release.yml` is **manual-only** (`on: workflow_dispatch` with `dry_run` defaulting to `"true"` for TestPyPI; set `"false"` for PyPI). It asserts `pyproject.toml` `project.version == quanteval.__version__` and runs full Ruff + `pytest` before uploading. Keep both version strings synchronized when bumping versions.

## Code Style & Conventions

- **Formatting & linting**: Ruff configured in `pyproject.toml` (`target-version = "py311"`, `line-length = 100`, single quotes, space indentation, lint rules `E9`, `F`, `I`). Run `ruff check .` and `ruff format --check .` before finishing any Python edit.
- **Pydantic v2 models**: Use `model_config = ConfigDict(extra='forbid')` on domain, spec, and gate models so invalid agent/YAML fields fail fast.
- **Language & docs**: Pure English code, docstrings, comments, and documentation. Keep docs aligned with real code symbols and CLI flags.
- **CLI outputs**: Keep `--json` stdout strictly valid JSON (no Rich ANSI formatting or extra prints on stdout when `--json` is set).
- **Testing**: Follow [tests/AGENTS.md](tests/AGENTS.md). Never make live network calls in tests; never mock `pynesys-pynecore` in parity tests; do not modify unrelated existing tests unless fixing breakage.
