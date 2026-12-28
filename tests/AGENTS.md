# tests/AGENTS.md

Guide for maintaining and extending the **QuantEval v2.0** Pytest suite.

## Suite Layout

| File | Coverage Scope |
|---|---|
| `tests/conftest.py` | Shared deterministic US RTH OHLCV generator (`make_us_rth_bars`) and fixtures (`qqq_5m_bars`, `spy_5m_bars`, `qqq_1m_bars`, `qqq_1d_bars`, `sample_ema_cross_strategy`). |
| `tests/test_dsl.py` | `Timeframe` parsing/properties, `validate_ohlcv_frame`, `StrategySpec` & `IndicatorSpec` YAML/JSON roundtrip, param coercion, MTF/reference validation, `ComponentRegistry`, `EscapeHatchSpec`, `export_json_schemas`. |
| `tests/test_data.py` | US RTH filtering, `09:30` ET anchored resampling (`1m -> 5m/1h/4h/1d`, DST & ETH separation, coarser-to-finer rejection), TradingView CSV & Parquet import, `ParquetBarStore`, mocked `AlpacaProvider` pagination & errors, mocked `YFinanceProvider` + intraday warnings, `DataCatalog`. |
| `tests/test_indicators.py` | Exact Pine v6 formulas across all 38 `ta.*` primitives (SMA-seeded EMA, Wilder RMA, RSI, MACD non-doubled hist, `ddof=0` stdev/bbands, ATR, Supertrend, ADX, daily-reset US/Eastern VWAP, rolling/signal ops), `DSLEvaluator`, and causal zero-lookahead MTF perturbation invariance. |
| `tests/test_engine.py` | `FastBacktestEngine` (`BacktestEngine` protocol), next-bar-open vs same-bar-close fills, intrabar SL/TP/trailing stops (fixed `%` & ATR), gap-through fills, conservative/optimistic tie-breaking, Long/Short reversals & `allow_short`, RTH entry window & EOD flatten, commission/slippage accounting, timeframe-aware `PerformanceSummary`. |
| `tests/test_options.py` | Put-call parity, `bs_price` / `bs_greeks` boundary intrinsic & finite-difference checks, `solve_strike_for_delta`, timeframe-aware `estimate_realized_vol`, `BlackScholesOptionOverlay` theta decay, call/put directional payoffs, `'realized_vol'`/`'vix_series'`/`'fixed'` IV modes, spread/commission accounting, `max_risk_pct` sizing & bounded max loss, 0DTE intraday, empty-trades edge case. |
| `tests/test_pine_and_pynecore.py` | `PineV6Compiler` (`strategy`, `indicator` + webhook JSON alerts, `IndicatorSpec`, embedded helpers, escape hatches), `PineV6Validator`, real unmocked `PyneCoreBackend` execution (declarative 5m MTF, daily + stops, embedded helpers, `@pyne` escape hatch via `pyne_code` & `pyne_path`), `TradingViewParityChecker` (`PyneCore` & TradingView CSV export). |
| `tests/test_rsi.py` | Protocol conformance & zero forbidden imports in `rsi/`, PSR/DSR monotonicity, `parameter_stability_score`, `purged_walk_forward_splits` zero-overlap & embargo verification, `ExperimentLedger` JSONL + SQLite rebuild + lineage + diagnose, 3-stage `PromotionPipeline` promotion/rejection/holdout-isolation, all 6 AST mutators, `SearchEngine` (`param_search` & `mutate_search`). |
| `tests/test_cli_and_e2e.py` | End-to-end validation of every YAML file in `library/` (load -> Pine v6 compile & validate -> `@pyne` compile -> `FastBacktestEngine` -> `BlackScholesOptionOverlay` -> `PyneCoreBackend` parity), HTML tearsheet generation, and Typer CLI subcommands via `CliRunner` on local temp files. |

## Shared Fixtures (`tests/conftest.py`)

Prefer reusing the deterministic `America/New_York` RTH fixtures from `conftest.py` instead of hand-rolling ad-hoc DataFrames:

- `make_us_rth_bars(days, timeframe, start_date, start_price, seed, drift, volatility)`: Generates canonical `America/New_York` RTH bars (`09:30–16:00` ET) with proper `1h`/`4h`/`1d` `09:30`-anchored timestamps and lowercase OHLCV columns.
- `qqq_5m_bars`: 20 trading days of 5m RTH bars starting at `$510.0` (`seed=42`).
- `spy_5m_bars`: 20 trading days of 5m RTH bars starting at `$590.0` (`seed=43`).
- `qqq_1m_bars`: 3 trading days of 1m RTH bars starting at `$510.0` (`seed=7`).
- `qqq_1d_bars`: 260 trading days of 1d bars starting at `$420.0` (`seed=99`).
- `sample_ema_cross_strategy`: Ready-to-run 5m EMA crossover `StrategySpec` with causal 1h MTF trend filter, Long+Short signals, SL/TP, and EOD flatten.

## Running Tests

```bash
# Run the full suite
pytest

# Run a single module cleanly without touching cache files
pytest -p no:cacheprovider tests/test_pine_and_pynecore.py

# Lint and format check tests alongside source
ruff check tests/
ruff format --check tests/
```

## Testing Conventions & Policies

1. **Zero live network calls**: NEVER hit Yahoo Finance, Alpaca, or any external HTTP endpoint in tests. Always mock `yfinance.Ticker.history` and `urllib.request.urlopen` (see `tests/test_data.py`), and pass local Parquet/CSV files via `tmp_path` in CLI/E2E tests.
2. **Real unmocked `pynesys-pynecore` for parity tests**: In `tests/test_pine_and_pynecore.py` and `tests/test_cli_and_e2e.py`, ALWAYS execute the actual installed `pynesys-pynecore` `ScriptRunner` via `PyneCoreBackend`. Do not mock `pynecore`—the entire purpose of these tests is verifying real `@pyne` compilation, `OHLCVWriter`/`SymInfo` security feeds, and trade parity.
3. **Filesystem isolation**: Write all caches, ledgers, compiled `.pine` files, CSVs, and HTML reports inside Pytest's `tmp_path`. Never pollute `data_cache/`, `runs/`, or `library/`.
4. **Concise & focused**: Keep tests deterministic (fixed seeds), minimal, and comment-free unless clarifying a subtle financial invariant. Always test error paths (`DataError`, `DSLError`, `CompilationError`, `ExecutionError`, `GateError`).
5. **Do not alter existing tests casually**: Do not modify unrelated passing test files unless explicitly asked or repairing a verified breaking contract change.
