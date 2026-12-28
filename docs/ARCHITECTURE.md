# QuantEval v2.0 Architecture

QuantEval v2.0 is a modular Python 3.11+ quantitative research and Recursive Self-Improvement (RSI) toolkit built for US equities and options (`QQQ`, `SPY`, and liquid US tickers) across canonical US Regular Trading Hours (RTH) timeframes (`1m`, `5m`, `1h`, `4h`, `1d`).

Every subsystem communicates through lightweight Pydantic v2 domain types (`src/quanteval/types.py`) and runtime-checkable Protocols (`src/quanteval/contracts.py`), keeping data ingestion, strategy execution, Pine Script compilation, option payoff simulation, and anti-overfitting research gates cleanly decoupled.

## System Overview

The diagram below shows how market data and typed DSL specs flow through the dual-backend execution core, optional option and parity overlays, and the 3-stage RSI promotion harness.

```mermaid
flowchart LR
    subgraph inputs["Data & DSL Specs"]
        data["DataCatalog<br/>yfinance / Alpaca / Local CSV"]
        dsl["DSL & Library<br/>StrategySpec / IndicatorSpec"]
    end

    subgraph execution["Dual-Backend Hybrid"]
        fast["FastBacktestEngine<br/>DSLEvaluator + 38 ta.*"]
        pyne["PyneCoreBackend<br/>pynesys-pynecore @pyne"]
        pine["PineV6Compiler<br/>Strategy & Alert v6"]
    end

    subgraph overlays["Overlays & RSI Harness"]
        options["BlackScholesOptionOverlay<br/>OptionModel"]
        parity["TradingViewParityChecker<br/>ParityVerifier"]
        rsi["RSI Harness<br/>PromotionPipeline & SearchEngine"]
        ledger["ExperimentLedger<br/>JSONL + SQLite"]
    end

    subgraph interfaces["Interfaces"]
        cli["Typer CLI<br/>quanteval --json"]
        report["HTML Tearsheet<br/>SVG Equity & Trades"]
    end

    data -->|"US RTH OHLCV"| fast
    data -->|"US RTH OHLCV"| pyne
    dsl -->|"AST & params"| fast
    dsl -->|"compile @pyne"| pyne
    dsl -->|"compile Pine v6"| pine
    fast -->|"BacktestResult"| options
    fast -->|"candidate trades"| parity
    pyne -->|"reference trades"| parity
    fast -->|"BacktestEngine"| rsi
    options -->|"OptionModel"| rsi
    parity -->|"ParityVerifier"| rsi
    rsi -->|"trials & lineage"| ledger
    rsi -->|"EvaluationReport"| cli
    fast -->|"BacktestResult"| report
    pine -->|"verified .pine"| cli

    classDef core fill:#dbeafe,stroke:#1d4ed8,color:#1e3a8a
    classDef verify fill:#fef3c7,stroke:#b45309,color:#78350f
    classDef gate fill:#dcfce7,stroke:#15803d,color:#14532d

    class fast,dsl core
    class pyne,pine,parity verify
    class rsi,ledger,options gate
```

Market data and declarative specs enter on the left, branch into fast vectorized evaluation and bit-exact Pine/PyneCore verification in the center, and converge through `contracts.py` Protocols into option overlays, anti-overfitting RSI gates, and JSON/HTML outputs.

## Subsystem Map

| Package / Module | Responsibility | Key Public Symbols |
|---|---|---|
| `quanteval.types` | Domain schemas, timeframes, execution/risk/session/cost configs, canonical OHLCV validator | `Timeframe`, `Side`, `ExitReason`, `CostConfig`, `SessionConfig`, `RiskConfig`, `ExecutionConfig`, `Trade`, `PerformanceSummary`, `BacktestResult`, `OptionOverlayConfig`, `OptionOverlayResult`, `ParityReport`, `validate_ohlcv_frame` |
| `quanteval.contracts` | Runtime-checkable `Protocol` boundaries decoupling all subsystems | `MarketDataProvider`, `BacktestEngine`, `OptionModel`, `ParityVerifier`, `ScriptCompiler` |
| `quanteval.exceptions` | Typed exception hierarchy rooted at `QuantEvalError` | `DataError`, `DSLError`, `CompilationError`, `ExecutionError`, `ParityError`, `OptionPricingError`, `GateError` |
| `quanteval.data` | US equity bar fetching, TradingView CSV import, `09:30` ET RTH resampling, Parquet cache | `DataCatalog`, `ParquetBarStore`, `YFinanceProvider`, `AlpacaProvider`, `LocalFileProvider`, `load_ohlcv_file`, `filter_rth`, `resample_bars`, `infer_timeframe` |
| `quanteval.dsl` | Pydantic v2 AST & strategy/indicator specs, fluent Python builder, registry, JSON Schema export | `StrategySpec`, `IndicatorSpec`, `ParamSpec`, `EscapeHatchSpec`, `Expr`, `ta`, `mtf`, `param`, `ref`, `ComponentRegistry`, `DEFAULT_REGISTRY`, `export_json_schemas` |
| `quanteval.indicators` | 38 Pine v6-exact vectorized primitives and causal MTF expression evaluator | `BUILTIN_INDICATORS`, `call_builtin_indicator`, `DSLEvaluator`, `StrategyEvaluation` |
| `quanteval.engine` | High-speed Pine-faithful bar-by-bar simulator and timeframe-aware performance metrics | `FastBacktestEngine`, `compute_performance_summary` |
| `quanteval.pine` | Deterministic Pine Script v6 & `@pyne` compilers, real PyneCore engine, linter, parity checker | `PineV6Compiler`, `PineV6Validator`, `PyneCoreCompiler`, `PyneCoreBackend`, `TradingViewParityChecker` |
| `quanteval.options` | Black-Scholes-Merton pricing, Greeks, delta-strike solver, directional option overlay | `BaseOptionModel`, `BlackScholesOptionOverlay`, `OptionGreeks`, `bs_price`, `bs_greeks`, `solve_strike_for_delta`, `estimate_realized_vol` |
| `quanteval.rsi` | Anti-overfitting statistics, JSONL+SQLite ledger, 3-stage promotion gates, AST mutators & search | `probabilistic_sharpe_ratio`, `deflated_sharpe_ratio`, `purged_walk_forward_splits`, `ExperimentLedger`, `GateConfig`, `PromotionPipeline`, `mutate_spec`, `SearchEngine` |
| `quanteval.reporting` | Zero-dependency self-contained HTML tearsheet with inline SVG equity/drawdown curves | `generate_html_report`, `save_html_report` |
| `quanteval.cli` | Agent-first Typer CLI (`quanteval`) with clean `--json` output across all workflows | `app`, `main` |

### Dependency Isolation Rules

- `quanteval.rsi` imports **only** `quanteval.contracts`, `quanteval.dsl`, `quanteval.types`, and `quanteval.exceptions`. It never imports `engine/`, `options/`, or `pine/` directly; engines, option models, and parity verifiers are injected via Protocol interfaces.
- `quanteval.options` and `quanteval.pine` compute their own `PerformanceSummary` metrics without importing `quanteval.engine`, eliminating circular dependencies and allowing each layer to be tested independently.

## Protocol Contracts

All cross-subsystem composition goes through `src/quanteval/contracts.py`:

- **`MarketDataProvider`**: `fetch(symbol, timeframe, start, end) -> pd.DataFrame`. Implemented by `YFinanceProvider`, `AlpacaProvider`, and `LocalFileProvider`, and orchestrated by `DataCatalog`.
- **`BacktestEngine`**: `run(spec, data, *, symbol, timeframe, params, execution, htf_data, benchmark_data) -> BacktestResult`. Implemented identically by both `FastBacktestEngine` (`name='fast'`) and `PyneCoreBackend` (`name='pynecore'`).
- **`OptionModel`**: `simulate(underlying_result, config, *, iv_series) -> OptionOverlayResult`. Implemented by `BaseOptionModel` / `BlackScholesOptionOverlay` and designed for plug-in historical option-chain models.
- **`ParityVerifier`**: `verify(spec, data, *, symbol, timeframe, params, execution, fast_result) -> ParityReport`. Implemented by `TradingViewParityChecker`.
- **`ScriptCompiler`**: `compile_strategy(spec, *, mode) -> str` and `compile_indicator(spec) -> str`. Implemented by `PineV6Compiler` and `PyneCoreCompiler`.

## Dual-Backend Hybrid Design

QuantEval intentionally pairs a fast vectorized Python engine with an authentic TradingView-semantics runtime (`pynesys-pynecore`) and a deterministic Pine Script v6 compiler—all driven from a single `StrategySpec`:

| Capability | `FastBacktestEngine` (`backend='fast'`) | `PyneCoreBackend` (`backend='pynecore'`) | TradingView (`PineV6Compiler`) |
|---|---|---|---|
| **Primary Role** | High-speed parameter sweeps, AST mutation search, purged WFA folds | Bit-exact Pine execution verification and custom `@pyne` escape hatches | Live TradingView Strategy Tester, chart plots, and webhook JSON alerts |
| **Signal Evaluation** | Vectorized NumPy/pandas `DSLEvaluator` + 38 Pine-exact `ta.*` primitives | Compiled `"""@pyne"""` script executed bar-by-bar by `pynecore.core.script_runner.ScriptRunner` | Native TradingView Pine Script v6 (`//@version=6`) |
| **MTF Handling** | `09:30` ET RTH-anchored resampling + strictly causal `searchsorted(..., side='left') - 1` projection | Auto-generated temp `OHLCVWriter` + `SymInfo` `.toml` feeds via `request.security(..., barmerge.lookahead_off)` | Non-repainting `request.security(syminfo.tickerid, tf, expr[1], barmerge.gaps_off, barmerge.lookahead_on)` |
| **Order Timing** | Next-bar open (`process_orders_on_close=False` default) or same-bar close | Identical Pine broker semantics (`margin_long=0, margin_short=0`) | Identical Pine broker semantics (`margin_long=0, margin_short=0`) |
| **Escape Hatches** | Supports `kind='python'` registered custom indicators | Executes `kind='pynecore'` (`pyne_code` / `pyne_path`) natively | Emits paired `escape_hatch.pine_code` (validated for `//@version=6`) |

### Why Both Backends Matter

1. **Speed during exploration**: RSI loops evaluate dozens to hundreds of mutated candidates across multi-fold purged walk-forward splits. `FastBacktestEngine` evaluates vectorized indicators once per run and simulates stops/reversals/session rules in milliseconds.
2. **Truth before deployment**: Before a strategy is promoted or exported to TradingView, `TradingViewParityChecker` runs the exact same `StrategySpec` through `PyneCoreBackend` (real unmocked `pynesys-pynecore`) and compares trade count, side, entry/exit bar timestamps, fill prices (bps), and total return.
3. **Unbounded expressiveness**: When a research hypothesis needs custom stateful logic beyond the declarative DSL AST, `EscapeHatchSpec(kind='pynecore', pyne_code=...)` executes directly on `PyneCoreBackend` while still participating in `PromotionPipeline`, `ExperimentLedger`, and `OptionModel` overlays.

## The `OptionModel` Abstraction

Directional ETF signals on `QQQ` and `SPY` are frequently traded with long calls/puts rather than shares. Rather than tangling option pricing with signal generation, QuantEval decouples option simulation behind the `OptionModel` Protocol and `BaseOptionModel` ABC (`src/quanteval/options/overlay.py`):

1. **Trade mapping**: `BlackScholesOptionOverlay` consumes any `BacktestResult` and maps each closed underlying `Trade` (`Side.LONG -> 'call'`, `Side.SHORT -> 'put'`).
2. **IV resolution**: Supports three modes via `OptionOverlayConfig.iv_mode`:
   - `'realized_vol'` (default): timeframe-aware rolling annualized realized volatility (`sqrt(timeframe.bars_per_year)`) scaled by `iv_multiplier`.
   - `'vix_series'`: external VIX/IV series (auto-converts index points like `18.5` to decimal `0.185` whenever the series median exceeds `3.0`).
   - `'fixed'`: constant implied volatility (`fixed_iv`).
3. **Strike & pricing**: `solve_strike_for_delta` solves `|delta(K)| == target_delta` with `scipy.optimize.brentq` and rounds to standard ETF strike increments (`strike_step=1.0`). Entry and exit mid prices are computed with `bs_price` across exact elapsed calendar time (with 0DTE intraday time-to-16:00-ET handling) so theta decay is faithfully captured.
4. **Execution realism & bounded risk**: Applies half-spread (`spread_bps / 2`) on entry ask and exit bid plus round-trip `commission_per_contract`. Contract count is strictly capped by `int((current_equity * max_risk_pct) // (entry_ask * contract_multiplier))` and available cash; unaffordable trades are skipped and logged in `metadata['skipped_trades']` so debit risk never silently exceeds `max_risk_pct`.
5. **Extensible swap-in**: Future historical option-chain replay models (e.g., Polygon/OPRA or ThetaData chains) only need to subclass `BaseOptionModel` and implement `simulate(...)` to work across `PromotionPipeline`, HTML tearsheets, and CLI workflows.

## Core Data & Execution Invariants

- **Canonical OHLCV DataFrame**: `validate_ohlcv_frame` enforces a sorted, deduplicated `America/New_York` timezone-aware `DatetimeIndex` named `'timestamp'` and lowercase float columns `('open', 'high', 'low', 'close', 'volume')`.
- **TradingView RTH bar anchoring**: US equity `1h` bars anchor at `09:30, 10:30, 11:30, 12:30, 13:30, 14:30, 15:30` ET (7 bars/day); `4h` bars anchor at `09:30` (09:30–13:30) and `13:30` (13:30–16:00) ET (2 bars/day); `1d` bars anchor at `09:30` ET across DST transitions.
- **No look-ahead execution**: Close-of-bar signals fill at the next bar's open by default (`process_orders_on_close=False`), and higher-timeframe expressions never read an in-progress HTF bar.
- **Sealed holdout isolation**: `PromotionPipeline` carves off the final `holdout_fraction` (default `20%`) of primary bars *before* Stage 1 screening or Stage 2 purged walk-forward evaluation ever executes.
