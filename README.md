# QuantEval

![CI](https://github.com/KarhouTam/quanteval/actions/workflows/ci.yml/badge.svg) [![License: MITNC-1.1](https://img.shields.io/badge/License-MITNC--1.1-red.svg)](https://github.com/the-shop/mitnc/blob/v1.1/LICENSE) ![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)

QuantEval v2.0 is a Python 3.11+ quantitative research, Recursive Self-Improvement (RSI), and TradingView Pine Script v6 toolkit built for US equities and options (`QQQ`, `SPY`, and liquid US tickers) across `1m`, `5m`, `1h`, `4h`, and `1d` Regular Trading Hours (RTH) bars.

## Key Capabilities

- **Composable Pine-Compatible DSL**: Author indicators (`IndicatorSpec`) and strategies (`StrategySpec`) in YAML/JSON or with a fluent Python builder backed by 44 Pine v6-exact `ta.*` primitives, auto-loaded `library/` indicator composition, non-repainting multi-timeframe (`mtf`) expressions, and JSON Schema export.
- **Dual-Backend Hybrid Execution**: Run rapid RSI sweeps on `FastBacktestEngine` (vectorized NumPy/pandas indicators + Pine-faithful bar-by-bar simulator) and verify bit-exact trade parity on `PyneCoreBackend` (real `pynesys-pynecore` runtime, including custom `@pyne` escape hatches).
- **Deterministic TradingView Pine Script v6 Export**: Compile any `StrategySpec` into a Strategy Tester `strategy(...)` script or an alert/webhook-ready `indicator(...)` script, lint with `PineV6Validator`, and verify trade parity against TradingView's exported List of Trades CSV.
- **US RTH Market Data Layer**: Fetch and cache `America/New_York` OHLCV bars from `yfinance`, `Alpaca` REST v2, or local Parquet/TradingView CSV files with TradingView-aligned `09:30` ET bar anchoring (`1h`: `09:30..15:30`, `4h`: `09:30` & `13:30`).
- **Black-Scholes Directional Option Overlay**: Map underlying Long/Short trades to target-delta calls and puts with realized-vol / VIX / fixed IV modes, elapsed theta decay, half-spread + commission modeling, and strict `max_risk_pct` contract sizing behind the pluggable `OptionModel` Protocol.
- **3-Stage Purged RSI Research Harness**: Protect against overfitting with chronological sealed holdout isolation, purged walk-forward splits with embargo bars, 2x cost stress testing, Bailey & Lopez de Prado Deflated Sharpe Ratio, cross-symbol `QQQ`/`SPY` transfer checks, typed AST mutators, and an append-only JSONL + SQLite `ExperimentLedger`.
- **Agent-First CLI & Zero-Dependency HTML Tearsheets**: Every analytical `quanteval` subcommand supports clean `--json` output for coding/research agents alongside self-contained SVG HTML reports.

## Installation

### From PyPI

```bash
pip install quanteval
```

### From Source (Contributors)

```bash
git clone https://github.com/KarhouTam/quanteval.git
cd quanteval
python -m pip install -e ".[dev]"
```

Optional visualization extras: `python -m pip install -e ".[viz]"`.

## Quickstart

### 1. Python DSL Builder, Backtest & Option Overlay

```python
from quanteval.data import DataCatalog
from quanteval.dsl import ParamSpec, StrategySpec, close, mtf, param, ref, ta
from quanteval.engine import FastBacktestEngine
from quanteval.options import BlackScholesOptionOverlay
from quanteval.pine import PineV6Compiler, PineV6Validator, TradingViewParityChecker
from quanteval.types import CostConfig, OptionOverlayConfig, RiskConfig, SessionConfig, Timeframe

spec = StrategySpec(
    name='qqq_ema_cross_5m',
    symbols=['QQQ', 'SPY'],
    timeframe=Timeframe.M5,
    params={
        'fast': ParamSpec(type='int', default=9, min=3, max=30, step=1),
        'slow': ParamSpec(type='int', default=21, min=10, max=100, step=1),
        'htf_len': ParamSpec(type='int', default=20, min=5, max=100, step=5),
    },
    lets={
        'fast_ema': ta.ema(close, param('fast')).build(),
        'slow_ema': ta.ema(close, param('slow')).build(),
        'htf_bull': mtf(Timeframe.H1, close > ta.ema(close, param('htf_len'))).build(),
    },
    long_entry=(ref('fast_ema').crosses_above(ref('slow_ema')) & ref('htf_bull')).build(),
    long_exit=ref('fast_ema').crosses_below(ref('slow_ema')).build(),
    short_entry=(ref('fast_ema').crosses_below(ref('slow_ema')) & (~ref('htf_bull'))).build(),
    short_exit=ref('fast_ema').crosses_above(ref('slow_ema')).build(),
    plots={'Fast EMA': ref('fast_ema').build(), 'Slow EMA': ref('slow_ema').build()},
    risk=RiskConfig(stop_loss_atr_mult=1.5, take_profit_atr_mult=3.0, allow_short=True),
    session=SessionConfig(rth_only=True, flatten_eod=True),
    costs=CostConfig.retail_zero_commission(slippage_bps=1.0),
)

# Fetch & cache US RTH bars
bars = DataCatalog().load_bars('QQQ', Timeframe.M5, provider='yfinance')

# Fast backtest + synthetic directional option overlay
result = FastBacktestEngine().run(spec, bars, symbol='QQQ')
opt_result = BlackScholesOptionOverlay().simulate(
    result, OptionOverlayConfig(target_delta=0.60, dte=14, max_risk_pct=0.05)
)
print(result.summary.sharpe_ratio, opt_result.option_summary.total_return)

# Verify PyneCore parity and export validated TradingView Pine Script v6
parity = TradingViewParityChecker().verify_against_pynecore(spec, bars, result, symbol='QQQ')
pine_code = PineV6Compiler().compile_strategy(spec, mode='strategy')
assert parity.passed and PineV6Validator.validate(pine_code).valid
```

### 2. Agent-First CLI Workflow

```bash
# Browse & inspect the composable intraday indicator and strategy library
quanteval library list --kind indicator --role location --json
quanteval library show vwap_stdev_bands --json

# Export JSON Schemas & validate a starter strategy
quanteval schema export --out schemas/
quanteval validate library/strategies/qqq_5m_vwap_ema_mtf.yaml --json

# Fetch/cache US RTH bars (or import a TradingView CSV via `quanteval data import-file`)
quanteval data fetch QQQ --tf 5m --provider yfinance
quanteval data fetch SPY --tf 5m --provider yfinance

# Run a fast backtest with synthetic option overlay
quanteval backtest library/strategies/qqq_5m_vwap_ema_mtf.yaml \
  --symbol QQQ --tf 5m --options --option-risk-pct 0.05 --json

# Run evolutionary AST mutation search logged to the experiment ledger
quanteval search library/strategies/qqq_5m_vwap_ema_mtf.yaml \
  --mode mutate --budget 12 --generations 2 --symbol QQQ \
  --ledger runs/ledger --out-best candidate.yaml --json

# Run 3-stage purged promotion gate + PyneCore parity + option overlay
quanteval evaluate candidate.yaml \
  --symbol QQQ --sibling SPY --preset intraday --parity --options \
  --no-holdout --ledger runs/ledger --json

# Generate a self-contained HTML tearsheet
quanteval report candidate.yaml --symbol QQQ --options --out report.html
```

### 3. TradingView Pine Script v6 Export & CSV Parity Verification

```bash
# Compile for TradingView Strategy Tester
quanteval pine compile candidate.yaml --mode strategy --out strategy.pine --validate

# Compile as chart signals + JSON webhook alerts
quanteval pine compile candidate.yaml --mode indicator --out alerts.pine --validate

# Verify parity against real PyneCore or an exported TradingView "List of Trades" CSV
quanteval pine verify-parity candidate.yaml --symbol QQQ --tv-trades tv_list_of_trades.csv --json
```

## Package Layout

```text
src/quanteval/
├── types.py          # Core Pydantic v2 domain models, Timeframe, validate_ohlcv_frame
├── contracts.py      # Runtime-checkable Protocols decoupling every subsystem
├── exceptions.py     # Typed QuantEvalError exception hierarchy
├── data/             # yfinance, Alpaca REST v2, local/TV CSV providers, RTH resampler, Parquet cache
├── dsl/              # Expr AST, IndicatorSpec, StrategySpec, fluent builder, registry, JSON Schema
├── indicators/       # 44 Pine v6-exact vectorized ta.* primitives & causal MTF DSLEvaluator
├── engine/           # FastBacktestEngine & timeframe-aware PerformanceSummary metrics
├── pine/             # PineV6Compiler, PyneCoreCompiler, PyneCoreBackend, PineV6Validator, ParityChecker
├── options/          # Black-Scholes pricing/Greeks, delta-strike solver, BlackScholesOptionOverlay
├── rsi/              # PSR/DSR, purged WFA splits, JSONL+SQLite ledger, 3-stage gates, AST search
├── reporting/        # Zero-dependency HTML tearsheet with inline SVG equity & drawdown charts
└── cli/              # Agent-first Typer CLI (`quanteval`)
library/
├── indicators/       # Reusable starter IndicatorSpec YAML files
└── strategies/       # Starter QQQ/SPY StrategySpec YAML files (5m, 1h, 1d)
```

## Documentation

- [Architecture & Protocols](docs/ARCHITECTURE.md) — Subsystem map, Dual-Backend Hybrid design, and `OptionModel` abstraction.
- [DSL & Pine Script v6 Parity Reference](docs/DSL_AND_PINE_PARITY.md) — Spec schemas, all 44 `ta.*` primitives, Pine v6 math exactness, non-repainting MTF, and CSV parity verification.
- [Intraday Indicator & Strategy Library](docs/INTRADAY_INDICATOR_LIBRARY.md) — First-principles `QQQ`/`SPY` intraday taxonomy, Tier A/B/C feasibility matrix, orthogonal combination playbook, and full 20-indicator / 9-strategy catalog.
- [Agent RSI Workflow Playbook](docs/AGENT_RSI_WORKFLOW.md) — Step-by-step loop for hypothesis generation, purged promotion gates, ledger diagnostics, and anti-overfitting discipline.
- [Repository Agent Guide](AGENTS.md) — Authoritative development commands, invariants, and coding conventions.
- [Test Suite Guide](tests/AGENTS.md) — Fixtures, mocking policy, and unmocked PyneCore parity test rules.
