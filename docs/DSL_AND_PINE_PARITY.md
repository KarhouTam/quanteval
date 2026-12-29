# Composable DSL & TradingView Pine Script v6 Parity Reference

QuantEval v2.0 defines indicators and strategies once as typed, serializable Pydantic v2 specifications (`IndicatorSpec` and `StrategySpec`). The exact same specification executes on `FastBacktestEngine`, verifies on `PyneCoreBackend`, and compiles deterministically to TradingView Pine Script v6.

## Core Specification Models

All DSL models live in `src/quanteval/dsl/` and forbid unknown fields (`extra='forbid'`), catching typos at validation time.

### `ParamSpec`

Declares a typed tunable parameter that maps to Pine `input.int` / `input.float` / `input.bool` and PyneCore `ScriptRunner(inputs=...)`:

| Field | Type | Constraints / Behavior |
|---|---|---|
| `type` | `'int' \| 'float' \| 'bool'` | Required parameter type |
| `default` | `int \| float \| bool` | Must match `type` and lie within `[min, max]` |
| `min`, `max`, `step` | `float \| None` | Optional bounds and search/input increment |
| `description` | `str` | Emitted as Pine `tooltip` when non-empty |

`ParamSpec.coerce(value)` validates and coerces runtime overrides, raising `DSLError` on type or bound violations.

### `IndicatorSpec`

Defines a reusable multi-output indicator (`schema_version='2.0'`, `kind='indicator'`):

- `name`: identifier (`^[A-Za-z_][A-Za-z0-9_\- ]*$`)
- `overlay`: `bool` (`True` for price-pane overlays, `False` for oscillator panes)
- `params`: `dict[str, ParamSpec]`
- `lets`: ordered, acyclic `dict[str, Expr]` intermediate bindings
- `outputs`: `dict[str, Expr]` named output series (at least one required unless `escape_hatch` is set)
- `escape_hatch`: optional `EscapeHatchSpec`
- `tags`, `metadata`, `description`: optional cataloging fields

Serialization helpers: `.to_yaml()`, `.from_yaml()`, `.to_json()`, `.from_json()`, `.load(path)`, `.save(path)`, `.default_params()`, `.content_hash()` (16-char SHA-256 prefix).

### `StrategySpec`

Defines a complete TradingView-compatible strategy (`schema_version='2.0'`, `kind='strategy'`):

- `name`, `description`, `tags`, `metadata`
- `symbols`: default `['QQQ', 'SPY']`
- `timeframe`: canonical `Timeframe` (`1m`, `5m`, `1h`, `4h`, `1d`; default `5m`)
- `params`: `dict[str, ParamSpec]`
- `indicators`: embedded `dict[str, IndicatorSpec]` compiled as helper functions in Pine/PyneCore
- `lets`: ordered acyclic `dict[str, Expr]` intermediate bindings
- `long_entry`, `long_exit`, `short_entry`, `short_exit`: boolean `Expr | None` (at least one entry or `escape_hatch` required)
- `plots`: `dict[str, Expr]` emitted as `plot(...)` lines and returned in `BacktestResult.indicator_values`
- `risk`: `RiskConfig` (stop-loss/take-profit/trailing stop in `%` or `ATR * mult`, `position_size_pct`, `allow_short`, `reverse_on_opposite`, `intrabar_fill_policy`)
- `session`: `SessionConfig` (`America/New_York`, `rth_only`, `rth_start`/`rth_end`, `entry_start`/`entry_end`, `flatten_eod`, `flatten_minutes_before_close`)
- `costs`: `CostConfig` (`commission_per_share`, `commission_bps`, `slippage_bps`, `min_commission`)
- `escape_hatch`: optional `EscapeHatchSpec`

Validation automatically enforces that every `ParamRefExpr` exists in `params`, every `RefExpr` refers only to an *earlier* `let` binding (no forward references or cycles), and every `MTFExpr` targets a timeframe strictly coarser than `spec.timeframe`.

### `EscapeHatchSpec`

When a hypothesis requires stateful logic outside the declarative AST:

- **`kind='pynecore'`**: Requires `pyne_code` (inline `"""@pyne"""` string) or `pyne_path` (path on disk), executed natively by `PyneCoreBackend`. Provide optional `pine_code` for TradingView export (`PineV6Compiler` verifies `//@version=6`).
- **`kind='python'`**: Requires `registry_name` registered via `@register_custom_indicator(name, pine_template=...)` or `ComponentRegistry.register_custom_indicator(...)`. Evaluated in `DSLEvaluator`; optional `pine_template` (Python `.format(**args)`) or `pine_code` enables Pine v6 compilation.

### Typed Expression AST & Built-in Series Fields

Every `Expr` is a Pydantic discriminated union on `kind`:

| Node Class | `kind` | Purpose |
|---|---|---|
| `LiteralExpr` | `'literal'` | Scalar `float`, `int`, or `bool` constant |
| `ParamRefExpr` | `'param'` | Reference to `spec.params[name]` |
| `SeriesExpr` | `'series'` | Built-in OHLCV or session series |
| `RefExpr` | `'ref'` | Reference to an earlier `spec.lets[name]` binding |
| `UnaryExpr` | `'unary'` | `-`, `not`, `abs`, `log`, `sqrt` |
| `BinaryExpr` | `'binary'` | `+`, `-`, `*`, `/`, `>`, `>=`, `<`, `<=`, `==`, `!=`, `and`, `or` |
| `TernaryExpr` | `'ternary'` | Conditional `cond ? if_true : if_false` |
| `IndicatorCallExpr` | `'indicator'` | Built-in `ta.*` primitive, embedded/registered `IndicatorSpec`, or custom indicator |
| `MTFExpr` | `'mtf'` | Strictly causal higher-timeframe evaluation |

Built-in `SeriesField` names (13 total): `open`, `high`, `low`, `close`, `volume`, `hl2`, `hlc3`, `ohlc4`, `bar_index`, `session_minute` (minutes since `09:30` ET), `is_rth`, `is_first_bar` (first bar of each `America/New_York` trading day), `is_last_bar`.

### Auto-Loaded Library Registry & Transitive Composition

`DEFAULT_REGISTRY` (`ComponentRegistry(auto_load_builtin=True)`) lazily loads all starter specs from `library/indicators/` and `library/strategies/` on first lookup (resolved via `default_library_dir()`, overrideable via `QUANTEVAL_LIBRARY_DIR`, or loaded explicitly via `load_builtin_library(...)`), while freshly instantiated `ComponentRegistry()` instances remain empty for isolated tests.

Strategies and indicators can reference any registered library `IndicatorSpec` directly by name via `kind: indicator` (or `indicator_call(name, output=..., **kwargs)` in Python) without duplicating expression trees:

- **Transitive composition & cycle guard**: `IndicatorSpec`s may call other `IndicatorSpec`s across `DSLEvaluator`, `PineV6Compiler`, and `PyneCoreCompiler`; circular references fail fast with `DSLError` / `CompilationError`.
- **Transitive MTF discovery & validation**: `StrategySpec.referenced_timeframes(registry=...)` traverses all referenced indicators to discover required HTF feeds automatically (wired into `PyneCoreBackend` and `quanteval validate`) and enforces `mtf.timeframe.minutes > spec.timeframe.minutes`.
- **Top-level expansion with CSE**: Pure-TA embedded indicators compile to `_ind_<name>(...)` helper functions. Whenever a referenced `IndicatorSpec` contains `MTFExpr` or stateful session/TOD primitives (`session_open`, `session_high`, `session_low`, `session_cumsum`, `opening_range`, `tod_avg`), both `PineV6Compiler` and `PyneCoreCompiler` expand it inline at top-level global scope with call-site common-subexpression elimination (CSE), ensuring `request.security(...)` and `var` / `Persistent` declarations stay at global scope and multi-output calls share one evaluation block.

## Authoring: Fluent Python Builder, YAML/JSON & JSON Schema

### Fluent Python Builder

```python
from quanteval.dsl import ParamSpec, StrategySpec, close, mtf, param, ref, ta
from quanteval.types import CostConfig, RiskConfig, SessionConfig, Timeframe

spec = StrategySpec(
    name='qqq_ema_mtf_5m',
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
```

### YAML Representation

Calling `spec.to_yaml()` produces a deterministic, agent-editable YAML document (`StrategySpec.load('path.yaml')` loads `.yaml`/`.yml`/`.json`):

```yaml
schema_version: '2.0'
kind: strategy
name: qqq_ema_mtf_5m
symbols: [QQQ, SPY]
timeframe: 5m
params:
  fast: {type: int, default: 9, min: 3, max: 30, step: 1}
  slow: {type: int, default: 21, min: 10, max: 100, step: 1}
lets:
  fast_ema: {kind: indicator, name: ema, args: {source: {kind: series, field: close}, length: {kind: param, name: fast}}}
  slow_ema: {kind: indicator, name: ema, args: {source: {kind: series, field: close}, length: {kind: param, name: slow}}}
long_entry:
  kind: indicator
  name: crossover
  args:
    a: {kind: ref, name: fast_ema}
    b: {kind: ref, name: slow_ema}
long_exit:
  kind: indicator
  name: crossunder
  args:
    a: {kind: ref, name: fast_ema}
    b: {kind: ref, name: slow_ema}
```

### JSON Schema Export

Export machine-readable JSON Schemas for `IndicatorSpec`, `StrategySpec`, `ExecutionConfig`, and `OptionOverlayConfig` via Python or CLI:

```python
from quanteval.dsl import export_json_schemas

schemas = export_json_schemas('schemas/')  # writes 4 *.schema.json files
```

```bash
quanteval schema export --out schemas/
quanteval validate library/strategies/qqq_5m_vwap_ema_mtf.yaml --json
```

## Built-in `ta.*` Primitives Reference (44 Primitives)

All 44 built-in primitives in `src/quanteval/indicators/primitives.py` (`BUILTIN_INDICATORS`) are accessible through `ta.<name>(...)` in Python and `kind: indicator` in YAML/JSON, and compile cleanly to Pine Script v6 and `@pyne`. Unary `sqrt(operand)` is also available via `quanteval.dsl.sqrt` (`math.sqrt(...)` in Pine v6 and `@pyne`, returning `NaN` for negative inputs).

### Moving Averages (6)

| Primitive | Arguments & Defaults | Outputs | Pine v6 Translation |
|---|---|---|---|
| `sma` | `source=close`, `length=20` | single | `ta.sma(source, length)` |
| `ema` | `source=close`, `length=20` | single | `ta.ema(source, length)` |
| `wma` | `source=close`, `length=20` | single | `ta.wma(source, length)` |
| `rma` | `source=close`, `length=14` | single | `ta.rma(source, length)` |
| `vwma` | `source=close`, `length=20` | single | `ta.vwma(source, length)` |
| `hma` | `source=close`, `length=20` | single | `ta.hma(source, length)` |

### Momentum & Oscillators (8)

| Primitive | Arguments & Defaults | Outputs | Pine v6 Translation |
|---|---|---|---|
| `rsi` | `source=close`, `length=14` | single | `ta.rsi(source, length)` |
| `macd` | `source=close`, `fast=12`, `slow=26`, `signal=9` | `macd`*, `signal`, `hist` | `ta.macd(source, fast, slow, signal)` |
| `stoch` | `k_length=14`, `d_length=3`, `smooth_k=1`, `source=close` | `k`*, `d` | `ta.sma(ta.stoch(close, high, low, k_length), smooth_k)` & `ta.sma(k, d_length)` |
| `roc` | `source=close`, `length=12` | single | `ta.roc(source, length)` |
| `mom` | `source=close`, `length=10` | single | `ta.mom(source, length)` |
| `cci` | `length=20`, `source=hlc3` | single | `ta.cci(source, length)` |
| `mfi` | `length=14`, `source=hlc3` | single | `ta.mfi(source, length)` |
| `willr` | `length=14` | single | `ta.wpr(length)` |

### Volatility & Channels (8)

| Primitive | Arguments & Defaults | Outputs | Pine v6 Translation |
|---|---|---|---|
| `tr` | `handle_na=True` | single | `ta.tr(true)` |
| `atr` | `length=14` | single | `ta.atr(length)` |
| `stdev` | `source=close`, `length=20` | single | `ta.stdev(source, length)` |
| `bbands` | `source=close`, `length=20`, `mult=2.0` | `upper`*, `basis`, `lower`, `width`, `pct_b` | `ta.bb(source, length, mult)` + derived `width`, `pct_b` |
| `keltner` | `length=20`, `mult=1.5`, `atr_length=10`, `source=close` | `upper`*, `basis`, `lower` | `ta.ema(close, length) ± ta.atr(atr_length) * mult` |
| `donchian` | `length=20` | `upper`*, `mid`, `lower` | `ta.highest(high, length)`, `ta.lowest(low, length)`, midpoint |
| `supertrend` | `factor=3.0`, `atr_length=10` | `value`*, `direction` | `ta.supertrend(factor, atr_length)` (`-1` bullish, `+1` bearish) |
| `adx` | `length=14`, `adx_smoothing=length` | `adx`*, `plus_di`, `minus_di` | `ta.dmi(length, length)` |

### Volume (3)

| Primitive | Arguments & Defaults | Outputs | Pine v6 Translation |
|---|---|---|---|
| `vwap` | `source=hlc3` | single | `ta.vwap(source)` (daily US/Eastern reset) |
| `obv` | *(none)* | single | `ta.obv` |
| `rel_vol` | `length=20` | single | `volume / ta.sma(volume, length)` |

### Rolling & Signal Operations (13)

| Primitive | Arguments & Defaults | Outputs | Pine v6 Translation |
|---|---|---|---|
| `highest` | `source=high`, `length=20` | single | `ta.highest(source, length)` |
| `lowest` | `source=low`, `length=20` | single | `ta.lowest(source, length)` |
| `change` | `source=close`, `length=1` | single | `ta.change(source, length)` |
| `shift` | `source`, `periods=1` | single | `source[periods]` |
| `crossover` | `a`, `b` | bool | `ta.crossover(a, b)` |
| `crossunder` | `a`, `b` | bool | `ta.crossunder(a, b)` |
| `rising` | `source`, `length=2` | bool | `ta.rising(source, length)` |
| `falling` | `source`, `length=2` | bool | `ta.falling(source, length)` |
| `barssince` | `cond` | single | `ta.barssince(cond)` |
| `valuewhen` | `cond`, `source`, `occurrence=0` | single | `ta.valuewhen(cond, source, occurrence)` |
| `zscore` | `source=close`, `length=20` | single | `(source - ta.sma(source, length)) / ta.stdev(source, length)` |
| `percentile_rank` | `source=close`, `length=20` | single | `ta.percentrank(source, length)` |
| `linreg` | `source=close`, `length=20`, `offset=0` | single | `ta.linreg(source, length, offset)` |

### Intraday Session & Time-of-Day Primitives (6)

| Primitive | Arguments & Defaults | Outputs | Pine v6 Translation |
|---|---|---|---|
| `session_open` | `source=open` | single | `var float _so = na` updated on `barstate.isfirst or timeframe.change("D")` |
| `session_high` | `source=high` | single | `var float _sh = na` daily-resetting running `math.max` |
| `session_low` | `source=low` | single | `var float _sl = na` daily-resetting running `math.min` |
| `session_cumsum` | `source` | single | `var float _sc = 0.0` daily-resetting cumulative sum (`nz(source, 0.0)`) |
| `opening_range` | `minutes=15` | `high`*, `low`, `mid`, `width`, `ready` | Daily-resetting `var` high/low across `0 <= session_minute < minutes` (frozen once `session_minute >= minutes`; `ready` is `1.0`/`0.0`) |
| `tod_avg` | `source`, `days=14` | single | Per-call-site `var map<int, array<float>>` keyed by rounded `session_minute`; returns `array.avg` of strictly prior `days` observations (`na` during warmup), then appends today's finite value |

\* Asterisk denotes the default `output` when omitted on multi-output primitives.

## Pine Script v6 Math Exactness Subtleties

Many Python TA libraries subtly diverge from TradingView, causing ghost trades during parity verification. QuantEval's vectorized primitives match Pine Script v6 (cross-checked directly against `pynesys-pynecore` to `<= 3.4e-11` max abs diff):

1. **EMA seeding (`ta.ema`)**: Seeds on the arithmetic SMA of the first `length` non-NaN bars, then updates recursively with `alpha = 2 / (length + 1)`. Standard `pandas.Series.ewm(span=length, adjust=False)` seeds from bar 0 and diverges for dozens of warmup bars.
2. **Wilder RMA (`ta.rma`)**: Seeds on the SMA of the first `length` valid bars, then updates with `alpha = 1 / length` (`(prev * (n - 1) + x) / n`). Drives `rsi`, `atr` (`rma(tr(True), length)`), and `adx`/`dmi`.
3. **Population standard deviation (`ddof=0`)**: Pine `ta.stdev`, `ta.bb`, and `zscore` use population variance (`ddof=0`), NOT pandas' default sample variance (`ddof=1`).
4. **MACD histogram (`macd - signal`)**: Pine `ta.macd` defines `hist = macd - signal`, NOT the `2 * (macd - signal)` convention used in some Asian charting tools.
5. **Supertrend sign convention**: `direction == -1` indicates bullish uptrend (trailing lower band active) and `direction == +1` indicates bearish downtrend (trailing upper band active), matching `ta.supertrend`.
6. **Daily-resetting US/Eastern VWAP & causal session boundaries**: `vwap` resets cumulative `sum(source * volume) / sum(volume)` at the start of every `America/New_York` trading date, matching intraday TradingView charts. Likewise, `is_first_bar` is `True` on the first bar of *every* `America/New_York` trading day across all runtimes (`barstate.isfirst or timeframe.change("D")` in Pine v6; `barstate.isfirst or bool(nz(timeframe.change('D'), False))` in PyneCore), and all 6 session/TOD primitives share this exact daily boundary. For strictly causal parity without an exchange early-close holiday calendar, `is_last_bar` uses the wall-clock `rth_end` cutoff (`[rth_end - tf, rth_end)` on intraday timeframes; `True` on daily bars) and `SessionConfig.flatten_eod` triggers at `rth_end - flatten_minutes_before_close` (regular US RTH close; shortened half-day sessions do not trigger early flatten).
7. **US RTH `09:30` ET bar anchoring**: Intraday `1h` bars open at `09:30, 10:30, 11:30, 12:30, 13:30, 14:30, 15:30` ET (7 bars/day) and `4h` bars open at `09:30` (09:30–13:30) and `13:30` (13:30–16:00) ET (2 bars/day), anchored to wall-clock `America/New_York` time across DST transitions so HTF candles align with NASDAQ/NYSE TradingView charts.
8. **Half-day-safe zero-lookahead `tod_avg`**: `tod_avg(source, days)` keys its rolling ring buffers by rounded `America/New_York` `session_minute` and reads the mean of strictly prior days *before* appending today's finite value. Shortened US half-days (`09:30–13:00` ET) update only morning buckets (`0..205`) without shifting or corrupting afternoon buckets (`210..385`).

## Non-Repainting Multi-Timeframe (MTF) Semantics

Look-ahead leakage in `MTFExpr` is prevented structurally across all three runtimes:

- **Schema rule**: `StrategySpec` rejects any `MTFExpr` whose `timeframe.minutes <= spec.timeframe.minutes`.
- **`DSLEvaluator` (`FastBacktestEngine`)**: Resamples LTF bars (or consumes supplied `htf_data`) using `09:30` ET RTH anchoring, evaluates the inner expression on HTF bars, and projects values onto LTF bars via `np.searchsorted(htf_ns, ltf_ns, side='left') - 1`. An HTF bar with open `H` is **only** visible on LTF bars strictly inside a later HTF bucket (`B > H`), guaranteeing that mutating future LTF bars inside the current HTF bucket never alters earlier bar outputs.
- **`PineV6Compiler` (TradingView)**: Emits TradingView's canonical non-repainting closed-bar pattern:
  ```pine
  _mtf_0 = request.security(syminfo.tickerid, "60", (close > ta.ema(close, htf_len))[1], barmerge.gaps_off, barmerge.lookahead_on)
  ```
  Multi-statement inner expressions are hoisted into a helper function `_mtf_expr_N()[1]`.
- **`PyneCoreCompiler` + `PyneCoreBackend`**: Emits `request.security(syminfo.tickerid, "60", <expr>, barmerge.gaps_off, barmerge.lookahead_off)` (PyneCore's strictly causal closed-bar mode) and automatically writes temporary `OHLCVWriter` + `SymInfo` `.toml` security feeds (`'1D'` period for daily feeds).

## Pine Script v6 Export Modes & Static Validation

`PineV6Compiler.compile_strategy(spec, mode=...)` supports two complementary TradingView targets:

### 1. Strategy Mode (`mode='strategy'`)

Produces a TradingView Strategy Tester script (`//@version=6` + `strategy(...)`):
- Sets `default_qty_type=strategy.percent_of_equity`, `margin_long=0`, `margin_short=0` (prevents spurious margin rejections when 100% equity is sized on signal close and next bar opens higher), and `process_orders_on_close=false`.
- Emits `input.*` declarations, embedded `IndicatorSpec` helper functions, US RTH session/entry-window filters (`time(timeframe.period, "0930-1600", "America/New_York")`), `strategy.entry`, `strategy.close`, `strategy.exit` (fixed `%` or ATR SL/TP/trailing stops), `strategy.close_all` for EOD flatten, and `plot()` calls.

### 2. Indicator / Alert Mode (`mode='indicator'`)

Produces a chart overlay indicator (`indicator("<name> [Signals]", overlay=true)`) designed for live TradingView alerts and webhooks:
- Plots `plotshape()` markers for Long/Short entries and exits plus all `spec.plots`.
- Emits structured JSON webhook payloads via both `alert(..., alert.freq_once_per_bar_close)` (dynamic ticker/timeframe/close/time) and `alertcondition(...)` (`{{ticker}}`, `{{close}}`, `{{timenow}}`) for Long Entry, Short Entry, Long Exit, and Short Exit.

### Static Validation (`PineV6Validator`)

`PineV6Validator.validate(code)` returns a `PineValidationResult(valid, errors, warnings)` checking:
- Top-level `//@version=6` directive.
- Exactly one valid `strategy(...)`, `indicator(...)`, or `library(...)` declaration (never both `strategy` and `indicator`).
- Balanced `()`, `[]`, `{}`, and closed string literals outside comments.
- Non-repainting MTF guard: **rejects** any `request.security(..., barmerge.lookahead_on)` whose expression lacks `[1]` (or `[n>=1]`) historical indexing.
- Rejects deprecated Pine v4/v5 `study(...)` and bare `security(...)`; warns on deprecated `tostring`/`iff`, omitted `barmerge.lookahead_*`, and `calc_on_every_tick=true`.

## Dual-Backend & TradingView CSV Parity Verification

`TradingViewParityChecker` (`src/quanteval/pine/parity.py`) verifies execution fidelity in two ways:

1. **Local Dual-Backend Parity (`FastBacktestEngine` vs `PyneCoreBackend`)**:
   Runs the strategy on real `pynesys-pynecore` and compares every trade against `FastBacktestEngine`:
   - Default tolerances: `price_tol_bps=20.0`, `timing_tol_bars=1`, `return_tol=0.05`.
   - Returns `ParityReport(passed, reference_trades, candidate_trades, matched_trades, trade_count_match, timing_match_rate, max_price_diff_bps, net_return_diff, diffs, notes)`.
2. **TradingView Strategy Tester CSV Parity**:
   Export **Strategy Tester → List of Trades → Export data (CSV)** from TradingView and verify directly:
   ```bash
   quanteval pine compile library/strategies/qqq_5m_vwap_ema_mtf.yaml --mode strategy --out qqq_mtf.pine --validate
   quanteval pine verify-parity library/strategies/qqq_5m_vwap_ema_mtf.yaml --data data_cache/yfinance/QQQ/5m.parquet --tv-trades tv_list_of_trades.csv --json
   ```
   `parse_tradingview_trades_csv` pairs TradingView's `Entry` and `Exit` rows by `Trade #` (in either order), normalizes timestamps to `America/New_York`, and diffs side, bar offset, fill prices (bps), and net return. For exact CSV parity, ensure TradingView uses the same exchange feed (`NASDAQ:QQQ` / `AMEX:SPY`), Regular Trading Hours session, split-adjusted bars, and identical commission/slippage settings.
