# Agent Recursive Self-Improvement (RSI) Workflow Playbook

This playbook defines the end-to-end research loop for AI coding agents and quantitative researchers iterating on US equity/option strategies (`QQQ` and `SPY`) with QuantEval v2.0.

Every analytical CLI command supports `--json` so agents receive strict, parseable JSON on stdout without ANSI noise.

## The 6-Step RSI Research Loop

### Step 1 — Inspect Schemas & Starter Library

Start by exporting JSON Schemas and validating existing starter specs in `library/` so any YAML you generate conforms strictly to Pydantic v2 `extra='forbid'` rules:

```bash
quanteval schema export --out schemas/
quanteval validate library/strategies/qqq_5m_vwap_ema_mtf.yaml --json
quanteval validate library/strategies/spy_1h_supertrend_rsi.yaml --json
quanteval validate library/strategies/qqq_1d_dual_ema_regime.yaml --json
```

`validate --json` returns `valid`, `schema_hash`, `params`, and `mtf_timeframes` (plus `outputs` for `IndicatorSpec`).

### Step 2 — Fetch or Import US RTH Market Data

Populate the local Parquet bar store (`data_cache/<provider>/<symbol>/<tf>.parquet`) for both the primary symbol (`QQQ`) and cross-symbol sibling (`SPY`):

```bash
# Option A: Free yfinance feed (note intraday history caps: 1m ~7d, 5m ~60d, 1h/4h ~730d)
quanteval data fetch QQQ --tf 5m --provider yfinance
quanteval data fetch SPY --tf 5m --provider yfinance

# Option B: Alpaca REST v2 (set ALPACA_API_KEY and ALPACA_API_SECRET for deep intraday history)
quanteval data fetch QQQ --tf 5m --provider alpaca --start 2024-01-01 --end 2025-12-31
quanteval data fetch SPY --tf 5m --provider alpaca --start 2024-01-01 --end 2025-12-31

# Option C: Import an exported TradingView chart CSV (auto-detects epoch s/ms or ISO timestamps)
quanteval data import-file exports/NASDAQ_QQQ_5m.csv --symbol QQQ --tf 5m --rth-only

# Inspect cached bar coverage & derive higher timeframes anchored at 09:30 ET
quanteval data inspect --json
quanteval data resample data_cache/yfinance/QQQ/5m.parquet --to 1h --out qqq_1h.parquet
```

### Step 3 — Compose or Mutate a Hypothesis

Either edit/author a `StrategySpec` YAML directly (guided by `schemas/strategy_spec.schema.json` and [DSL & Pine Parity](DSL_AND_PINE_PARITY.md)) or run typed AST mutation / parameter search logged to the ledger:

```bash
# Multi-generation evolutionary AST mutation search
quanteval search library/strategies/qqq_5m_vwap_ema_mtf.yaml \
  --mode mutate --budget 12 --generations 2 --metric sharpe_ratio \
  --symbol QQQ --ledger runs/ledger --out-best candidate.yaml --seed 42 --json

# Or parameter sweep (grid or random)
quanteval search candidate.yaml \
  --mode random --budget 20 --metric sharpe_ratio \
  --symbol QQQ --ledger runs/ledger --out-best candidate_tuned.yaml --seed 42 --json
```

Built-in typed mutation operators (`quanteval.rsi.MUTATION_OPS`) always produce schema-valid specs:

| Mutation Op | Behavior |
|---|---|
| `jitter_param` | Perturbs one `ParamSpec` within `[min, max, step]` |
| `swap_ma_type` | Swaps `sma` / `ema` / `wma` / `hma` across `IndicatorCallExpr` nodes |
| `mutate_risk_stops` | Sets or adjusts SL / TP / trailing stop (`%` or `ATR * mult`, preserving mutual exclusivity) |
| `toggle_mtf_filter` | Adds a causal HTF EMA trend filter or adjusts existing MTF timeframe/length |
| `toggle_eod_flatten` | Toggles `session.flatten_eod` on intraday specs |
| `add_confirmation_filter` | Appends an `rsi` or `rel_vol` confirmation predicate to entries |

### Step 4 — Fast Backtest & Structured Failure Diagnosis

Run rapid diagnostics on the development slice and inspect ledger history:

```bash
# Fast NumPy backtest (+ optional synthetic option overlay)
quanteval backtest candidate.yaml --symbol QQQ --tf 5m --options --option-risk-pct 0.05 --json

# Review prior runs, lineage, leaderboard, and structured failure recommendations
quanteval ledger list --ledger runs/ledger --json
quanteval ledger leaderboard --ledger runs/ledger --json
quanteval ledger show <run_id> --ledger runs/ledger --json
quanteval ledger lineage <run_id> --ledger runs/ledger --json
quanteval ledger diagnose <run_id> --ledger runs/ledger --json
```

`ledger diagnose` maps gate failure reasons directly to actionable `suggested_mutations` and `recommendations`:
- Low trade count -> `jitter_param` (relax entry thresholds)
- Excessive drawdown -> `mutate_risk_stops`, `toggle_eod_flatten`
- High IS->OOS degradation -> `toggle_mtf_filter`, `jitter_param`
- Fails 2x slippage/cost stress -> `add_confirmation_filter`, `jitter_param`
- Weak Sharpe / profit factor / expectancy -> `add_confirmation_filter`, `swap_ma_type`
- Parity mismatch -> inspect `ParityReport.diffs` before further search

### Step 5 — Run the 3-Stage Purged Promotion Gate

During active iteration, keep the sealed holdout locked (`--no-holdout`) so you only evaluate Stage 1 (Dev Screen) and Stage 2 (Purged WFA + 2x Cost Stress + Deflated Sharpe + PyneCore Parity):

```bash
# Iteration pass: Stages 1 & 2 only (returns verdict SCREENED or REJECTED; holdout stays sealed)
quanteval evaluate candidate.yaml \
  --symbol QQQ --sibling SPY --preset intraday \
  --parity --options --no-holdout \
  --hypothesis "Added 1h EMA regime filter and ATR trailing stop" \
  --parent-id <prev_run_id> --ledger runs/ledger --json
```

Only after a candidate achieves `verdict == "SCREENED"` with clean `parity_report.passed == true` should you unlock Stage 3 (Cross-Symbol `SPY` transfer + Sealed Holdout Lockbox):

```bash
# Final promotion decision: unlocks Stage 3 sealed holdout once
quanteval evaluate candidate.yaml \
  --symbol QQQ --sibling SPY --preset intraday \
  --parity --options --unlock-holdout \
  --hypothesis "Final promotion check for candidate v3" \
  --parent-id <screened_run_id> --ledger runs/ledger --json
```

#### Built-in `GateConfig` Presets

| Threshold | `intraday` | `swing` | `strict` |
|---|---|---|---|
| **Stage 1: Min Trades / Max DD** | `40` / `-20%` | `20` / `-25%` | `50` / `-15%` |
| **Stage 1: Min PF / Min Sharpe** | `1.15` / `0.75` | `1.10` / `0.50` | `1.25` / `1.00` |
| **Stage 2: WFA Splits / Embargo / Anchored** | `4` / `10` / rolling | `4` / `5` / anchored | `5` / `10` / anchored |
| **Stage 2: Min OOS Sharpe / PF / Max DD** | `0.50` / `1.05` / `-20%` | `0.40` / `1.05` / `-25%` | `0.80` / `1.15` / `-15%` |
| **Stage 2: Max IS->OOS Degradation** | `50%` | `55%` | `35%` |
| **Stage 2: Min 2x Cost Stress Sharpe** | `0.30` | `0.25` | `0.50` |
| **Stage 2: Min Deflated Sharpe (DSR)** | `0.60` | `0.55` | `0.80` |
| **Stage 2: Require PyneCore Parity** | optional (`--parity`) | optional (`--parity`) | `true` (mandatory) |
| **Stage 3: Holdout Fraction / Min Trades** | `20%` / `8` | `20%` / `4` | `20%` / `10` |
| **Stage 3: Min Sibling / Holdout Sharpe** | `0.30` / `0.40` | `0.20` / `0.30` | `0.50` / `0.60` |
| **Stage 3: Max Holdout Drawdown** | `-20%` | `-25%` | `-15%` |

### Step 6 — Export Verified Pine Script v6, Tearsheet & TradingView CSV Check

Once `verdict == "PROMOTED"`, compile both Strategy Tester and live alert scripts, generate an HTML tearsheet, and optionally cross-verify against TradingView's Strategy Tester CSV export:

```bash
# Strategy Tester script (//@version=6, validated by PineV6Validator)
quanteval pine compile candidate.yaml --mode strategy --out promoted_strategy.pine --validate --json

# Chart indicator + webhook JSON alerts
quanteval pine compile candidate.yaml --mode indicator --out promoted_alerts.pine --validate --json

# Self-contained HTML tearsheet (inline SVG equity/drawdown curves + option table + trades)
quanteval report candidate.yaml --symbol QQQ --options --out promoted_report.html

# Optional final check against TradingView's exported List of Trades CSV
quanteval pine verify-parity candidate.yaml \
  --symbol QQQ --data data_cache/yfinance/QQQ/5m.parquet \
  --tv-trades tv_list_of_trades.csv --json
```

## Anti-Overfitting Discipline

Follow these non-negotiable rules in every autonomous or human-guided RSI loop:

1. **Respect the Sealed Holdout Lockbox**:
   - `PromotionPipeline` automatically reserves the final `holdout_fraction` (default `20%`) chronologically before running Stage 1 or Stage 2.
   - Pass `--no-holdout` throughout exploration and search. Every `--unlock-holdout` run increments `ExperimentLedger.holdout_access_count(symbol, timeframe)`.
   - Never tune parameters, mutate rules, or cherry-pick candidates *after* viewing Stage 3 holdout metrics. If a candidate fails holdout, archive it and move to a genuinely distinct hypothesis or fresh out-of-time window.

2. **Preserve Full Ledger Trial Counts (Deflated Sharpe Integrity)**:
   - `ExperimentLedger` writes every search candidate and evaluation to append-only `runs/ledger/ledger.jsonl` (indexed by `ledger.sqlite`).
   - Stage 2 computes Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio using `n_trials = ledger.trial_count() + 1`, monotonically raising the hurdle Sharpe as more trials accumulate.
   - **Never delete, truncate, or swap ledger directories to reset `trial_count()`**—doing so destroys multiple-testing protection and invalidates `PROMOTED` verdicts.

3. **Pass 2x Slippage & Cost Stress**:
   - Stage 2 re-runs the strategy with `costs.scaled(2.0)` (double commissions and double slippage bps). Intraday `1m`/`5m` strategies that collapse under 2x friction are noise-trading artifacts, not tradeable edges.

4. **Realistic `$500+` ETF Option Sizing**:
   - `QQQ` (~$500+) and `SPY` (~$590+) 14-DTE `0.60`-delta contracts commonly trade around `$10–$20` per share (`$1,000–$2,000` per 100-share contract).
   - `BlackScholesOptionOverlay` strictly enforces `contracts = int((current_equity * max_risk_pct) // (entry_ask * 100))` and **skips** any trade whose risk budget cannot buy 1 contract rather than silently exceeding `max_risk_pct`.
   - On a `$100,000` account, `OptionOverlayConfig`'s Python default `max_risk_pct=0.02` (`$2,000` max debit) can skip high-IV or longer-DTE trades on `$500+` ETFs (which is why the CLI defaults to `--option-risk-pct 0.05`). Always inspect `metadata['skipped_trades']` in the option overlay output and choose realistic parameters (e.g., `--option-risk-pct 0.05`, shorter DTE for intraday scalps, or lower delta) rather than misinterpreting skipped trades as low drawdown.
