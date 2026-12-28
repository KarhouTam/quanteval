"""Statistical validation and purged walk-forward utilities for QuantEval RSI."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew


def _clean_returns(returns: pd.Series) -> np.ndarray:
    """Return finite 1-D float array from a return series."""
    arr = np.asarray(returns.dropna(), dtype=float)
    return arr[np.isfinite(arr)]


def probabilistic_sharpe_ratio(
    returns: pd.Series,
    *,
    benchmark_sr: float = 0.0,
    bars_per_year: float = 252.0,
) -> float:
    """Compute Bailey & Lopez de Prado Probabilistic Sharpe Ratio (PSR) in [0, 1].

    Parameters
    ----------
    returns:
        Per-bar simple return series.
    benchmark_sr:
        Annualized benchmark Sharpe ratio to beat.
    bars_per_year:
        Annualization factor matching the bar frequency of ``returns``.
    """
    if bars_per_year <= 0.0:
        raise ValueError(f'bars_per_year must be positive, got {bars_per_year}')

    arr = _clean_returns(returns)
    n = len(arr)
    if n < 3:
        return 0.0

    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1))
    if std <= 1e-15:
        if mean > 0.0 and benchmark_sr <= 0.0:
            return 1.0
        return 0.0

    sr_bar = mean / std
    sr_bench_bar = benchmark_sr / math.sqrt(bars_per_year)

    use_biased = n < 4
    gamma3 = float(skew(arr, bias=use_biased))
    # Pearson (non-excess) kurtosis: normal distribution has gamma4 = 3.0.
    gamma4 = float(kurtosis(arr, fisher=False, bias=use_biased))
    if not math.isfinite(gamma3):
        gamma3 = 0.0
    if not math.isfinite(gamma4):
        gamma4 = 3.0

    var_num = 1.0 - gamma3 * sr_bar + ((gamma4 - 1.0) / 4.0) * (sr_bar**2)
    denom = math.sqrt(max(var_num, 1e-12) / (n - 1))
    z = (sr_bar - sr_bench_bar) / denom
    return float(np.clip(norm.cdf(z), 0.0, 1.0))


def deflated_sharpe_ratio(
    returns: pd.Series,
    *,
    n_trials: int,
    bars_per_year: float = 252.0,
    sr_variance: float | None = None,
) -> float:
    """Compute Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio (DSR) in [0, 1].

    Adjusts the benchmark Sharpe ratio upward by the expected maximum Sharpe ratio
    across ``n_trials`` independent trials using the Euler-Mascheroni approximation,
    then evaluates the Probabilistic Sharpe Ratio against that adjusted benchmark.

    Parameters
    ----------
    returns:
        Per-bar simple return series.
    n_trials:
        Total number of strategies / parameter configurations tested (>= 1).
    bars_per_year:
        Annualization factor matching the bar frequency of ``returns``.
    sr_variance:
        Cross-sectional variance of annualized Sharpe ratios across trials.
        When ``None``, defaults to the null sampling variance ``bars_per_year / (T - 1)``.
    """
    if n_trials < 1:
        raise ValueError(f'n_trials must be >= 1, got {n_trials}')
    if bars_per_year <= 0.0:
        raise ValueError(f'bars_per_year must be positive, got {bars_per_year}')
    if sr_variance is not None and sr_variance < 0.0:
        raise ValueError(f'sr_variance must be >= 0, got {sr_variance}')

    arr = _clean_returns(returns)
    n = len(arr)
    if n < 3:
        return 0.0

    if n_trials == 1:
        benchmark_sr = 0.0
    else:
        var_ann = (bars_per_year / (n - 1)) if sr_variance is None else float(sr_variance)
        euler_gamma = float(np.euler_gamma)
        # norm.isf(p) == norm.ppf(1 - p), avoiding precision loss near 1.0.
        z1 = float(norm.isf(1.0 / n_trials))
        z2 = float(norm.isf(1.0 / (n_trials * math.e)))
        expected_max_z = (1.0 - euler_gamma) * z1 + euler_gamma * z2
        benchmark_sr = math.sqrt(var_ann) * max(0.0, expected_max_z)

    return probabilistic_sharpe_ratio(
        returns,
        benchmark_sr=benchmark_sr,
        bars_per_year=bars_per_year,
    )


def parameter_stability_score(param_sets: list[dict[str, Any]]) -> float:
    """Measure consistency of selected parameters across walk-forward folds in [0, 1].

    Returns ``1.0`` when every fold selects identical parameter values and approaches
    ``0.0`` as dispersion or disagreement grows.
    """
    if not param_sets:
        return 0.0
    if len(param_sets) == 1:
        return 1.0

    all_keys = sorted({k for params in param_sets for k in params})
    if not all_keys:
        return 1.0

    n_folds = len(param_sets)
    key_scores: list[float] = []

    for key in all_keys:
        values = [params[key] for params in param_sets if key in params]
        presence_weight = len(values) / n_folds
        if len(values) < 2:
            key_scores.append(0.0)
            continue

        all_numeric = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values)
        if all_numeric:
            arr = np.asarray(values, dtype=float)
            if np.allclose(arr, arr[0]):
                stability = 1.0
            else:
                std = float(np.std(arr, ddof=1))
                scale = max(abs(float(np.mean(arr))), float(np.mean(np.abs(arr))), 1e-12)
                cv = std / scale
                stability = 1.0 / (1.0 + cv)
        else:
            matches = 0
            total_pairs = 0
            for i in range(len(values)):
                for j in range(i + 1, len(values)):
                    total_pairs += 1
                    if values[i] == values[j]:
                        matches += 1
            stability = matches / total_pairs if total_pairs > 0 else 1.0

        key_scores.append(stability * presence_weight)

    return float(np.clip(np.mean(key_scores), 0.0, 1.0))


def purged_walk_forward_splits(
    n_bars: int,
    *,
    n_splits: int = 4,
    train_ratio: float = 0.6,
    embargo_bars: int = 5,
    anchored: bool = False,
) -> list[tuple[slice, slice]]:
    """Generate strictly non-overlapping purged walk-forward ``(train_slice, test_slice)`` pairs.

    Every fold enforces ``test.start - train.stop == embargo_bars`` so there is zero
    overlap between train and test, and consecutive test slices are strictly
    non-overlapping and chronological.
    """
    if n_bars <= 0:
        raise ValueError(f'n_bars must be positive, got {n_bars}')
    if n_splits < 1:
        raise ValueError(f'n_splits must be >= 1, got {n_splits}')
    if not (0.0 < train_ratio < 1.0):
        raise ValueError(f'train_ratio must be in (0, 1), got {train_ratio}')
    if embargo_bars < 0:
        raise ValueError(f'embargo_bars must be >= 0, got {embargo_bars}')

    usable = n_bars - embargo_bars
    if usable <= n_splits:
        raise ValueError(
            f'Insufficient bars ({n_bars}) for n_splits={n_splits} and embargo_bars={embargo_bars}'
        )

    ratio = train_ratio / (1.0 - train_ratio)
    test_len = int(math.floor(usable / (ratio + n_splits)))
    train_len = int(math.floor(ratio * test_len))

    if test_len < 1 or train_len < 1:
        raise ValueError(
            f'Insufficient bars ({n_bars}) for n_splits={n_splits}, '
            f'train_ratio={train_ratio}, embargo_bars={embargo_bars}'
        )

    splits: list[tuple[slice, slice]] = []
    for fold in range(n_splits):
        test_start = train_len + embargo_bars + fold * test_len
        test_stop = n_bars if fold == n_splits - 1 else test_start + test_len
        train_stop = test_start - embargo_bars
        train_start = 0 if anchored else (train_stop - train_len)
        splits.append((slice(train_start, train_stop), slice(test_start, test_stop)))

    return splits
