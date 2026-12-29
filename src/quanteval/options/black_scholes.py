"""Black-Scholes-Merton option pricing, Greeks, delta-strike solver, and realized vol."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm

from quanteval.exceptions import OptionPricingError
from quanteval.types import US_EASTERN, Timeframe

OptionType = Literal['call', 'put']

_SQRT2 = math.sqrt(2.0)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
_DAYS_PER_YEAR = 365.0


@dataclass(frozen=True)
class OptionGreeks:
    """Black-Scholes-Merton option value and first/second-order sensitivities.

    Attributes:
        price: Theoretical option mid price per underlying share.
        delta: First derivative dV/dS (positive for calls, negative for puts).
        gamma: Second derivative d^2V/dS^2 (non-negative).
        theta_per_day: Calendar-day time decay (-dV/dT) / 365.
        vega: Volatility sensitivity dV/dsigma per unit sigma (divide by 100 for 1% IV).
    """

    price: float
    delta: float
    gamma: float
    theta_per_day: float
    vega: float


def _norm_cdf(x: float) -> float:
    return 0.5 * math.erfc(-x / _SQRT2)


def _norm_pdf(x: float) -> float:
    return _INV_SQRT_2PI * math.exp(-0.5 * x * x)


def _validate_bs_inputs(
    spot: float,
    strike: float,
    t_years: float,
    r: float,
    q: float,
    sigma: float,
    option_type: str,
) -> None:
    if option_type not in ('call', 'put'):
        raise OptionPricingError(f"option_type must be 'call' or 'put', got {option_type!r}")
    for name, val in (
        ('spot', spot),
        ('strike', strike),
        ('t_years', t_years),
        ('r', r),
        ('q', q),
        ('sigma', sigma),
    ):
        if not math.isfinite(val):
            raise OptionPricingError(f'{name} must be finite, got {val!r}')
    if spot <= 0.0:
        raise OptionPricingError(f'spot must be positive, got {spot}')
    if strike <= 0.0:
        raise OptionPricingError(f'strike must be positive, got {strike}')


def _intrinsic_value(spot: float, strike: float, option_type: OptionType) -> float:
    if option_type == 'call':
        return max(spot - strike, 0.0)
    return max(strike - spot, 0.0)


def bs_price(
    spot: float,
    strike: float,
    t_years: float,
    r: float,
    q: float,
    sigma: float,
    option_type: OptionType,
) -> float:
    """Compute European Black-Scholes-Merton option price.

    Returns exact intrinsic value cleanly whenever ``t_years <= 0`` or ``sigma <= 0``.
    """
    _validate_bs_inputs(spot, strike, t_years, r, q, sigma, option_type)

    if t_years <= 0.0 or sigma <= 0.0:
        return _intrinsic_value(spot, strike, option_type)

    sqrt_t = math.sqrt(t_years)
    vol_sqrt_t = sigma * sqrt_t
    d1 = (math.log(spot / strike) + (r - q + 0.5 * sigma * sigma) * t_years) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    disc_q = math.exp(-q * t_years)
    disc_r = math.exp(-r * t_years)

    if option_type == 'call':
        price = spot * disc_q * _norm_cdf(d1) - strike * disc_r * _norm_cdf(d2)
    else:
        price = strike * disc_r * _norm_cdf(-d2) - spot * disc_q * _norm_cdf(-d1)

    return max(float(price), 0.0)


def bs_greeks(
    spot: float,
    strike: float,
    t_years: float,
    r: float,
    q: float,
    sigma: float,
    option_type: OptionType,
) -> OptionGreeks:
    """Compute Black-Scholes-Merton price and Greeks without edge-case NaNs."""
    _validate_bs_inputs(spot, strike, t_years, r, q, sigma, option_type)

    if t_years <= 0.0 or sigma <= 0.0:
        intrinsic = _intrinsic_value(spot, strike, option_type)
        if option_type == 'call':
            delta = 1.0 if spot > strike else (0.5 if spot == strike else 0.0)
        else:
            delta = -1.0 if spot < strike else (-0.5 if spot == strike else 0.0)
        return OptionGreeks(
            price=intrinsic,
            delta=delta,
            gamma=0.0,
            theta_per_day=0.0,
            vega=0.0,
        )

    sqrt_t = math.sqrt(t_years)
    vol_sqrt_t = sigma * sqrt_t
    d1 = (math.log(spot / strike) + (r - q + 0.5 * sigma * sigma) * t_years) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    disc_q = math.exp(-q * t_years)
    disc_r = math.exp(-r * t_years)
    pdf_d1 = _norm_pdf(d1)

    if option_type == 'call':
        cdf_d1 = _norm_cdf(d1)
        cdf_d2 = _norm_cdf(d2)
        price = max(spot * disc_q * cdf_d1 - strike * disc_r * cdf_d2, 0.0)
        delta = disc_q * cdf_d1
        theta_annual = (
            -(spot * disc_q * pdf_d1 * sigma) / (2.0 * sqrt_t)
            - r * strike * disc_r * cdf_d2
            + q * spot * disc_q * cdf_d1
        )
    else:
        cdf_neg_d1 = _norm_cdf(-d1)
        cdf_neg_d2 = _norm_cdf(-d2)
        price = max(strike * disc_r * cdf_neg_d2 - spot * disc_q * cdf_neg_d1, 0.0)
        delta = -disc_q * cdf_neg_d1
        theta_annual = (
            -(spot * disc_q * pdf_d1 * sigma) / (2.0 * sqrt_t)
            + r * strike * disc_r * cdf_neg_d2
            - q * spot * disc_q * cdf_neg_d1
        )

    gamma = (disc_q * pdf_d1) / (spot * vol_sqrt_t)
    vega = spot * disc_q * pdf_d1 * sqrt_t

    return OptionGreeks(
        price=float(price),
        delta=float(delta),
        gamma=float(gamma),
        theta_per_day=float(theta_annual / _DAYS_PER_YEAR),
        vega=float(vega),
    )


def _round_strike(strike: float, strike_step: float | None) -> float:
    if strike_step is None:
        return float(strike)
    rounded = round(strike / strike_step) * strike_step
    return float(max(rounded, strike_step))


def solve_strike_for_delta(
    spot: float,
    t_years: float,
    r: float,
    q: float,
    sigma: float,
    target_delta: float,
    option_type: OptionType,
    strike_step: float | None = 1.0,
) -> float:
    """Solve for the strike whose ``abs(delta) == target_delta``.

    Uses ``scipy.optimize.brentq`` over an expanding bracket with an analytical
    normal-quantile fallback, then rounds to ``strike_step`` (default ``$1.0``).
    """
    if option_type not in ('call', 'put'):
        raise OptionPricingError(f"option_type must be 'call' or 'put', got {option_type!r}")
    if not math.isfinite(spot) or spot <= 0.0:
        raise OptionPricingError(f'spot must be finite and positive, got {spot!r}')
    if not math.isfinite(target_delta) or not (0.0 < target_delta < 1.0):
        raise OptionPricingError(f'target_delta must be in (0, 1), got {target_delta!r}')
    if strike_step is not None and (not math.isfinite(strike_step) or strike_step <= 0.0):
        raise OptionPricingError(f'strike_step must be positive or None, got {strike_step!r}')
    for name, val in (('t_years', t_years), ('r', r), ('q', q), ('sigma', sigma)):
        if not math.isfinite(val):
            raise OptionPricingError(f'{name} must be finite, got {val!r}')

    if t_years <= 0.0 or sigma <= 0.0:
        return _round_strike(spot, strike_step)

    disc_q = math.exp(-q * t_years)
    effective_target = min(target_delta, disc_q * (1.0 - 1e-6))

    def _objective(strike: float) -> float:
        delta = bs_greeks(spot, strike, t_years, r, q, sigma, option_type).delta
        return abs(delta) - effective_target

    low = spot * 0.1
    high = spot * 10.0
    f_low = _objective(low)
    f_high = _objective(high)

    for _ in range(20):
        if f_low * f_high <= 0.0:
            break
        low *= 0.5
        high *= 2.0
        f_low = _objective(low)
        f_high = _objective(high)

    raw_strike: float
    if f_low == 0.0:
        raw_strike = low
    elif f_high == 0.0:
        raw_strike = high
    elif f_low * f_high < 0.0:
        raw_strike = float(brentq(_objective, low, high, xtol=1e-8, rtol=1e-8))
    else:
        prob = min(max(effective_target / disc_q, 1e-6), 1.0 - 1e-6)
        d1 = float(norm.ppf(prob)) if option_type == 'call' else float(-norm.ppf(prob))
        raw_strike = spot * math.exp(
            (r - q + 0.5 * sigma * sigma) * t_years - d1 * sigma * math.sqrt(t_years)
        )
        if not math.isfinite(raw_strike) or raw_strike <= 0.0:
            raw_strike = spot

    return _round_strike(raw_strike, strike_step)


def estimate_realized_vol(
    close: pd.Series,
    timeframe: Timeframe,
    window: int = 20,
    *,
    min_vol: float = 0.05,
) -> pd.Series:
    """Estimate timeframe-aware annualized rolling realized volatility.

    For multi-day intraday ``DatetimeIndex`` series, computes annualized close-to-close
    daily realized volatility shifted causally by one trading day so overnight close-to-open
    gaps are never multiplied by ``sqrt(bars_per_year)``. For daily series or non-timestamped
    series, uses rolling bar-to-bar log returns scaled by ``sqrt(timeframe.bars_per_year)``.
    """
    if window < 2:
        raise OptionPricingError(f'window must be >= 2, got {window}')
    if not math.isfinite(min_vol) or min_vol <= 0.0:
        raise OptionPricingError(f'min_vol must be finite and positive, got {min_vol!r}')

    if close.empty:
        return pd.Series(dtype=float, index=close.index, name='realized_vol')

    prices = pd.to_numeric(close, errors='coerce').astype(float)
    positive_prices = prices.where(prices > 0.0)

    if timeframe.is_intraday and isinstance(close.index, pd.DatetimeIndex):
        idx_et = (
            close.index.tz_convert(US_EASTERN)
            if close.index.tz is not None
            else close.index.tz_localize(US_EASTERN)
        )
        dates = idx_et.normalize()
        daily_close = positive_prices.groupby(dates).last().dropna()
        if len(daily_close) >= 3:
            daily_lr = np.log(daily_close / daily_close.shift(1)).replace([np.inf, -np.inf], np.nan)
            daily_rv = daily_lr.rolling(window=window, min_periods=2).std(ddof=1) * math.sqrt(252.0)
            daily_rv_causal = daily_rv.shift(1)
            mapped = pd.Series(
                dates.map(daily_rv_causal).to_numpy(dtype=float),
                index=close.index,
                dtype=float,
            )
            rv = mapped.ffill().bfill()
            if rv.isna().all():
                valid_daily = daily_lr.dropna()
                fallback = (
                    float(valid_daily.std(ddof=1)) * math.sqrt(252.0)
                    if len(valid_daily) >= 2
                    else 0.0
                )
                if not math.isfinite(fallback):
                    fallback = 0.0
                rv = pd.Series(max(fallback, min_vol), index=close.index, dtype=float)
            else:
                rv = rv.fillna(min_vol).clip(lower=min_vol)
            rv.name = 'realized_vol'
            return rv.astype(float)

        log_returns = np.log(positive_prices / positive_prices.shift(1))
        log_returns = log_returns.where(dates == pd.Series(dates, index=close.index).shift(1))
        log_returns = log_returns.replace([np.inf, -np.inf], np.nan)
    else:
        log_returns = np.log(positive_prices / positive_prices.shift(1))
        log_returns = log_returns.replace([np.inf, -np.inf], np.nan)

    annualizer = math.sqrt(timeframe.bars_per_year)
    rv = log_returns.rolling(window=window, min_periods=window).std(ddof=1) * annualizer
    rv = rv.ffill().bfill()

    if rv.isna().all():
        valid_returns = log_returns.dropna()
        fallback = float(valid_returns.std(ddof=1)) * annualizer if len(valid_returns) >= 2 else 0.0
        if not math.isfinite(fallback):
            fallback = 0.0
        rv = pd.Series(max(fallback, min_vol), index=close.index, dtype=float)
    else:
        rv = rv.fillna(min_vol).clip(lower=min_vol)

    rv.name = 'realized_vol'
    return rv.astype(float)
