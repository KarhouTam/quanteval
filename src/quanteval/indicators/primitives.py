"""Pine Script v6 mathematically exact vectorized indicator primitives."""

from __future__ import annotations

import math
from collections import deque
from typing import Any, Callable

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from quanteval.exceptions import DSLError
from quanteval.types import US_EASTERN

_PINE_EPS = 1e-10


def _validate_positive_int(value: Any, name: str, param_name: str = 'length') -> int:
    if isinstance(value, bool):
        raise DSLError(f"Indicator '{name}' parameter '{param_name}' must be a positive int")
    try:
        ival = int(value)
    except (TypeError, ValueError) as exc:
        raise DSLError(
            f"Indicator '{name}' parameter '{param_name}' must be an int, got {value!r}"
        ) from exc
    if ival < 1:
        raise DSLError(f"Indicator '{name}' parameter '{param_name}' must be >= 1, got {ival}")
    return ival


def _validate_non_negative_int(value: Any, name: str, param_name: str) -> int:
    if isinstance(value, bool):
        raise DSLError(f"Indicator '{name}' parameter '{param_name}' must be a non-negative int")
    try:
        ival = int(value)
    except (TypeError, ValueError) as exc:
        raise DSLError(
            f"Indicator '{name}' parameter '{param_name}' must be an int, got {value!r}"
        ) from exc
    if ival < 0:
        raise DSLError(f"Indicator '{name}' parameter '{param_name}' must be >= 0, got {ival}")
    return ival


def _to_float_series(value: pd.Series | float | int, index: pd.Index) -> pd.Series:
    if isinstance(value, pd.Series):
        return value.astype(float)
    return pd.Series(float(value), index=index, dtype=float)


def _to_bool_series(value: pd.Series | bool | int | float, index: pd.Index) -> pd.Series:
    if isinstance(value, pd.Series):
        return value.fillna(False).astype(bool)
    return pd.Series(bool(value), index=index, dtype=bool)


def _hlc3(data: pd.DataFrame) -> pd.Series:
    return (
        data['high'].astype(float) + data['low'].astype(float) + data['close'].astype(float)
    ) / 3.0


def _et_session_dates(index: pd.Index) -> pd.Series | None:
    if not isinstance(index, pd.DatetimeIndex):
        return None
    idx_et = index.tz_convert(US_EASTERN) if index.tz is not None else index
    return pd.Series(idx_et.normalize(), index=index)


def _et_session_minutes(index: pd.Index) -> np.ndarray:
    if not isinstance(index, pd.DatetimeIndex):
        return np.arange(len(index), dtype=float)
    idx_et = index.tz_convert(US_EASTERN) if index.tz is not None else index
    return (
        idx_et.hour.to_numpy(dtype=float) * 60.0
        + idx_et.minute.to_numpy(dtype=float)
        + idx_et.second.to_numpy(dtype=float) / 60.0
        - 570.0
    )


def _is_new_session_mask(index: pd.Index) -> np.ndarray:
    n = len(index)
    if n == 0:
        return np.zeros(0, dtype=bool)
    dates = _et_session_dates(index)
    if dates is None:
        mask = np.zeros(n, dtype=bool)
        mask[0] = True
        return mask
    return (dates != dates.shift(1)).to_numpy(dtype=bool)


# ---------------------------------------------------------------------------
# Moving Averages
# ---------------------------------------------------------------------------


def sma(source: pd.Series, length: int) -> pd.Series:
    """Simple Moving Average matching Pine ``ta.sma``."""
    n = _validate_positive_int(length, 'sma')
    return source.astype(float).rolling(n, min_periods=n).mean()


def ema(source: pd.Series, length: int) -> pd.Series:
    """Exponential Moving Average matching Pine ``ta.ema`` (SMA-seeded, alpha=2/(length+1))."""
    n = _validate_positive_int(length, 'ema')
    vals = source.astype(float).tolist()
    size = len(vals)
    out = np.full(size, np.nan, dtype=float)
    if size == 0:
        return pd.Series(out, index=source.index, dtype=float)

    alpha = 2.0 / (n + 1.0)
    seed_sum = 0.0
    seed_count = 0
    seeded = False
    last = math.nan

    for i, x in enumerate(vals):
        if x != x:
            continue
        if not seeded:
            seed_sum += x
            seed_count += 1
            if seed_count == n:
                last = seed_sum / n
                out[i] = last
                seeded = True
        else:
            last = last + alpha * (x - last)
            out[i] = last

    return pd.Series(out, index=source.index, dtype=float)


def rma(source: pd.Series, length: int) -> pd.Series:
    """Wilder Running Moving Average matching Pine ``ta.rma`` (SMA-seeded, alpha=1/length)."""
    n = _validate_positive_int(length, 'rma')
    vals = source.astype(float).tolist()
    size = len(vals)
    out = np.full(size, np.nan, dtype=float)
    if size == 0:
        return pd.Series(out, index=source.index, dtype=float)

    seed_sum = 0.0
    seed_count = 0
    seeded = False
    last = math.nan
    n_minus_1 = n - 1.0
    n_float = float(n)

    for i, x in enumerate(vals):
        if x != x:
            continue
        if not seeded:
            seed_sum += x
            seed_count += 1
            if seed_count == n:
                last = seed_sum / n_float
                out[i] = last
                seeded = True
        else:
            last = (last * n_minus_1 + x) / n_float
            out[i] = last

    return pd.Series(out, index=source.index, dtype=float)


def wma(source: pd.Series, length: int) -> pd.Series:
    """Weighted Moving Average matching Pine ``ta.wma`` (weights 1..length)."""
    n = _validate_positive_int(length, 'wma')
    arr = source.to_numpy(dtype=float, copy=False)
    size = len(arr)
    out = np.full(size, np.nan, dtype=float)
    if size < n:
        return pd.Series(out, index=source.index, dtype=float)

    weights = np.arange(1.0, n + 1.0, dtype=float)
    norm = n * (n + 1.0) / 2.0
    windows = sliding_window_view(arr, n)
    out[n - 1 :] = (windows @ weights) / norm
    return pd.Series(out, index=source.index, dtype=float)


def vwma(source: pd.Series, volume: pd.Series, length: int) -> pd.Series:
    """Volume-Weighted Moving Average matching Pine ``ta.vwma``."""
    n = _validate_positive_int(length, 'vwma')
    vol = volume.astype(float)
    denom = sma(vol, n).replace(0.0, np.nan)
    return sma(source.astype(float) * vol, n) / denom


def hma(source: pd.Series, length: int) -> pd.Series:
    """Hull Moving Average matching Pine ``ta.hma``."""
    n = _validate_positive_int(length, 'hma')
    half = max(1, n // 2)
    sqrt_n = max(1, int(math.sqrt(n)))
    raw = 2.0 * wma(source, half) - wma(source, n)
    return wma(raw, sqrt_n)


# ---------------------------------------------------------------------------
# Momentum & Oscillators
# ---------------------------------------------------------------------------


def rsi(source: pd.Series, length: int = 14) -> pd.Series:
    """Relative Strength Index matching Pine ``ta.rsi`` (Wilder RMA smoothing)."""
    n = _validate_positive_int(length, 'rsi')
    src = source.astype(float)
    diff = src.diff()
    up = diff.clip(lower=0.0)
    down = (-diff).clip(lower=0.0)

    rma_u = rma(up, n)
    rma_d = rma(down, n)

    u_arr = rma_u.to_numpy(dtype=float, copy=False)
    d_arr = rma_d.to_numpy(dtype=float, copy=False)
    valid = (~np.isnan(u_arr)) & (~np.isnan(d_arr))

    out = np.full(len(src), np.nan, dtype=float)
    with np.errstate(divide='ignore', invalid='ignore'):
        ratio = np.where(d_arr > _PINE_EPS, u_arr / d_arr, np.nan)
        val = 100.0 - 100.0 / (1.0 + ratio)
    val = np.where(u_arr <= _PINE_EPS, 0.0, val)
    val = np.where(d_arr <= _PINE_EPS, 100.0, val)
    out[valid] = val[valid]
    return pd.Series(out, index=source.index, dtype=float)


def macd(
    source: pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> dict[str, pd.Series]:
    """MACD matching Pine ``ta.macd`` (``hist = macd - signal``, NOT multiplied by 2)."""
    f_len = _validate_positive_int(fast, 'macd', 'fast')
    s_len = _validate_positive_int(slow, 'macd', 'slow')
    sig_len = _validate_positive_int(signal, 'macd', 'signal')

    fast_ema = ema(source, f_len)
    slow_ema = ema(source, s_len)
    macd_line = fast_ema - slow_ema
    signal_line = ema(macd_line, sig_len)
    hist = macd_line - signal_line
    return {'macd': macd_line, 'signal': signal_line, 'hist': hist}


def stoch(
    data: pd.DataFrame,
    k_length: int = 14,
    d_length: int = 3,
    smooth_k: int = 1,
    *,
    source: pd.Series | None = None,
) -> dict[str, pd.Series]:
    """Stochastic Oscillator matching Pine ``ta.stoch`` + SMA smoothing."""
    kl = _validate_positive_int(k_length, 'stoch', 'k_length')
    dl = _validate_positive_int(d_length, 'stoch', 'd_length')
    sk = _validate_positive_int(smooth_k, 'stoch', 'smooth_k')

    src = data['close'].astype(float) if source is None else source.astype(float)
    hmax = highest(data['high'], kl)
    lmin = lowest(data['low'], kl)
    denom = (hmax - lmin).replace(0.0, np.nan)
    raw_k = 100.0 * (src - lmin) / denom
    k_line = sma(raw_k, sk) if sk > 1 else raw_k
    d_line = sma(k_line, dl)
    return {'k': k_line, 'd': d_line}


def roc(source: pd.Series, length: int = 12) -> pd.Series:
    """Rate of Change matching Pine ``ta.roc`` (percentage)."""
    n = _validate_positive_int(length, 'roc')
    src = source.astype(float)
    prev = src.shift(n)
    return 100.0 * (src - prev) / prev.replace(0.0, np.nan)


def mom(source: pd.Series, length: int = 10) -> pd.Series:
    """Momentum matching Pine ``ta.mom``."""
    n = _validate_positive_int(length, 'mom')
    src = source.astype(float)
    return src - src.shift(n)


def cci(
    data_or_source: pd.DataFrame | pd.Series,
    length: int = 20,
    *,
    source: pd.Series | None = None,
) -> pd.Series:
    """Commodity Channel Index matching Pine ``ta.cci`` (MAD with 0.015 factor)."""
    n = _validate_positive_int(length, 'cci')
    if source is not None:
        src = source.astype(float)
    elif isinstance(data_or_source, pd.DataFrame):
        src = _hlc3(data_or_source)
    else:
        src = data_or_source.astype(float)

    mean = sma(src, n)
    arr = src.to_numpy(dtype=float, copy=False)
    mean_arr = mean.to_numpy(dtype=float, copy=False)
    size = len(arr)
    mdev_arr = np.full(size, np.nan, dtype=float)
    if size >= n:
        windows = sliding_window_view(arr, n)
        mdev_arr[n - 1 :] = np.mean(np.abs(windows - mean_arr[n - 1 :, None]), axis=1)

    mdev = pd.Series(mdev_arr, index=src.index, dtype=float)
    denom = (0.015 * mdev).replace(0.0, np.nan)
    return (src - mean) / denom


def mfi(
    data: pd.DataFrame,
    length: int = 14,
    *,
    source: pd.Series | None = None,
) -> pd.Series:
    """Money Flow Index matching Pine ``ta.mfi``."""
    n = _validate_positive_int(length, 'mfi')
    src = _hlc3(data) if source is None else source.astype(float)
    vol = data['volume'].astype(float)
    chg = src.diff()
    chg_na = chg.isna()

    raw_mf = vol * src
    pos_mf = pd.Series(
        np.where((~chg_na) & (chg <= _PINE_EPS), 0.0, raw_mf),
        index=src.index,
        dtype=float,
    )
    neg_mf = pd.Series(
        np.where((~chg_na) & (chg >= -_PINE_EPS), 0.0, raw_mf),
        index=src.index,
        dtype=float,
    )

    upper = pos_mf.rolling(n, min_periods=n).sum().to_numpy(dtype=float)
    lower = neg_mf.rolling(n, min_periods=n).sum().to_numpy(dtype=float)
    valid = (~np.isnan(upper)) & (~np.isnan(lower))

    upper = np.where(np.abs(upper) <= _PINE_EPS, 0.0, upper)
    lower = np.where(np.abs(lower) <= _PINE_EPS, 0.0, lower)

    out = np.full(len(src), np.nan, dtype=float)
    with np.errstate(divide='ignore', invalid='ignore'):
        val = np.where(lower == 0.0, 100.0, 100.0 - 100.0 / (1.0 + upper / lower))
    out[valid] = val[valid]
    return pd.Series(out, index=src.index, dtype=float)


def willr(data: pd.DataFrame, length: int = 14) -> pd.Series:
    """Williams %R matching Pine ``ta.wpr`` (range [-100, 0])."""
    n = _validate_positive_int(length, 'willr')
    hmax = highest(data['high'], n)
    lmin = lowest(data['low'], n)
    denom = (hmax - lmin).replace(0.0, np.nan)
    return 100.0 * (data['close'].astype(float) - hmax) / denom


# ---------------------------------------------------------------------------
# Volatility & Channels
# ---------------------------------------------------------------------------


def tr(data: pd.DataFrame, handle_na: bool = True) -> pd.Series:
    """True Range matching Pine ``ta.tr(handle_na)``."""
    high = data['high'].astype(float)
    low = data['low'].astype(float)
    prev_close = data['close'].astype(float).shift(1)

    hl = high - low
    hc = (high - prev_close).abs()
    lc = (low - prev_close).abs()
    result = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    if not handle_na:
        result = result.where(~prev_close.isna(), np.nan)
    return result.astype(float)


def atr(data: pd.DataFrame, length: int = 14) -> pd.Series:
    """Average True Range matching Pine ``ta.atr`` (``rma(tr(True), length)``)."""
    n = _validate_positive_int(length, 'atr')
    return rma(tr(data, handle_na=True), n)


def stdev(source: pd.Series, length: int = 20, *, ddof: int = 0) -> pd.Series:
    """Rolling standard deviation matching Pine ``ta.stdev`` (population ``ddof=0``)."""
    n = _validate_positive_int(length, 'stdev')
    var = source.astype(float).rolling(n, min_periods=n).var(ddof=ddof)
    return np.sqrt(var.clip(lower=0.0))


def bbands(
    source: pd.Series,
    length: int = 20,
    mult: float = 2.0,
) -> dict[str, pd.Series]:
    """Bollinger Bands matching Pine ``ta.bb`` (population ``ddof=0``)."""
    n = _validate_positive_int(length, 'bbands')
    m = float(mult)
    if m <= 0.0:
        raise DSLError(f"Indicator 'bbands' parameter 'mult' must be > 0, got {mult}")

    src = source.astype(float)
    basis = sma(src, n)
    dev = stdev(src, n, ddof=0) * m
    upper = basis + dev
    lower = basis - dev
    width = (upper - lower) / basis.replace(0.0, np.nan)
    pct_b = (src - lower) / (upper - lower).replace(0.0, np.nan)
    return {
        'upper': upper,
        'basis': basis,
        'lower': lower,
        'width': width,
        'pct_b': pct_b,
    }


def keltner(
    data: pd.DataFrame,
    length: int = 20,
    mult: float = 1.5,
    atr_length: int = 10,
    *,
    source: pd.Series | None = None,
) -> dict[str, pd.Series]:
    """Keltner Channels (EMA basis +/- ``mult * atr(atr_length)``)."""
    n = _validate_positive_int(length, 'keltner', 'length')
    an = _validate_positive_int(atr_length, 'keltner', 'atr_length')
    m = float(mult)
    if m <= 0.0:
        raise DSLError(f"Indicator 'keltner' parameter 'mult' must be > 0, got {mult}")

    src = data['close'].astype(float) if source is None else source.astype(float)
    basis = ema(src, n)
    band = m * atr(data, an)
    return {'upper': basis + band, 'basis': basis, 'lower': basis - band}


def donchian(data: pd.DataFrame, length: int = 20) -> dict[str, pd.Series]:
    """Donchian Channel (highest high, lowest low, and midpoint)."""
    n = _validate_positive_int(length, 'donchian')
    upper = highest(data['high'], n)
    lower = lowest(data['low'], n)
    mid = (upper + lower) / 2.0
    return {'upper': upper, 'mid': mid, 'lower': lower}


def supertrend(
    data: pd.DataFrame,
    factor: float = 3.0,
    atr_length: int = 10,
) -> dict[str, pd.Series]:
    """Supertrend matching Pine ``ta.supertrend`` (``direction``: -1 bullish, +1 bearish)."""
    an = _validate_positive_int(atr_length, 'supertrend', 'atr_length')
    fac = float(factor)
    if fac <= 0.0:
        raise DSLError(f"Indicator 'supertrend' parameter 'factor' must be > 0, got {factor}")

    hl2 = (data['high'].astype(float) + data['low'].astype(float)) / 2.0
    atr_s = atr(data, an)
    basic_upper = (hl2 + fac * atr_s).tolist()
    basic_lower = (hl2 - fac * atr_s).tolist()
    close_l = data['close'].astype(float).tolist()

    size = len(close_l)
    out_val = np.full(size, np.nan, dtype=float)
    out_dir = np.full(size, np.nan, dtype=float)

    started = False
    prev_upper = math.nan
    prev_lower = math.nan
    prev_st = math.nan

    for i in range(size):
        bu = basic_upper[i]
        bl = basic_lower[i]
        if bu != bu or bl != bl:
            continue

        if not started:
            upper = bu
            lower = bl
            direction = 1.0
            st = upper
            started = True
        else:
            prev_close = close_l[i - 1]
            lower = bl if (bl > prev_lower or prev_close < prev_lower) else prev_lower
            upper = bu if (bu < prev_upper or prev_close > prev_upper) else prev_upper

            if i < an:
                direction = 1.0
            elif prev_st == prev_upper:
                direction = -1.0 if close_l[i] > upper else 1.0
            else:
                direction = 1.0 if close_l[i] < lower else -1.0

            st = lower if direction == -1.0 else upper

        prev_upper = upper
        prev_lower = lower
        prev_st = st
        out_val[i] = st
        out_dir[i] = direction

    return {
        'value': pd.Series(out_val, index=data.index, dtype=float),
        'direction': pd.Series(out_dir, index=data.index, dtype=float),
    }


def adx(
    data: pd.DataFrame,
    length: int = 14,
    *,
    adx_smoothing: int | None = None,
) -> dict[str, pd.Series]:
    """ADX / DMI matching Pine ``ta.dmi`` using Wilder ``rma``."""
    di_len = _validate_positive_int(length, 'adx', 'length')
    smooth_len = (
        di_len if adx_smoothing is None else _validate_positive_int(adx_smoothing, 'adx', 'smooth')
    )

    up = data['high'].astype(float).diff()
    down = -data['low'].astype(float).diff()
    input_na = up.isna() | down.isna()

    plus_dm = pd.Series(
        np.where(input_na, np.nan, np.where((up - down > _PINE_EPS) & (up > _PINE_EPS), up, 0.0)),
        index=data.index,
        dtype=float,
    )
    minus_dm = pd.Series(
        np.where(
            input_na, np.nan, np.where((down - up > _PINE_EPS) & (down > _PINE_EPS), down, 0.0)
        ),
        index=data.index,
        dtype=float,
    )

    tr_rma = rma(tr(data, handle_na=False), di_len)
    valid_tr = tr_rma.where(tr_rma != 0.0, np.nan)
    plus_di = 100.0 * rma(plus_dm, di_len) / valid_tr
    minus_di = 100.0 * rma(minus_dm, di_len) / valid_tr

    di_sum = plus_di + minus_di
    denom = di_sum.where(di_sum != 0.0, 1.0)
    dx = (plus_di - minus_di).abs() / denom
    dx = dx.where(~(plus_di.isna() | minus_di.isna()), np.nan)
    adx_val = rma(dx, smooth_len) * 100.0
    return {'adx': adx_val, 'plus_di': plus_di, 'minus_di': minus_di}


# ---------------------------------------------------------------------------
# Volume
# ---------------------------------------------------------------------------


def vwap(data: pd.DataFrame, source: pd.Series | None = None) -> pd.Series:
    """Session-resetting daily US/Eastern VWAP matching Pine ``ta.vwap``."""
    src = _hlc3(data) if source is None else source.astype(float)
    vol = data['volume'].astype(float)

    valid = ~src.isna()
    vol_eff = vol.where(valid, 0.0)
    pv_eff = (src * vol).where(valid, 0.0)

    if isinstance(data.index, pd.DatetimeIndex):
        idx_et = data.index.tz_convert(US_EASTERN) if data.index.tz is not None else data.index
        session_key = idx_et.normalize()
        cum_pv = pv_eff.groupby(session_key).cumsum()
        cum_vol = vol_eff.groupby(session_key).cumsum()
    else:
        cum_pv = pv_eff.cumsum()
        cum_vol = vol_eff.cumsum()

    res = cum_pv / cum_vol.replace(0.0, np.nan)
    return res.where(valid, np.nan).astype(float)


def obv(data: pd.DataFrame) -> pd.Series:
    """On-Balance Volume."""
    diff = data['close'].astype(float).diff()
    sign = np.sign(diff).fillna(0.0)
    return (sign * data['volume'].astype(float)).cumsum().astype(float)


def rel_vol(data: pd.DataFrame, length: int = 20) -> pd.Series:
    """Relative volume: ``volume / sma(volume, length)``."""
    n = _validate_positive_int(length, 'rel_vol')
    vol = data['volume'].astype(float)
    return vol / sma(vol, n).replace(0.0, np.nan)


# ---------------------------------------------------------------------------
# Rolling & Signal Operations
# ---------------------------------------------------------------------------


def highest(source: pd.Series, length: int = 20) -> pd.Series:
    """Rolling maximum matching Pine ``ta.highest``."""
    n = _validate_positive_int(length, 'highest')
    return source.astype(float).rolling(n, min_periods=n).max()


def lowest(source: pd.Series, length: int = 20) -> pd.Series:
    """Rolling minimum matching Pine ``ta.lowest``."""
    n = _validate_positive_int(length, 'lowest')
    return source.astype(float).rolling(n, min_periods=n).min()


def change(source: pd.Series, length: int = 1) -> pd.Series:
    """Difference from ``length`` bars ago matching Pine ``ta.change``."""
    n = _validate_positive_int(length, 'change')
    src = source.astype(float)
    return src - src.shift(n)


def shift(source: pd.Series, periods: int = 1) -> pd.Series:
    """Lag series by ``periods`` bars (Pine ``source[periods]``)."""
    p = _validate_non_negative_int(periods, 'shift', 'periods')
    return source.shift(p)


def crossover(a: pd.Series, b: pd.Series | float | int) -> pd.Series:
    """True when ``a`` crosses strictly above ``b`` matching Pine ``ta.crossover``."""
    a_s = a.astype(float)
    b_s = _to_float_series(b, a_s.index)
    res = (a_s > b_s) & (a_s.shift(1) <= b_s.shift(1))
    return res.fillna(False).astype(bool)


def crossunder(a: pd.Series, b: pd.Series | float | int) -> pd.Series:
    """True when ``a`` crosses strictly below ``b`` matching Pine ``ta.crossunder``."""
    a_s = a.astype(float)
    b_s = _to_float_series(b, a_s.index)
    res = (a_s < b_s) & (a_s.shift(1) >= b_s.shift(1))
    return res.fillna(False).astype(bool)


def rising(source: pd.Series, length: int = 2) -> pd.Series:
    """True if ``source`` has been strictly rising for ``length`` consecutive bars."""
    n = _validate_positive_int(length, 'rising')
    src = source.astype(float)
    step_up = (src - src.shift(1)) > _PINE_EPS
    res = step_up.astype(int).rolling(n, min_periods=n).sum() == n
    return res.fillna(False).astype(bool)


def falling(source: pd.Series, length: int = 2) -> pd.Series:
    """True if ``source`` has been strictly falling for ``length`` consecutive bars."""
    n = _validate_positive_int(length, 'falling')
    src = source.astype(float)
    step_down = (src.shift(1) - src) > _PINE_EPS
    res = step_down.astype(int).rolling(n, min_periods=n).sum() == n
    return res.fillna(False).astype(bool)


def barssince(cond: pd.Series) -> pd.Series:
    """Number of bars since ``cond`` was last true matching Pine ``ta.barssince``."""
    flags = cond.fillna(False).astype(bool).tolist()
    out = np.full(len(flags), np.nan, dtype=float)
    counter = -1
    for i, flag in enumerate(flags):
        if flag:
            counter = 0
        elif counter >= 0:
            counter += 1
        if counter >= 0:
            out[i] = float(counter)
    return pd.Series(out, index=cond.index, dtype=float)


def valuewhen(cond: pd.Series, source: pd.Series, occurrence: int = 0) -> pd.Series:
    """Value of ``source`` at the ``occurrence``-th most recent bar where ``cond`` was true."""
    occ = _validate_non_negative_int(occurrence, 'valuewhen', 'occurrence')
    flags = cond.fillna(False).astype(bool).tolist()
    vals = source.astype(float).tolist()
    out = np.full(len(flags), np.nan, dtype=float)
    ring: deque[float] = deque(maxlen=occ + 1)
    for i, (flag, val) in enumerate(zip(flags, vals, strict=True)):
        if flag:
            ring.append(val)
        if len(ring) == occ + 1:
            out[i] = ring[0]
    return pd.Series(out, index=source.index, dtype=float)


def zscore(source: pd.Series, length: int = 20) -> pd.Series:
    """Rolling population z-score ``(source - sma) / stdev(ddof=0)``."""
    n = _validate_positive_int(length, 'zscore')
    src = source.astype(float)
    mean = sma(src, n)
    sd = stdev(src, n, ddof=0).replace(0.0, np.nan)
    return (src - mean) / sd


def percentile_rank(source: pd.Series, length: int = 20) -> pd.Series:
    """Percent rank in [0, 100] matching Pine ``ta.percentrank(source, length)``."""
    n = _validate_positive_int(length, 'percentile_rank')
    arr = source.to_numpy(dtype=float, copy=False)
    size = len(arr)
    out = np.full(size, np.nan, dtype=float)
    if size <= n:
        return pd.Series(out, index=source.index, dtype=float)

    windows = sliding_window_view(arr, n + 1)
    prev = windows[:, :-1]
    curr = windows[:, -1:]
    valid_curr = ~np.isnan(curr[:, 0])
    le_mask = (~np.isnan(prev)) & ((prev <= curr) | ((prev - curr) <= _PINE_EPS))
    pct = le_mask.sum(axis=1) * (100.0 / n)
    out[n:] = np.where(valid_curr, pct, np.nan)
    return pd.Series(out, index=source.index, dtype=float)


def linreg(source: pd.Series, length: int = 20, offset: int = 0) -> pd.Series:
    """Linear regression value matching Pine ``ta.linreg(source, length, offset)``."""
    n = _validate_positive_int(length, 'linreg', 'length')
    off = int(offset)
    arr = source.to_numpy(dtype=float, copy=False)
    size = len(arr)
    out = np.full(size, np.nan, dtype=float)
    if size < n:
        return pd.Series(out, index=source.index, dtype=float)
    if n == 1:
        if off == 0:
            return pd.Series(arr.copy(), index=source.index, dtype=float)
        return pd.Series(out, index=source.index, dtype=float)

    x = np.arange(1.0, n + 1.0, dtype=float)
    sum_x = float(x.sum())
    denom = n * float((x * x).sum()) - sum_x * sum_x
    windows = sliding_window_view(arr, n)
    sum_y = windows.sum(axis=1)
    sum_xy = windows @ x
    slope = (n * sum_xy - sum_x * sum_y) / denom
    average = sum_y / n
    intercept = average - slope * sum_x / n + slope
    out[n - 1 :] = intercept + slope * (n - 1 - off)
    return pd.Series(out, index=source.index, dtype=float)


# ---------------------------------------------------------------------------
# Intraday Session & Time-of-Day Primitives
# ---------------------------------------------------------------------------


def session_open(data: pd.DataFrame, source: pd.Series | None = None) -> pd.Series:
    """First bar value of ``source`` for each America/New_York trading day."""
    src = data['open'].astype(float) if source is None else source.astype(float)
    size = len(src)
    if size == 0:
        return pd.Series(np.empty(0, dtype=float), index=data.index, dtype=float)
    is_new = _is_new_session_mask(data.index)
    arr = src.to_numpy(dtype=float, copy=False)
    first_pos = np.maximum.accumulate(np.where(is_new, np.arange(size), 0))
    return pd.Series(arr[first_pos], index=data.index, dtype=float)


def session_high(data: pd.DataFrame, source: pd.Series | None = None) -> pd.Series:
    """Causal daily-resetting running maximum of ``source``."""
    src = data['high'].astype(float) if source is None else source.astype(float)
    vals = src.tolist()
    size = len(vals)
    out = np.full(size, np.nan, dtype=float)
    is_new = _is_new_session_mask(data.index)
    cur = math.nan
    for i, x in enumerate(vals):
        if is_new[i]:
            cur = x
        elif cur != cur:
            cur = x
        elif x == x and x > cur:
            cur = x
        out[i] = cur
    return pd.Series(out, index=data.index, dtype=float)


def session_low(data: pd.DataFrame, source: pd.Series | None = None) -> pd.Series:
    """Causal daily-resetting running minimum of ``source``."""
    src = data['low'].astype(float) if source is None else source.astype(float)
    vals = src.tolist()
    size = len(vals)
    out = np.full(size, np.nan, dtype=float)
    is_new = _is_new_session_mask(data.index)
    cur = math.nan
    for i, x in enumerate(vals):
        if is_new[i]:
            cur = x
        elif cur != cur:
            cur = x
        elif x == x and x < cur:
            cur = x
        out[i] = cur
    return pd.Series(out, index=data.index, dtype=float)


def session_cumsum(data: pd.DataFrame, source: pd.Series) -> pd.Series:
    """Causal daily-resetting cumulative sum of ``source`` (NaN treated as 0.0)."""
    src = source.astype(float).fillna(0.0)
    dates = _et_session_dates(data.index)
    if dates is not None:
        return src.groupby(dates).cumsum().astype(float)
    return src.cumsum().astype(float)


def opening_range(data: pd.DataFrame, minutes: int = 15) -> dict[str, pd.Series]:
    """Timeframe-agnostic US/Eastern Opening Range for ``0 <= session_minute < minutes``."""
    m = float(_validate_positive_int(minutes, 'opening_range', 'minutes'))
    highs = data['high'].astype(float).tolist()
    lows = data['low'].astype(float).tolist()
    size = len(highs)
    is_new = _is_new_session_mask(data.index)
    mins = _et_session_minutes(data.index)

    out_hi = np.full(size, np.nan, dtype=float)
    out_lo = np.full(size, np.nan, dtype=float)
    out_mid = np.full(size, np.nan, dtype=float)
    out_wid = np.full(size, np.nan, dtype=float)
    out_rdy = np.zeros(size, dtype=float)

    cur_hi = math.nan
    cur_lo = math.nan
    has_bar = False

    for i in range(size):
        if is_new[i]:
            cur_hi = math.nan
            cur_lo = math.nan
            has_bar = False
        sm = float(mins[i])
        if 0.0 <= sm < m:
            h_val = highs[i]
            l_val = lows[i]
            if not has_bar:
                cur_hi = h_val
                cur_lo = l_val
                has_bar = True
            else:
                if h_val == h_val and (cur_hi != cur_hi or h_val > cur_hi):
                    cur_hi = h_val
                if l_val == l_val and (cur_lo != cur_lo or l_val < cur_lo):
                    cur_lo = l_val
        if has_bar:
            out_hi[i] = cur_hi
            out_lo[i] = cur_lo
            out_mid[i] = (cur_hi + cur_lo) * 0.5
            out_wid[i] = cur_hi - cur_lo
            if sm >= m:
                out_rdy[i] = 1.0

    return {
        'high': pd.Series(out_hi, index=data.index, dtype=float),
        'low': pd.Series(out_lo, index=data.index, dtype=float),
        'mid': pd.Series(out_mid, index=data.index, dtype=float),
        'width': pd.Series(out_wid, index=data.index, dtype=float),
        'ready': pd.Series(out_rdy, index=data.index, dtype=float),
    }


def tod_avg(data: pd.DataFrame, source: pd.Series, days: int = 14) -> pd.Series:
    """Strictly causal time-of-day rolling mean keyed by US/Eastern session minute."""
    n = _validate_positive_int(days, 'tod_avg', 'days')
    vals = source.astype(float).tolist()
    size = len(vals)
    out = np.full(size, np.nan, dtype=float)
    mins = _et_session_minutes(data.index)
    buckets: dict[int, deque[float]] = {}

    for i, x in enumerate(vals):
        bucket_key = int(round(float(mins[i])))
        buf = buckets.get(bucket_key)
        if buf is None:
            buf = deque(maxlen=n)
            buckets[bucket_key] = buf
        if len(buf) >= n:
            out[i] = sum(buf) / len(buf)
        if math.isfinite(x):
            buf.append(x)

    return pd.Series(out, index=data.index, dtype=float)


# ---------------------------------------------------------------------------
# Built-in Dispatch Table
# ---------------------------------------------------------------------------


def _resolve_source(data: pd.DataFrame, args: dict[str, Any], default: str = 'close') -> pd.Series:
    raw = args.get('source')
    if raw is None:
        if default == 'hlc3':
            return _hlc3(data)
        if default == 'hl2':
            return (data['high'].astype(float) + data['low'].astype(float)) / 2.0
        return data[default].astype(float)
    if isinstance(raw, pd.Series):
        return raw.astype(float)
    if isinstance(raw, str):
        key = raw.lower()
        if key == 'hl2':
            return (data['high'].astype(float) + data['low'].astype(float)) / 2.0
        if key == 'hlc3':
            return _hlc3(data)
        if key == 'ohlc4':
            return (
                data['open'].astype(float)
                + data['high'].astype(float)
                + data['low'].astype(float)
                + data['close'].astype(float)
            ) / 4.0
        if key in data.columns:
            return data[key].astype(float)
        raise DSLError(f"Unknown series source '{raw}'")
    return _to_float_series(raw, data.index)


def _scalar_arg(args: dict[str, Any], key: str, default: Any = None) -> Any:
    val = args.get(key, default)
    if isinstance(val, pd.Series):
        raise DSLError(
            f"Scalar argument '{key}' cannot be a dynamic Series; pass a literal or ParamSpec"
        )
    return val


BuiltinAdapter = Callable[[pd.DataFrame, dict[str, Any]], pd.Series | dict[str, pd.Series]]

BUILTIN_INDICATORS: dict[str, BuiltinAdapter] = {
    # Moving averages
    'sma': lambda d, a: sma(_resolve_source(d, a), _scalar_arg(a, 'length', 20)),
    'ema': lambda d, a: ema(_resolve_source(d, a), _scalar_arg(a, 'length', 20)),
    'wma': lambda d, a: wma(_resolve_source(d, a), _scalar_arg(a, 'length', 20)),
    'rma': lambda d, a: rma(_resolve_source(d, a), _scalar_arg(a, 'length', 14)),
    'vwma': lambda d, a: vwma(_resolve_source(d, a), d['volume'], _scalar_arg(a, 'length', 20)),
    'hma': lambda d, a: hma(_resolve_source(d, a), _scalar_arg(a, 'length', 20)),
    # Momentum / oscillators
    'rsi': lambda d, a: rsi(_resolve_source(d, a), _scalar_arg(a, 'length', 14)),
    'macd': lambda d, a: macd(
        _resolve_source(d, a),
        fast=_scalar_arg(a, 'fast', 12),
        slow=_scalar_arg(a, 'slow', 26),
        signal=_scalar_arg(a, 'signal', 9),
    ),
    'stoch': lambda d, a: stoch(
        d,
        k_length=_scalar_arg(a, 'k_length', 14),
        d_length=_scalar_arg(a, 'd_length', 3),
        smooth_k=_scalar_arg(a, 'smooth_k', 1),
        source=_resolve_source(d, a) if 'source' in a else None,
    ),
    'roc': lambda d, a: roc(_resolve_source(d, a), _scalar_arg(a, 'length', 12)),
    'mom': lambda d, a: mom(_resolve_source(d, a), _scalar_arg(a, 'length', 10)),
    'cci': lambda d, a: cci(
        d,
        _scalar_arg(a, 'length', 20),
        source=_resolve_source(d, a, default='hlc3') if 'source' in a else None,
    ),
    'mfi': lambda d, a: mfi(
        d,
        _scalar_arg(a, 'length', 14),
        source=_resolve_source(d, a, default='hlc3') if 'source' in a else None,
    ),
    'willr': lambda d, a: willr(d, _scalar_arg(a, 'length', 14)),
    # Volatility / channels
    'tr': lambda d, a: tr(d, handle_na=bool(_scalar_arg(a, 'handle_na', True))),
    'atr': lambda d, a: atr(d, _scalar_arg(a, 'length', 14)),
    'stdev': lambda d, a: stdev(_resolve_source(d, a), _scalar_arg(a, 'length', 20)),
    'bbands': lambda d, a: bbands(
        _resolve_source(d, a),
        length=_scalar_arg(a, 'length', 20),
        mult=_scalar_arg(a, 'mult', 2.0),
    ),
    'keltner': lambda d, a: keltner(
        d,
        length=_scalar_arg(a, 'length', 20),
        mult=_scalar_arg(a, 'mult', 1.5),
        atr_length=_scalar_arg(a, 'atr_length', 10),
        source=_resolve_source(d, a) if 'source' in a else None,
    ),
    'donchian': lambda d, a: donchian(d, _scalar_arg(a, 'length', 20)),
    'supertrend': lambda d, a: supertrend(
        d,
        factor=_scalar_arg(a, 'factor', 3.0),
        atr_length=_scalar_arg(a, 'atr_length', 10),
    ),
    'adx': lambda d, a: adx(
        d,
        length=_scalar_arg(a, 'length', 14),
        adx_smoothing=_scalar_arg(a, 'adx_smoothing', None),
    ),
    # Volume
    'vwap': lambda d, a: vwap(
        d, source=_resolve_source(d, a, default='hlc3') if 'source' in a else None
    ),
    'obv': lambda d, a: obv(d),
    'rel_vol': lambda d, a: rel_vol(d, _scalar_arg(a, 'length', 20)),
    # Rolling / signal ops
    'highest': lambda d, a: highest(
        _resolve_source(d, a, default='high'), _scalar_arg(a, 'length', 20)
    ),
    'lowest': lambda d, a: lowest(
        _resolve_source(d, a, default='low'), _scalar_arg(a, 'length', 20)
    ),
    'change': lambda d, a: change(_resolve_source(d, a), _scalar_arg(a, 'length', 1)),
    'shift': lambda d, a: shift(_resolve_source(d, a), _scalar_arg(a, 'periods', 1)),
    'crossover': lambda d, a: crossover(
        _to_float_series(a['a'], d.index), _to_float_series(a['b'], d.index)
    ),
    'crossunder': lambda d, a: crossunder(
        _to_float_series(a['a'], d.index), _to_float_series(a['b'], d.index)
    ),
    'rising': lambda d, a: rising(_resolve_source(d, a), _scalar_arg(a, 'length', 2)),
    'falling': lambda d, a: falling(_resolve_source(d, a), _scalar_arg(a, 'length', 2)),
    'barssince': lambda d, a: barssince(_to_bool_series(a['cond'], d.index)),
    'valuewhen': lambda d, a: valuewhen(
        _to_bool_series(a['cond'], d.index),
        _resolve_source(d, a),
        _scalar_arg(a, 'occurrence', 0),
    ),
    'zscore': lambda d, a: zscore(_resolve_source(d, a), _scalar_arg(a, 'length', 20)),
    'percentile_rank': lambda d, a: percentile_rank(
        _resolve_source(d, a), _scalar_arg(a, 'length', 20)
    ),
    'linreg': lambda d, a: linreg(
        _resolve_source(d, a),
        length=_scalar_arg(a, 'length', 20),
        offset=_scalar_arg(a, 'offset', 0),
    ),
    # Intraday session & time-of-day primitives
    'session_open': lambda d, a: session_open(
        d, source=_resolve_source(d, a, default='open') if 'source' in a else None
    ),
    'session_high': lambda d, a: session_high(
        d, source=_resolve_source(d, a, default='high') if 'source' in a else None
    ),
    'session_low': lambda d, a: session_low(
        d, source=_resolve_source(d, a, default='low') if 'source' in a else None
    ),
    'session_cumsum': lambda d, a: session_cumsum(
        d,
        _resolve_source(d, {'source': a['source']}),
    ),
    'opening_range': lambda d, a: opening_range(d, minutes=_scalar_arg(a, 'minutes', 15)),
    'tod_avg': lambda d, a: tod_avg(
        d,
        _resolve_source(d, {'source': a['source']}),
        days=_scalar_arg(a, 'days', 14),
    ),
}


def call_builtin_indicator(
    name: str,
    data: pd.DataFrame,
    args: dict[str, Any],
    output: str | None = None,
) -> pd.Series:
    """Invoke a built-in indicator by name and return a single Series."""
    key = name.strip().lower()
    if key not in BUILTIN_INDICATORS:
        raise DSLError(f"Unknown built-in indicator '{name}'")

    try:
        result = BUILTIN_INDICATORS[key](data, args)
    except KeyError as exc:
        raise DSLError(f"Missing required argument {exc} for indicator '{name}'") from exc

    if isinstance(result, dict):
        if output is None:
            return next(iter(result.values()))
        if output not in result:
            available = ', '.join(result.keys())
            raise DSLError(
                f"Unknown output '{output}' for indicator '{name}'. Available: {available}"
            )
        return result[output]

    if output is not None:
        raise DSLError(
            f"Single-output indicator '{name}' does not support output selection '{output}'"
        )
    return result
