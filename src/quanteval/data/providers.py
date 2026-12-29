"""US market OHLCV data providers (yfinance, Alpaca REST v2, local Parquet/CSV)."""

from __future__ import annotations

import contextlib
import json
import os
import socket
import urllib.error
import urllib.parse
import urllib.request
import warnings
from collections.abc import Mapping
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from quanteval.data.resampler import filter_rth, resample_bars
from quanteval.exceptions import DataError
from quanteval.types import REQUIRED_OHLCV_COLUMNS, US_EASTERN, Timeframe, validate_ohlcv_frame

_TIMESTAMP_CANDIDATES: tuple[str, ...] = ('timestamp', 'time', 'datetime', 'date')


def _is_date_only_string(value: str | pd.Timestamp) -> bool:
    if not isinstance(value, str):
        return False
    stripped = value.strip()
    return len(stripped) <= 10 and 'T' not in stripped and ' ' not in stripped


def _parse_bound(
    value: str | pd.Timestamp | None,
    *,
    is_end: bool = False,
) -> pd.Timestamp | None:
    if value is None:
        return None
    try:
        ts = pd.Timestamp(value)
    except (TypeError, ValueError) as exc:
        raise DataError(f'Invalid timestamp bound {value!r}: {exc}') from exc
    if pd.isna(ts):
        raise DataError(f'Invalid timestamp bound {value!r}')
    if ts.tzinfo is None:
        ts = ts.tz_localize(US_EASTERN)
    else:
        ts = ts.tz_convert(US_EASTERN)
    if is_end and _is_date_only_string(value):
        ts = ts.replace(hour=23, minute=59, second=59, microsecond=999_999)
    return ts


def slice_ohlcv_frame(
    df: pd.DataFrame,
    start: str | pd.Timestamp | None = None,
    end: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Slice a US/Eastern OHLCV DataFrame inclusively by ``start`` and ``end``."""
    out = df
    start_ts = _parse_bound(start, is_end=False)
    end_ts = _parse_bound(end, is_end=True)
    if start_ts is not None:
        out = out.loc[out.index >= start_ts]
    if end_ts is not None:
        out = out.loc[out.index <= end_ts]
    return out.copy()


def _parse_timestamp_series(series: pd.Series, *, default_tz: str = US_EASTERN) -> pd.DatetimeIndex:
    if isinstance(series.dtype, pd.DatetimeTZDtype) or pd.api.types.is_datetime64_any_dtype(series):
        idx = pd.DatetimeIndex(series)
    else:
        numeric = pd.to_numeric(series, errors='coerce')
        if numeric.notna().all() and not numeric.empty:
            median_abs = float(numeric.abs().median())
            if median_abs >= 1e14:
                unit = 'ns'
            elif median_abs >= 1e11:
                unit = 'ms'
            else:
                unit = 's'
            idx = pd.DatetimeIndex(pd.to_datetime(numeric, unit=unit, utc=True))
        else:
            try:
                parsed = pd.to_datetime(series)
                if not pd.api.types.is_datetime64_any_dtype(parsed):
                    parsed = pd.to_datetime(series, utc=True)
                idx = pd.DatetimeIndex(parsed)
            except (TypeError, ValueError):
                try:
                    idx = pd.DatetimeIndex(pd.to_datetime(series, utc=True))
                except (TypeError, ValueError) as exc:
                    raise DataError(f'Could not parse timestamps from column: {exc}') from exc

    if idx.isna().any():
        raise DataError('Timestamp column contains unparseable or NaT values')

    if idx.tz is None:
        idx = idx.tz_localize(default_tz)
    else:
        idx = idx.tz_convert(US_EASTERN)
    idx = idx.as_unit('us')
    idx.name = 'timestamp'
    return idx


def load_ohlcv_file(path: str | Path, *, default_tz: str = US_EASTERN) -> pd.DataFrame:
    """Load a local Parquet or CSV file (including TradingView exports) into canonical OHLCV."""
    file_path = Path(path)
    if not file_path.exists() or not file_path.is_file():
        raise DataError(f'Market data file not found: {file_path}')

    suffix = file_path.suffix.lower()
    try:
        if suffix in {'.parquet', '.pq'}:
            raw = pd.read_parquet(file_path)
        elif suffix in {'.csv', '.txt'}:
            raw = pd.read_csv(file_path)
        else:
            raise DataError(f'Unsupported file extension {suffix!r} for {file_path}')
    except DataError:
        raise
    except Exception as exc:
        raise DataError(f'Failed to read market data file {file_path}: {exc}') from exc

    if raw.empty:
        raise DataError(f'Market data file is empty: {file_path}')

    frame = raw.copy()
    if isinstance(frame.index, pd.DatetimeIndex):
        index = frame.index
        if index.tz is None:
            index = index.tz_localize(default_tz)
        else:
            index = index.tz_convert(US_EASTERN)
        frame.index = index
    else:
        col_lookup = {str(col).strip().lower(): col for col in frame.columns}
        ts_col = next((col_lookup[c] for c in _TIMESTAMP_CANDIDATES if c in col_lookup), None)
        if ts_col is None:
            raise DataError(
                f'No timestamp column found in {file_path}; expected one of {_TIMESTAMP_CANDIDATES}'
            )
        frame.index = _parse_timestamp_series(frame[ts_col], default_tz=default_tz)
        frame = frame.drop(columns=[ts_col])

    normalized_cols: dict[str, list[Any]] = {}
    for col in frame.columns:
        key = str(col).strip().lower()
        normalized_cols.setdefault(key, []).append(col)

    if 'volume' not in normalized_cols and 'vol' in normalized_cols:
        normalized_cols['volume'] = normalized_cols['vol']

    selected: dict[str, pd.Series] = {}
    missing: list[str] = []
    for req in REQUIRED_OHLCV_COLUMNS:
        matches = normalized_cols.get(req, [])
        if not matches:
            missing.append(req)
        elif len(matches) > 1:
            raise DataError(f'Duplicate {req!r} columns in {file_path}: {matches}')
        else:
            selected[req] = frame[matches[0]]

    if missing:
        raise DataError(f'File {file_path} missing required OHLCV columns: {missing}')

    ohlcv = pd.DataFrame(selected, index=frame.index)
    return validate_ohlcv_frame(ohlcv, require_tz=True)[list(REQUIRED_OHLCV_COLUMNS)]


class YFinanceProvider:
    """US equity/ETF OHLCV provider backed by ``yfinance``."""

    name: str = 'yfinance'

    INTRADAY_LIMIT_DAYS: dict[Timeframe, int] = {
        Timeframe.M1: 7,
        Timeframe.M5: 60,
        Timeframe.H1: 730,
        Timeframe.H4: 730,
    }
    _DEFAULT_PERIODS: dict[Timeframe, str] = {
        Timeframe.M1: '7d',
        Timeframe.M5: '60d',
        Timeframe.H1: '730d',
        Timeframe.H4: '730d',
        Timeframe.D1: 'max',
    }

    def __init__(
        self,
        *,
        auto_adjust: bool = True,
        prepost: bool = False,
        rth_only: bool = True,
    ) -> None:
        self.auto_adjust = auto_adjust
        self.prepost = prepost
        self.rth_only = rth_only

    def _warn_if_intraday_limited(
        self,
        timeframe: Timeframe,
        start_ts: pd.Timestamp | None,
        end_ts: pd.Timestamp | None,
    ) -> None:
        limit_days = self.INTRADAY_LIMIT_DAYS.get(timeframe)
        if limit_days is None:
            return
        now_et = pd.Timestamp.now(tz=US_EASTERN)
        limit_delta = pd.Timedelta(days=limit_days)
        exceeds_span = (
            start_ts is not None and end_ts is not None and (end_ts - start_ts) > limit_delta
        )
        exceeds_lookback = start_ts is not None and (now_et - start_ts) > limit_delta
        if exceeds_span or exceeds_lookback:
            warnings.warn(
                f'yfinance {timeframe.value} intraday history is limited to ~{limit_days} days; '
                'requested range may be truncated or unavailable.',
                UserWarning,
                stacklevel=3,
            )

    def fetch(
        self,
        symbol: str,
        timeframe: Timeframe | str,
        start: str | pd.Timestamp | None = None,
        end: str | pd.Timestamp | None = None,
    ) -> pd.DataFrame:
        tf = Timeframe.parse(timeframe)
        sym = symbol.strip().upper()
        if not sym:
            raise DataError('Symbol must be non-empty')

        start_ts = _parse_bound(start, is_end=False)
        end_ts = _parse_bound(end, is_end=True)
        self._warn_if_intraday_limited(tf, start_ts, end_ts)

        kwargs: dict[str, Any] = {
            'interval': tf.yfinance_interval,
            'auto_adjust': self.auto_adjust,
            'prepost': self.prepost,
        }
        if start_ts is None and end_ts is None:
            kwargs['period'] = self._DEFAULT_PERIODS[tf]
        else:
            if start_ts is not None:
                kwargs['start'] = start_ts
            if end_ts is not None:
                kwargs['end'] = end_ts

        try:
            import yfinance as yf

            raw = yf.Ticker(sym).history(**kwargs)
        except Exception as exc:
            raise DataError(f'yfinance fetch failed for {sym} ({tf.value}): {exc}') from exc

        if raw is None or raw.empty:
            raise DataError(f'yfinance returned no bars for {sym} ({tf.value})')

        if isinstance(raw.columns, pd.MultiIndex):
            raw = raw.copy()
            raw.columns = [col[0] for col in raw.columns]

        df = validate_ohlcv_frame(raw, require_tz=True)[list(REQUIRED_OHLCV_COLUMNS)]

        if tf is Timeframe.H4:
            df = resample_bars(df, Timeframe.H4, rth_only=self.rth_only)
        elif tf.is_intraday and self.rth_only:
            df = filter_rth(df)
            if df.empty:
                raise DataError(f'No RTH bars returned by yfinance for {sym} ({tf.value})')

        return df


class AlpacaProvider:
    """US equities OHLCV provider using Alpaca Market Data REST v2 over stdlib urllib."""

    name: str = 'alpaca'

    _VALID_FEEDS: frozenset[str] = frozenset({'iex', 'sip'})
    _VALID_ADJUSTMENTS: frozenset[str] = frozenset({'split', 'all', 'raw'})
    _DEFAULT_LOOKBACK_DAYS: dict[Timeframe, int] = {
        Timeframe.M1: 7,
        Timeframe.M5: 60,
        Timeframe.H1: 180,
        Timeframe.H4: 365,
        Timeframe.D1: 365,
    }

    def __init__(
        self,
        *,
        api_key: str | None = None,
        api_secret: str | None = None,
        feed: str = 'sip',
        adjustment: str = 'split',
        rth_only: bool = True,
        base_url: str = 'https://data.alpaca.markets/v2',
        timeout: float = 30.0,
        limit: int = 10_000,
    ) -> None:
        if feed not in self._VALID_FEEDS:
            raise DataError(
                f'Invalid Alpaca feed {feed!r}; expected one of {sorted(self._VALID_FEEDS)}'
            )
        if adjustment not in self._VALID_ADJUSTMENTS:
            raise DataError(
                f'Invalid Alpaca adjustment {adjustment!r}; '
                f'expected one of {sorted(self._VALID_ADJUSTMENTS)}'
            )
        self.api_key = api_key
        self.api_secret = api_secret
        self.feed = feed
        self.adjustment = adjustment
        self.rth_only = rth_only
        self.base_url = base_url.rstrip('/')
        self.timeout = timeout
        self.limit = limit

    def _resolve_credentials(self) -> tuple[str, str]:
        key = self.api_key or os.environ.get('ALPACA_API_KEY')
        secret = self.api_secret or os.environ.get('ALPACA_API_SECRET')
        if not key or not secret:
            raise DataError(
                'Alpaca credentials missing: set ALPACA_API_KEY and ALPACA_API_SECRET '
                'environment variables or pass api_key and api_secret to AlpacaProvider.'
            )
        return key, secret

    def _request_page(self, url: str, headers: dict[str, str]) -> dict[str, Any]:
        req = urllib.request.Request(url, headers=headers, method='GET')
        orig_getaddrinfo = socket.getaddrinfo

        @contextlib.contextmanager
        def _prefer_ipv4():
            def _ipv4_first(host, port, family=0, *args, **kwargs):
                res = orig_getaddrinfo(host, port, family, *args, **kwargs)
                return sorted(res, key=lambda r: 0 if r[0] == socket.AF_INET else 1)

            socket.getaddrinfo = _ipv4_first  # type: ignore[assignment]
            try:
                yield
            finally:
                socket.getaddrinfo = orig_getaddrinfo

        try:
            with _prefer_ipv4():
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    body = resp.read().decode('utf-8')
        except urllib.error.HTTPError as exc:
            detail = ''
            try:
                detail = exc.read().decode('utf-8', errors='replace').strip()
            except Exception:
                detail = str(exc.reason)
            raise DataError(f'Alpaca API HTTP {exc.code}: {detail}') from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise DataError(f'Alpaca API request failed: {exc}') from exc

        try:
            payload = json.loads(body)
        except json.JSONDecodeError as exc:
            raise DataError(f'Alpaca API returned invalid JSON: {exc}') from exc

        if not isinstance(payload, dict):
            raise DataError('Alpaca API returned unexpected payload format')
        return payload

    def fetch(
        self,
        symbol: str,
        timeframe: Timeframe | str,
        start: str | pd.Timestamp | None = None,
        end: str | pd.Timestamp | None = None,
    ) -> pd.DataFrame:
        tf = Timeframe.parse(timeframe)
        sym = symbol.strip().upper()
        if not sym:
            raise DataError('Symbol must be non-empty')

        api_key, api_secret = self._resolve_credentials()
        headers = {
            'APCA-API-KEY-ID': api_key,
            'APCA-API-SECRET-KEY': api_secret,
            'Accept': 'application/json',
        }

        derive_from_30m = tf in (Timeframe.H1, Timeframe.H4) or (
            tf is Timeframe.D1 and self.rth_only
        )
        req_tf = '30Min' if derive_from_30m else tf.alpaca_timeframe
        params: dict[str, str] = {
            'timeframe': req_tf,
            'feed': self.feed,
            'adjustment': self.adjustment,
            'limit': str(self.limit),
        }
        start_ts = _parse_bound(start, is_end=False)
        end_ts = _parse_bound(end, is_end=True)
        if start_ts is None:
            anchor_end = end_ts if end_ts is not None else pd.Timestamp.now(tz=US_EASTERN)
            start_ts = anchor_end - pd.Timedelta(days=self._DEFAULT_LOOKBACK_DAYS[tf])

        endpoint = f'{self.base_url}/stocks/{urllib.parse.quote(sym)}/bars'

        def _fetch_all_pages(
            req_start: pd.Timestamp | None, req_end: pd.Timestamp | None
        ) -> list[dict[str, Any]]:
            page_params = dict(params)
            if req_start is not None:
                page_params['start'] = (
                    req_start.tz_convert('UTC').isoformat(timespec='seconds').replace('+00:00', 'Z')
                )
            if req_end is not None:
                page_params['end'] = (
                    req_end.tz_convert('UTC').isoformat(timespec='seconds').replace('+00:00', 'Z')
                )
            collected: list[dict[str, Any]] = []
            seen_tokens: set[str] = set()
            while True:
                url = f'{endpoint}?{urllib.parse.urlencode(page_params)}'
                payload = self._request_page(url, headers)
                collected.extend(payload.get('bars') or [])
                next_token = payload.get('next_page_token')
                if not next_token or next_token in seen_tokens:
                    break
                seen_tokens.add(next_token)
                page_params['page_token'] = next_token
            return collected

        try:
            bars = _fetch_all_pages(start_ts, end_ts)
        except DataError as exc:
            if self.feed == 'sip' and 'HTTP 403' in str(exc) and 'recent sip' in str(exc).lower():
                clamped_end = pd.Timestamp.now(tz='UTC') - pd.Timedelta(minutes=16)
                warnings.warn(
                    'Alpaca account does not permit recent SIP data (15-min free-tier delay); '
                    f'clamping end timestamp to {clamped_end.isoformat()}.',
                    UserWarning,
                    stacklevel=2,
                )
                bars = _fetch_all_pages(start_ts, clamped_end)
            else:
                raise

        if not bars:
            raise DataError(f'Alpaca returned no bars for {sym} ({tf.value})')

        raw = pd.DataFrame(
            {
                'open': [b['o'] for b in bars],
                'high': [b['h'] for b in bars],
                'low': [b['l'] for b in bars],
                'close': [b['c'] for b in bars],
                'volume': [b['v'] for b in bars],
            },
            index=pd.DatetimeIndex(pd.to_datetime([b['t'] for b in bars], utc=True)),
        )
        df = validate_ohlcv_frame(raw, require_tz=True)[list(REQUIRED_OHLCV_COLUMNS)]

        if derive_from_30m:
            df = resample_bars(df, tf, rth_only=self.rth_only)
        elif tf.is_intraday and self.rth_only:
            df = filter_rth(df)
            if df.empty:
                raise DataError(f'No RTH bars returned by Alpaca for {sym} ({tf.value})')

        return df

    def fetch_early_closes(
        self,
        start: str | date | pd.Timestamp,
        end: str | date | pd.Timestamp,
        *,
        trading_base_url: str = 'https://paper-api.alpaca.markets/v2',
    ) -> dict[date, str]:
        """Fetch early-close cutoffs (``close != '16:00'``) from Alpaca ``/v2/calendar``."""
        api_key, api_secret = self._resolve_credentials()
        start_str = (
            start.isoformat()
            if isinstance(start, date)
            else pd.Timestamp(start).strftime('%Y-%m-%d')
        )
        end_str = (
            end.isoformat() if isinstance(end, date) else pd.Timestamp(end).strftime('%Y-%m-%d')
        )
        url = (
            f'{trading_base_url.rstrip("/")}/calendar?'
            f'{urllib.parse.urlencode({"start": start_str, "end": end_str})}'
        )
        req = urllib.request.Request(
            url,
            headers={
                'APCA-API-KEY-ID': api_key,
                'APCA-API-SECRET-KEY': api_secret,
                'Accept': 'application/json',
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                payload = json.loads(resp.read().decode('utf-8'))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode('utf-8', errors='replace').strip()
            raise DataError(f'Alpaca calendar HTTP {exc.code}: {detail}') from exc
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            raise DataError(f'Alpaca calendar request failed: {exc}') from exc

        if not isinstance(payload, list):
            raise DataError('Alpaca calendar returned unexpected payload format')

        early: dict[date, str] = {}
        for item in payload:
            if not isinstance(item, dict):
                continue
            day_str = item.get('date')
            close_str = item.get('close')
            if isinstance(day_str, str) and isinstance(close_str, str) and close_str != '16:00':
                early[date.fromisoformat(day_str)] = close_str
        return early


class LocalFileProvider:
    """Local Parquet/CSV (including TradingView export) OHLCV provider."""

    name: str = 'local'

    def __init__(
        self,
        source: str | Path | Mapping[str | tuple[str, Timeframe | str], str | Path],
        *,
        default_tz: str = US_EASTERN,
    ) -> None:
        self.source = source
        self.default_tz = default_tz

    def _resolve_path(self, symbol: str, timeframe: Timeframe) -> Path:
        sym = symbol.strip().upper()

        if isinstance(self.source, Mapping):
            lookup_keys: list[str | tuple[str, Timeframe | str]] = [
                (sym, timeframe),
                (sym, timeframe.value),
                (symbol, timeframe),
                (symbol, timeframe.value),
                sym,
                symbol,
                sym.lower(),
            ]
            for key in lookup_keys:
                if key in self.source:
                    return Path(self.source[key])
            raise DataError(f'No local file mapping found for {sym} ({timeframe.value})')

        base = Path(self.source)
        if base.is_file():
            return base
        if not base.is_dir():
            raise DataError(f'Local data source does not exist: {base}')

        candidates = [
            base / sym / f'{timeframe.value}.parquet',
            base / sym / f'{timeframe.value}.csv',
            base / sym.lower() / f'{timeframe.value}.parquet',
            base / sym.lower() / f'{timeframe.value}.csv',
            base / f'{sym}_{timeframe.value}.parquet',
            base / f'{sym}_{timeframe.value}.csv',
            base / f'{sym.lower()}_{timeframe.value}.parquet',
            base / f'{sym.lower()}_{timeframe.value}.csv',
            base / f'{sym}-{timeframe.value}.parquet',
            base / f'{sym}-{timeframe.value}.csv',
            base / f'{sym}.parquet',
            base / f'{sym}.csv',
            base / f'{sym.lower()}.parquet',
            base / f'{sym.lower()}.csv',
        ]
        for candidate in candidates:
            if candidate.is_file():
                return candidate

        raise DataError(f'No local file found in {base} for {sym} ({timeframe.value})')

    def fetch(
        self,
        symbol: str,
        timeframe: Timeframe | str,
        start: str | pd.Timestamp | None = None,
        end: str | pd.Timestamp | None = None,
    ) -> pd.DataFrame:
        tf = Timeframe.parse(timeframe)
        path = self._resolve_path(symbol, tf)
        df = load_ohlcv_file(path, default_tz=self.default_tz)
        sliced = slice_ohlcv_frame(df, start=start, end=end)
        if sliced.empty:
            raise DataError(
                f'No bars in {path} for {symbol.strip().upper()} ({tf.value}) within requested range'
            )
        return sliced
