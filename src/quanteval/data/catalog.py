"""High-level data catalog facade wiring providers, Parquet cache, and RTH resampler."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from quanteval.contracts import MarketDataProvider
from quanteval.data.providers import (
    AlpacaProvider,
    YFinanceProvider,
    _is_date_only_string,
    _parse_bound,
    load_ohlcv_file,
    slice_ohlcv_frame,
)
from quanteval.data.resampler import filter_rth, resample_bars
from quanteval.data.store import ParquetBarStore
from quanteval.exceptions import DataError
from quanteval.types import Timeframe


def _provider_provenance(
    prov: MarketDataProvider | None,
    *,
    rth_only: bool,
) -> dict[str, Any]:
    meta: dict[str, Any] = {'rth_only': bool(rth_only)}
    if prov is not None:
        for attr in ('feed', 'adjustment'):
            val = getattr(prov, attr, None)
            if val is not None:
                meta[attr] = val
    return meta


def _provenance_compatible(cached: dict[str, Any], requested: dict[str, Any]) -> bool:
    if not cached:
        return not requested
    for key in ('feed', 'adjustment'):
        if key in requested and cached.get(key) != requested[key]:
            return False
    if cached.get('rth_only') is True and requested.get('rth_only') is False:
        return False
    return True


def _cache_covers_range(
    cached: pd.DataFrame,
    start: str | pd.Timestamp | None,
    end: str | pd.Timestamp | None,
) -> bool:
    if cached.empty:
        return False
    if start is not None:
        start_ts = _parse_bound(start, is_end=False)
        assert start_ts is not None
        if _is_date_only_string(start):
            if cached.index[0].date() > start_ts.date():
                return False
        elif cached.index[0] > start_ts:
            return False
    if end is not None:
        end_ts = _parse_bound(end, is_end=True)
        assert end_ts is not None
        if _is_date_only_string(end):
            if cached.index[-1].date() < end_ts.date():
                return False
        elif cached.index[-1] < end_ts:
            return False
    return True


class DataCatalog:
    """Unified facade over market data providers, Parquet caching, and RTH resampling."""

    def __init__(
        self,
        cache_dir: str | Path = './data_cache',
        *,
        providers: Mapping[str, MarketDataProvider] | None = None,
        default_provider: str = 'yfinance',
    ) -> None:
        self.store = ParquetBarStore(cache_dir)
        self.providers: dict[str, MarketDataProvider] = {
            'yfinance': YFinanceProvider(),
            'alpaca': AlpacaProvider(),
        }
        if providers:
            for name, prov in providers.items():
                self.providers[name.strip().lower()] = prov
        self.default_provider = default_provider.strip().lower()

    def register_provider(self, provider: MarketDataProvider, name: str | None = None) -> None:
        key = (name or provider.name).strip().lower()
        self.providers[key] = provider

    def get_provider(self, name: str | None = None) -> MarketDataProvider:
        key = (name or self.default_provider).strip().lower()
        if key not in self.providers:
            available = ', '.join(sorted(self.providers))
            raise DataError(f'Unknown data provider {key!r}. Available: {available}')
        return self.providers[key]

    def _find_finer_cached_timeframe(
        self,
        provider: str,
        symbol: str,
        target: Timeframe,
    ) -> Timeframe | None:
        candidates = [
            tf
            for tf in Timeframe
            if tf.minutes < target.minutes and self.store.exists(provider, symbol, tf)
        ]
        if not candidates:
            return None
        candidates.sort(key=lambda tf: tf.minutes, reverse=True)
        return candidates[0]

    def load_bars(
        self,
        symbol: str,
        timeframe: Timeframe | str,
        *,
        start: str | pd.Timestamp | None = None,
        end: str | pd.Timestamp | None = None,
        provider: str | None = None,
        refresh: bool = False,
        use_cache: bool = True,
        rth_only: bool = True,
        resample_from: Timeframe | str | None = None,
    ) -> pd.DataFrame:
        tf = Timeframe.parse(timeframe)
        sym = symbol.strip().upper()
        prov_name = (provider or self.default_provider).strip().lower()

        if resample_from is not None:
            base_df = self.load_bars(
                sym,
                resample_from,
                start=start,
                end=end,
                provider=prov_name,
                refresh=refresh,
                use_cache=use_cache,
                rth_only=rth_only,
            )
            return resample_bars(base_df, tf, rth_only=rth_only)

        prov_obj = self.providers.get(prov_name)
        req_prov = _provider_provenance(prov_obj, rth_only=rth_only)

        if use_cache and not refresh and self.store.exists(prov_name, sym, tf):
            cached_prov = self.store.read_provenance(prov_name, sym, tf)
            if _provenance_compatible(cached_prov, req_prov):
                cached = self.store.read(prov_name, sym, tf)
                if _cache_covers_range(cached, start, end):
                    sliced = slice_ohlcv_frame(cached, start=start, end=end)
                    if rth_only and tf.is_intraday:
                        sliced = filter_rth(sliced)
                    if not sliced.empty:
                        return sliced

        if prov_name not in self.providers and use_cache:
            finer_tf = self._find_finer_cached_timeframe(prov_name, sym, tf)
            if finer_tf is not None:
                finer_prov = self.store.read_provenance(prov_name, sym, finer_tf)
                if _provenance_compatible(finer_prov, req_prov):
                    finer_df = self.store.read(prov_name, sym, finer_tf)
                    if _cache_covers_range(finer_df, start, end):
                        sliced = slice_ohlcv_frame(finer_df, start=start, end=end)
                        if not sliced.empty:
                            return resample_bars(sliced, tf, rth_only=rth_only)

        prov = self.get_provider(prov_name)
        if isinstance(prov, AlpacaProvider) and prov.rth_only != rth_only:
            prov = AlpacaProvider(
                api_key=prov.api_key,
                api_secret=prov.api_secret,
                feed=prov.feed,
                adjustment=prov.adjustment,
                rth_only=rth_only,
                base_url=prov.base_url,
                timeout=prov.timeout,
                limit=prov.limit,
            )
        req_prov = _provider_provenance(prov, rth_only=rth_only)
        fetched = prov.fetch(sym, tf, start=start, end=end)
        if rth_only and tf.is_intraday:
            fetched = filter_rth(fetched)
            if fetched.empty:
                raise DataError(f'No RTH bars fetched for {sym} ({tf.value}) from {prov_name}')

        if use_cache:
            if refresh:
                self.store.write(prov_name, sym, tf, fetched, provenance=req_prov)
                stored = fetched
            else:
                stored = self.store.upsert(prov_name, sym, tf, fetched, provenance=req_prov)
            result = slice_ohlcv_frame(stored, start=start, end=end)
        else:
            result = slice_ohlcv_frame(fetched, start=start, end=end)

        if result.empty:
            raise DataError(f'No bars available for {sym} ({tf.value}) in requested date range')
        return result

    def load_multi_timeframe(
        self,
        symbol: str,
        timeframes: Sequence[Timeframe | str],
        *,
        start: str | pd.Timestamp | None = None,
        end: str | pd.Timestamp | None = None,
        provider: str | None = None,
        refresh: bool = False,
        use_cache: bool = True,
        rth_only: bool = True,
        derive_higher: bool = True,
    ) -> dict[Timeframe, pd.DataFrame]:
        if not timeframes:
            raise DataError('At least one timeframe must be specified')

        requested = list(dict.fromkeys(Timeframe.parse(tf) for tf in timeframes))
        ordered_by_size = sorted(requested, key=lambda tf: tf.minutes)

        frames: dict[Timeframe, pd.DataFrame] = {}
        base_tf = ordered_by_size[0]
        base_df = self.load_bars(
            symbol,
            base_tf,
            start=start,
            end=end,
            provider=provider,
            refresh=refresh,
            use_cache=use_cache,
            rth_only=rth_only,
        )
        frames[base_tf] = base_df

        for tf in ordered_by_size[1:]:
            if derive_higher:
                frames[tf] = resample_bars(base_df, tf, rth_only=rth_only)
            else:
                frames[tf] = self.load_bars(
                    symbol,
                    tf,
                    start=start,
                    end=end,
                    provider=provider,
                    refresh=refresh,
                    use_cache=use_cache,
                    rth_only=rth_only,
                )

        return {tf: frames[tf] for tf in requested}

    def import_file(
        self,
        path: str | Path,
        *,
        symbol: str,
        timeframe: Timeframe | str,
        provider: str = 'local',
        rth_only: bool = False,
    ) -> pd.DataFrame:
        tf = Timeframe.parse(timeframe)
        df = load_ohlcv_file(path)
        if rth_only and tf.is_intraday:
            df = filter_rth(df)
            if df.empty:
                raise DataError(f'No RTH bars found when importing {path}')
        return self.store.upsert(provider, symbol, tf, df, provenance={'rth_only': bool(rth_only)})

    def inspect_cache(
        self,
        *,
        provider: str | None = None,
        symbol: str | None = None,
        timeframe: Timeframe | str | None = None,
    ) -> list[dict[str, Any]]:
        entries = self.store.list_cached()
        prov_filter = provider.strip().lower() if provider is not None else None
        sym_filter = symbol.strip().upper() if symbol is not None else None
        tf_filter = Timeframe.parse(timeframe).value if timeframe is not None else None

        return [
            entry
            for entry in entries
            if (prov_filter is None or entry['provider'] == prov_filter)
            and (sym_filter is None or entry['symbol'] == sym_filter)
            and (tf_filter is None or entry['timeframe'] == tf_filter)
        ]

    def sync(
        self,
        *,
        provider: str | None = None,
        symbol: str | None = None,
        timeframe: Timeframe | str | None = None,
        end: str | pd.Timestamp | None = None,
        overlap_days: int = 1,
        split_rel_tol: float = 0.05,
        full_refresh_on_split: bool = False,
    ) -> list[dict[str, Any]]:
        """Incrementally pull new bars into existing cached Parquet datasets.

        For each matching cached dataset, fetches from the start of the last cached
        trading day (preserving stored provenance and all older history), checks
        overlapping timestamps for split/adjustment discontinuities, and upserts
        atomically into the Parquet cache.
        """
        if provider is not None:
            self.get_provider(provider)

        entries = self.inspect_cache(provider=provider, symbol=symbol, timeframe=timeframe)
        if provider is None:
            entries = [e for e in entries if e['provider'] in self.providers]

        end_ts = _parse_bound(end, is_end=True)
        results: list[dict[str, Any]] = []

        for entry in entries:
            prov_name = str(entry['provider'])
            sym = str(entry['symbol'])
            tf = Timeframe.parse(entry['timeframe'])

            existing = self.store.read(prov_name, sym, tf)
            if existing.empty:
                continue
            cached_prov = self.store.read_provenance(prov_name, sym, tf)
            rth_only = bool(cached_prov.get('rth_only', True))

            prov = self.get_provider(prov_name)
            if isinstance(prov, AlpacaProvider):
                feed = str(cached_prov.get('feed', prov.feed))
                adjustment = str(cached_prov.get('adjustment', prov.adjustment))
                if prov.feed != feed or prov.adjustment != adjustment or prov.rth_only != rth_only:
                    prov = AlpacaProvider(
                        api_key=prov.api_key,
                        api_secret=prov.api_secret,
                        feed=feed,
                        adjustment=adjustment,
                        rth_only=rth_only,
                        base_url=prov.base_url,
                        timeout=prov.timeout,
                        limit=prov.limit,
                    )
            req_prov = _provider_provenance(prov, rth_only=rth_only)

            before_rows = len(existing)
            old_end = existing.index[-1]
            if end_ts is not None and end_ts <= old_end:
                results.append(
                    {
                        'provider': prov_name,
                        'symbol': sym,
                        'timeframe': tf.value,
                        'status': 'up_to_date',
                        'rows_before': before_rows,
                        'rows_after': before_rows,
                        'added_rows': 0,
                        'old_end': old_end.isoformat(),
                        'new_end': old_end.isoformat(),
                        'provenance': req_prov,
                    }
                )
                continue

            overlap_start = old_end.normalize() - pd.Timedelta(days=max(overlap_days - 1, 0))
            try:
                fetched = prov.fetch(sym, tf, start=overlap_start, end=end)
            except DataError as exc:
                msg = str(exc).lower()
                if 'no bars' in msg or 'no rth bars' in msg:
                    results.append(
                        {
                            'provider': prov_name,
                            'symbol': sym,
                            'timeframe': tf.value,
                            'status': 'up_to_date',
                            'rows_before': before_rows,
                            'rows_after': before_rows,
                            'added_rows': 0,
                            'old_end': old_end.isoformat(),
                            'new_end': old_end.isoformat(),
                            'provenance': req_prov,
                        }
                    )
                    continue
                raise

            if rth_only and tf.is_intraday:
                fetched = filter_rth(fetched)
            if fetched.empty:
                results.append(
                    {
                        'provider': prov_name,
                        'symbol': sym,
                        'timeframe': tf.value,
                        'status': 'up_to_date',
                        'rows_before': before_rows,
                        'rows_after': before_rows,
                        'added_rows': 0,
                        'old_end': old_end.isoformat(),
                        'new_end': old_end.isoformat(),
                        'provenance': req_prov,
                    }
                )
                continue

            common = existing.index.intersection(fetched.index)
            split_detected = False
            max_rel_diff = 0.0
            if len(common) > 0:
                old_close = existing.loc[common, 'close']
                new_close = fetched.loc[common, 'close']
                rel = (new_close - old_close).abs() / old_close.replace(0.0, np.nan)
                rel_max = float(rel.max()) if not rel.empty else 0.0
                if np.isfinite(rel_max) and rel_max > split_rel_tol:
                    split_detected = True
                    max_rel_diff = rel_max

            if split_detected:
                if not full_refresh_on_split:
                    raise DataError(
                        f'Split or adjustment discontinuity detected for '
                        f'{prov_name}/{sym}/{tf.value} '
                        f'(overlap close diff {max_rel_diff * 100:.2f}% > '
                        f'{split_rel_tol * 100:.2f}%). '
                        'Re-run with full_refresh_on_split=True (--full-refresh-on-split) '
                        'or data fetch --refresh.'
                    )
                full_df = prov.fetch(sym, tf, start=existing.index[0].normalize(), end=end)
                if rth_only and tf.is_intraday:
                    full_df = filter_rth(full_df)
                self.store.write(prov_name, sym, tf, full_df, provenance=req_prov)
                new_end = full_df.index[-1]
                results.append(
                    {
                        'provider': prov_name,
                        'symbol': sym,
                        'timeframe': tf.value,
                        'status': 'rebuilt_split',
                        'rows_before': before_rows,
                        'rows_after': len(full_df),
                        'added_rows': len(full_df) - before_rows,
                        'old_end': old_end.isoformat(),
                        'new_end': new_end.isoformat(),
                        'provenance': req_prov,
                    }
                )
                continue

            stored = self.store.upsert(prov_name, sym, tf, fetched, provenance=req_prov)
            added_rows = len(stored) - before_rows
            new_end = stored.index[-1]
            changed = added_rows > 0 or new_end > old_end or not stored.equals(existing)
            results.append(
                {
                    'provider': prov_name,
                    'symbol': sym,
                    'timeframe': tf.value,
                    'status': 'updated' if changed else 'up_to_date',
                    'rows_before': before_rows,
                    'rows_after': len(stored),
                    'added_rows': added_rows,
                    'old_end': old_end.isoformat(),
                    'new_end': new_end.isoformat(),
                    'provenance': req_prov,
                }
            )

        return results
