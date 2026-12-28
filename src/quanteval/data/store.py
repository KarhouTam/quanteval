"""Local Parquet bar cache with atomic writes, upserts, and range slicing."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pandas as pd

from quanteval.data.providers import slice_ohlcv_frame
from quanteval.exceptions import DataError
from quanteval.types import REQUIRED_OHLCV_COLUMNS, Timeframe, validate_ohlcv_frame


def _sanitize_segment(value: str, label: str) -> str:
    cleaned = value.strip()
    if not cleaned or '/' in cleaned or '\\' in cleaned or '..' in cleaned:
        raise DataError(f'Invalid {label} name for cache path: {value!r}')
    return cleaned


class ParquetBarStore:
    """Canonical Parquet bar store at ``cache_dir / provider / symbol / {tf}.parquet``."""

    def __init__(self, cache_dir: str | Path = './data_cache') -> None:
        self.cache_dir = Path(cache_dir)

    def path_for(self, provider: str, symbol: str, timeframe: Timeframe | str) -> Path:
        tf = Timeframe.parse(timeframe)
        prov = _sanitize_segment(provider.lower(), 'provider')
        sym = _sanitize_segment(symbol.upper(), 'symbol')
        return self.cache_dir / prov / sym / f'{tf.value}.parquet'

    def exists(self, provider: str, symbol: str, timeframe: Timeframe | str) -> bool:
        return self.path_for(provider, symbol, timeframe).is_file()

    def read(self, provider: str, symbol: str, timeframe: Timeframe | str) -> pd.DataFrame:
        path = self.path_for(provider, symbol, timeframe)
        if not path.is_file():
            tf = Timeframe.parse(timeframe)
            raise DataError(f'No cached bars for {provider}/{symbol.upper()}/{tf.value}')
        try:
            raw = pd.read_parquet(path)
        except Exception as exc:
            raise DataError(f'Failed reading cached Parquet file {path}: {exc}') from exc
        return validate_ohlcv_frame(raw, require_tz=True)[list(REQUIRED_OHLCV_COLUMNS)]

    def write(
        self,
        provider: str,
        symbol: str,
        timeframe: Timeframe | str,
        df: pd.DataFrame,
    ) -> Path:
        cleaned = validate_ohlcv_frame(df, require_tz=True)[list(REQUIRED_OHLCV_COLUMNS)]
        path = self.path_for(provider, symbol, timeframe)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix('.parquet.tmp')
        try:
            cleaned.to_parquet(tmp_path, engine='pyarrow')
            os.replace(tmp_path, path)
        except Exception as exc:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise DataError(f'Failed writing Parquet cache {path}: {exc}') from exc
        return path

    def upsert(
        self,
        provider: str,
        symbol: str,
        timeframe: Timeframe | str,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        incoming = validate_ohlcv_frame(df, require_tz=True)[list(REQUIRED_OHLCV_COLUMNS)]
        if self.exists(provider, symbol, timeframe):
            existing = self.read(provider, symbol, timeframe)
            combined = pd.concat([existing, incoming], axis=0)
            combined = combined[~combined.index.duplicated(keep='last')].sort_index()
            merged = validate_ohlcv_frame(combined, require_tz=True)[list(REQUIRED_OHLCV_COLUMNS)]
        else:
            merged = incoming
        self.write(provider, symbol, timeframe, merged)
        return merged

    def slice(
        self,
        provider: str,
        symbol: str,
        timeframe: Timeframe | str,
        start: str | pd.Timestamp | None = None,
        end: str | pd.Timestamp | None = None,
    ) -> pd.DataFrame:
        df = self.read(provider, symbol, timeframe)
        return slice_ohlcv_frame(df, start=start, end=end)

    def list_cached(self) -> list[dict[str, Any]]:
        if not self.cache_dir.exists():
            return []
        entries: list[dict[str, Any]] = []
        for parquet_path in sorted(self.cache_dir.glob('*/*/*.parquet')):
            try:
                tf = Timeframe.parse(parquet_path.stem)
            except DataError:
                continue
            provider = parquet_path.parent.parent.name
            symbol = parquet_path.parent.name
            try:
                df = self.read(provider, symbol, tf)
            except DataError:
                continue
            entries.append(
                {
                    'provider': provider,
                    'symbol': symbol,
                    'timeframe': tf.value,
                    'rows': len(df),
                    'start': df.index[0].isoformat() if not df.empty else None,
                    'end': df.index[-1].isoformat() if not df.empty else None,
                    'path': str(parquet_path),
                    'size_bytes': parquet_path.stat().st_size,
                }
            )
        return entries

    def clear(
        self,
        *,
        provider: str | None = None,
        symbol: str | None = None,
        timeframe: Timeframe | str | None = None,
    ) -> int:
        if not self.cache_dir.exists():
            return 0

        prov_filter = _sanitize_segment(provider.lower(), 'provider') if provider else None
        sym_filter = _sanitize_segment(symbol.upper(), 'symbol') if symbol else None
        tf_filter = Timeframe.parse(timeframe).value if timeframe is not None else None

        removed = 0
        for parquet_path in list(self.cache_dir.glob('*/*/*.parquet')):
            p_name = parquet_path.parent.parent.name
            s_name = parquet_path.parent.name
            t_name = parquet_path.stem
            if prov_filter is not None and p_name != prov_filter:
                continue
            if sym_filter is not None and s_name != sym_filter:
                continue
            if tf_filter is not None and t_name != tf_filter:
                continue
            parquet_path.unlink()
            removed += 1

            for parent in (parquet_path.parent, parquet_path.parent.parent):
                if parent != self.cache_dir and parent.exists() and not any(parent.iterdir()):
                    parent.rmdir()

        return removed
