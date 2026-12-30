"""Unit tests for QuantEval v2.0 data layer."""

from __future__ import annotations

import io
import json
import urllib.error
import urllib.parse
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from quanteval.contracts import MarketDataProvider
from quanteval.data import (
    AlpacaProvider,
    DataCatalog,
    LocalFileProvider,
    ParquetBarStore,
    YFinanceProvider,
    filter_rth,
    infer_timeframe,
    load_ohlcv_file,
    resample_bars,
)
from quanteval.exceptions import DataError
from quanteval.types import US_EASTERN, Timeframe


def test_filter_rth_keeps_only_regular_session():
    timestamps = pd.DatetimeIndex(
        [
            '2025-01-06 08:00:00',
            '2025-01-06 09:29:00',
            '2025-01-06 09:30:00',
            '2025-01-06 15:59:00',
            '2025-01-06 16:00:00',
            '2025-01-06 17:30:00',
        ],
        tz=US_EASTERN,
    )
    df = pd.DataFrame(
        {
            'open': [100.0] * 6,
            'high': [101.0] * 6,
            'low': [99.0] * 6,
            'close': [100.5] * 6,
            'volume': [1000.0] * 6,
        },
        index=timestamps,
    )
    filtered = filter_rth(df)
    assert [ts.strftime('%H:%M') for ts in filtered.index] == ['09:30', '15:59']


def test_resample_1m_to_canonical_rth_timeframes(qqq_1m_bars):
    m5 = resample_bars(qqq_1m_bars, Timeframe.M5)
    h1 = resample_bars(qqq_1m_bars, Timeframe.H1)
    h4 = resample_bars(qqq_1m_bars, Timeframe.H4)
    d1 = resample_bars(qqq_1m_bars, Timeframe.D1)

    assert len(m5) == 3 * 78
    assert len(h1) == 3 * 7
    assert len(h4) == 3 * 2
    assert len(d1) == 3

    day1 = '2025-01-06'
    assert [ts.strftime('%H:%M') for ts in h1.loc[day1].index] == [
        '09:30',
        '10:30',
        '11:30',
        '12:30',
        '13:30',
        '14:30',
        '15:30',
    ]
    assert [ts.strftime('%H:%M') for ts in h4.loc[day1].index] == ['09:30', '13:30']
    assert [ts.strftime('%H:%M') for ts in d1.index] == ['09:30', '09:30', '09:30']

    first_4h_src = qqq_1m_bars.loc['2025-01-06 09:30':'2025-01-06 13:29']
    second_4h_src = qqq_1m_bars.loc['2025-01-06 13:30':'2025-01-06 15:59']
    first_4h = h4.loc[pd.Timestamp('2025-01-06 09:30', tz=US_EASTERN)]
    second_4h = h4.loc[pd.Timestamp('2025-01-06 13:30', tz=US_EASTERN)]

    assert first_4h['open'] == pytest.approx(first_4h_src['open'].iloc[0])
    assert first_4h['high'] == pytest.approx(first_4h_src['high'].max())
    assert first_4h['low'] == pytest.approx(first_4h_src['low'].min())
    assert first_4h['close'] == pytest.approx(first_4h_src['close'].iloc[-1])
    assert first_4h['volume'] == pytest.approx(first_4h_src['volume'].sum())

    assert second_4h['open'] == pytest.approx(second_4h_src['open'].iloc[0])
    assert second_4h['close'] == pytest.approx(second_4h_src['close'].iloc[-1])
    assert second_4h['volume'] == pytest.approx(second_4h_src['volume'].sum())

    pd.testing.assert_frame_equal(resample_bars(h1, Timeframe.H4), h4)
    pd.testing.assert_frame_equal(resample_bars(h4, Timeframe.D1), d1)
    pd.testing.assert_frame_equal(resample_bars(m5, Timeframe.H1), h1)
    assert infer_timeframe(m5) is Timeframe.M5
    assert infer_timeframe(h1) is Timeframe.H1
    assert infer_timeframe(h4) is Timeframe.H4
    assert infer_timeframe(d1) is Timeframe.D1


def test_resample_across_dst_and_eth_separation():
    timestamps = [
        day.replace(hour=9, minute=30) + pd.Timedelta(minutes=5 * i)
        for day in pd.bdate_range('2025-03-06', periods=4, tz=US_EASTERN)
        for i in range(78)
    ]
    n = len(timestamps)
    dst_bars = pd.DataFrame(
        {
            'open': [500.0 + i * 0.1 for i in range(n)],
            'high': [501.0 + i * 0.1 for i in range(n)],
            'low': [499.0 + i * 0.1 for i in range(n)],
            'close': [500.5 + i * 0.1 for i in range(n)],
            'volume': [10_000.0] * n,
        },
        index=pd.DatetimeIndex(timestamps, name='timestamp'),
    )
    h1 = resample_bars(dst_bars, Timeframe.H1)
    h4 = resample_bars(dst_bars, Timeframe.H4)
    for _, group in h1.groupby(h1.index.date):
        assert [ts.strftime('%H:%M') for ts in group.index] == [
            '09:30',
            '10:30',
            '11:30',
            '12:30',
            '13:30',
            '14:30',
            '15:30',
        ]
    for _, group in h4.groupby(h4.index.date):
        assert [ts.strftime('%H:%M') for ts in group.index] == ['09:30', '13:30']

    eth_idx = pd.DatetimeIndex(
        [
            '2025-01-06 08:00',
            '2025-01-06 09:30',
            '2025-01-06 10:00',
            '2025-01-06 15:30',
            '2025-01-06 16:00',
        ],
        tz=US_EASTERN,
    )
    eth_df = pd.DataFrame(
        {
            'open': [10.0, 20.0, 21.0, 30.0, 40.0],
            'high': [11.0, 22.0, 23.0, 31.0, 41.0],
            'low': [9.0, 19.0, 20.0, 29.0, 39.0],
            'close': [10.5, 21.0, 22.0, 30.5, 40.5],
            'volume': [100.0, 200.0, 300.0, 400.0, 500.0],
        },
        index=eth_idx,
    )
    eth_h1 = resample_bars(eth_df, Timeframe.H1, rth_only=False)
    assert [ts.strftime('%H:%M') for ts in eth_h1.index] == ['08:00', '09:30', '15:30', '16:00']
    assert eth_h1.loc[pd.Timestamp('2025-01-06 15:30', tz=US_EASTERN), 'volume'] == 400.0
    assert eth_h1.loc[pd.Timestamp('2025-01-06 16:00', tz=US_EASTERN), 'volume'] == 500.0


def test_resample_rejects_finer_target_from_coarser_source(qqq_5m_bars, qqq_1d_bars):
    h1 = resample_bars(qqq_5m_bars, Timeframe.H1)
    h4 = resample_bars(h1, Timeframe.H4)

    with pytest.raises(DataError, match='coarser'):
        resample_bars(qqq_5m_bars, Timeframe.M1)
    with pytest.raises(DataError, match='coarser'):
        resample_bars(h1, Timeframe.M5)
    with pytest.raises(DataError, match='coarser'):
        resample_bars(h4, Timeframe.H1)
    with pytest.raises(DataError, match='coarser'):
        resample_bars(qqq_1d_bars, Timeframe.H4)


def test_local_file_provider_tradingview_csv_formats_and_parquet(tmp_path):
    ts_utc_s = [
        int(pd.Timestamp('2025-01-06 09:30', tz=US_EASTERN).timestamp()),
        int(pd.Timestamp('2025-01-06 10:30', tz=US_EASTERN).timestamp()),
    ]
    tv_sec_csv = tmp_path / 'QQQ_1h.csv'
    tv_sec_csv.write_text(
        'time,Open,High,Low,Close,Volume,Plot\n'
        f'{ts_utc_s[0]},510.0,512.0,509.0,511.5,120000,\n'
        f'{ts_utc_s[1]},511.5,513.0,511.0,512.5,130000,510.2\n',
        encoding='utf-8',
    )
    tv_ms_csv = tmp_path / 'tv_ms.csv'
    tv_ms_csv.write_text(
        'timestamp,open,high,low,close,VOL\n'
        f'{ts_utc_s[0] * 1000},510.0,512.0,509.0,511.5,120000\n'
        f'{ts_utc_s[1] * 1000},511.5,513.0,511.0,512.5,130000\n',
        encoding='utf-8',
    )
    tv_iso_csv = tmp_path / 'tv_iso.csv'
    tv_iso_csv.write_text(
        'Date,OPEN,HIGH,LOW,CLOSE,VOLUME\n'
        '2025-03-07T09:30:00-05:00,500.0,505.0,499.0,504.0,100000\n'
        '2025-03-10T09:30:00-04:00,504.0,508.0,502.0,507.0,110000\n',
        encoding='utf-8',
    )

    df_sec = load_ohlcv_file(tv_sec_csv)
    df_ms = load_ohlcv_file(tv_ms_csv)
    df_iso = load_ohlcv_file(tv_iso_csv)

    pd.testing.assert_frame_equal(df_sec, df_ms)
    assert list(df_sec.columns) == ['open', 'high', 'low', 'close', 'volume']
    assert str(df_sec.index.tz) == US_EASTERN
    assert df_sec.index[0] == pd.Timestamp('2025-01-06 09:30', tz=US_EASTERN)
    assert [ts.strftime('%Y-%m-%d %H:%M') for ts in df_iso.index] == [
        '2025-03-07 09:30',
        '2025-03-10 09:30',
    ]

    pq_path = tmp_path / 'SPY.parquet'
    df_sec.to_parquet(pq_path)

    dir_provider = LocalFileProvider(tmp_path)
    assert isinstance(dir_provider, MarketDataProvider)
    loaded_dir = dir_provider.fetch('QQQ', Timeframe.H1)
    pd.testing.assert_frame_equal(loaded_dir, df_sec)
    loaded_pq = dir_provider.fetch('SPY', Timeframe.H1, start='2025-01-06 10:00')
    assert len(loaded_pq) == 1

    map_provider = LocalFileProvider({('QQQ', Timeframe.H1): tv_ms_csv})
    pd.testing.assert_frame_equal(map_provider.fetch('QQQ', Timeframe.H1), df_ms)

    single_provider = LocalFileProvider(tv_iso_csv)
    pd.testing.assert_frame_equal(single_provider.fetch('ANY', Timeframe.D1), df_iso)

    bad_csv = tmp_path / 'missing_col.csv'
    bad_csv.write_text('time,open,high,low\n1736173800,1,2,0.5\n', encoding='utf-8')
    with pytest.raises(DataError, match='missing required'):
        load_ohlcv_file(bad_csv)


def test_parquet_bar_store_upsert_slice_list_and_clear(tmp_path, qqq_5m_bars):
    store = ParquetBarStore(tmp_path)
    first_chunk = qqq_5m_bars.iloc[:80]
    second_chunk = qqq_5m_bars.iloc[60:140].copy()
    second_chunk.iloc[0, second_chunk.columns.get_loc('close')] = 999.5

    expected_path = tmp_path / 'yfinance' / 'QQQ' / '5m.parquet'
    written = store.write('yfinance', 'qqq', Timeframe.M5, first_chunk)
    assert written == expected_path
    assert store.exists('yfinance', 'QQQ', Timeframe.M5)

    merged = store.upsert('yfinance', 'QQQ', Timeframe.M5, second_chunk.iloc[::-1])
    assert len(merged) == 140
    assert merged.index.is_monotonic_increasing
    assert not merged.index.duplicated().any()
    assert merged.loc[second_chunk.index[0], 'close'] == pytest.approx(999.5)

    reloaded = store.read('yfinance', 'QQQ', Timeframe.M5)
    pd.testing.assert_frame_equal(reloaded, merged)

    day_slice = store.slice('yfinance', 'QQQ', Timeframe.M5, start='2025-01-06', end='2025-01-06')
    assert len(day_slice) == 78
    assert all(ts.strftime('%Y-%m-%d') == '2025-01-06' for ts in day_slice.index)

    entries = store.list_cached()
    assert len(entries) == 1
    assert entries[0]['provider'] == 'yfinance'
    assert entries[0]['symbol'] == 'QQQ'
    assert entries[0]['timeframe'] == '5m'
    assert entries[0]['rows'] == 140

    assert store.clear(provider='yfinance', symbol='QQQ', timeframe=Timeframe.M5) == 1
    assert store.list_cached() == []
    with pytest.raises(DataError):
        store.read('yfinance', 'QQQ', Timeframe.M5)


def test_alpaca_provider_pagination_resample_and_errors(monkeypatch, qqq_5m_bars):
    h1_bars = resample_bars(qqq_5m_bars, Timeframe.H1).iloc[:14]
    records = [
        {
            't': ts.tz_convert('UTC').isoformat().replace('+00:00', 'Z'),
            'o': float(row['open']),
            'h': float(row['high']),
            'l': float(row['low']),
            'c': float(row['close']),
            'v': float(row['volume']),
        }
        for ts, row in h1_bars.iterrows()
    ]
    pages = [
        {'bars': records[:7], 'symbol': 'QQQ', 'next_page_token': 'page-2'},
        {'bars': records[7:], 'symbol': 'QQQ', 'next_page_token': None},
    ]
    seen_urls: list[str] = []

    def fake_urlopen(req, timeout=30.0):
        seen_urls.append(req.full_url)
        assert req.get_header('Apca-api-key-id') == 'test-key'
        assert req.get_header('Apca-api-secret-key') == 'test-secret'
        page = pages[len(seen_urls) - 1]
        resp = MagicMock()
        resp.read.return_value = json.dumps(page).encode('utf-8')
        resp.__enter__.return_value = resp
        resp.__exit__.return_value = None
        return resp

    provider = AlpacaProvider(
        api_key='test-key',
        api_secret='test-secret',
        feed='sip',
        adjustment='all',
    )
    assert isinstance(provider, MarketDataProvider)

    with patch('urllib.request.urlopen', side_effect=fake_urlopen):
        h4 = provider.fetch('QQQ', Timeframe.H4, start='2025-01-06', end='2025-01-07')

    assert len(seen_urls) == 2
    q1 = urllib.parse.parse_qs(urllib.parse.urlparse(seen_urls[0]).query)
    q2 = urllib.parse.parse_qs(urllib.parse.urlparse(seen_urls[1]).query)
    assert q1['timeframe'] == ['30Min']
    assert q1['feed'] == ['sip']
    assert q1['adjustment'] == ['all']
    assert q2['page_token'] == ['page-2']
    assert len(h4) == 4
    assert [ts.strftime('%H:%M') for ts in h4.index] == ['09:30', '13:30', '09:30', '13:30']

    monkeypatch.delenv('ALPACA_API_KEY', raising=False)
    monkeypatch.delenv('ALPACA_API_SECRET', raising=False)
    with pytest.raises(DataError, match='ALPACA_API_KEY'):
        AlpacaProvider().fetch('QQQ', Timeframe.M5)

    http_err = urllib.error.HTTPError(
        url='https://data.alpaca.markets/v2/stocks/QQQ/bars',
        code=403,
        msg='Forbidden',
        hdrs=None,
        fp=io.BytesIO(b'{"message": "forbidden"}'),
    )
    with patch('urllib.request.urlopen', side_effect=http_err):
        with pytest.raises(DataError, match='HTTP 403'):
            provider.fetch('QQQ', Timeframe.M5)


def test_yfinance_provider_mock_4h_resample_and_intraday_warning(qqq_5m_bars):
    h1_bars = resample_bars(qqq_5m_bars, Timeframe.H1).iloc[:14]
    yf_raw = h1_bars.rename(columns=str.title)
    yf_raw['Dividends'] = 0.0
    yf_raw['Stock Splits'] = 0.0

    mock_ticker = MagicMock()
    mock_ticker.history.return_value = yf_raw

    provider = YFinanceProvider()
    assert isinstance(provider, MarketDataProvider)

    with patch('yfinance.Ticker', return_value=mock_ticker) as ticker_cls:
        with pytest.warns(UserWarning, match='730 days'):
            h4 = provider.fetch('qqq', Timeframe.H4, start='2020-01-01', end='2025-01-07')

    ticker_cls.assert_called_once_with('QQQ')
    assert mock_ticker.history.call_args.kwargs['interval'] == '60m'
    assert list(h4.columns) == ['open', 'high', 'low', 'close', 'volume']
    assert len(h4) == 4
    assert [ts.strftime('%H:%M') for ts in h4.index] == ['09:30', '13:30', '09:30', '13:30']

    mock_ticker.history.return_value = h1_bars.rename(columns=str.title)
    with patch('yfinance.Ticker', return_value=mock_ticker):
        with pytest.warns(UserWarning, match='7 days'):
            provider.fetch('QQQ', Timeframe.M1, start='2025-01-01', end='2025-01-20')

    mock_ticker.history.return_value = pd.DataFrame()
    with patch('yfinance.Ticker', return_value=mock_ticker):
        with pytest.raises(DataError, match='no bars'):
            provider.fetch('QQQ', Timeframe.D1)


def test_data_catalog_cache_multi_timeframe_and_import(tmp_path, qqq_5m_bars):
    calls: list[tuple[str, Timeframe]] = []

    class StubProvider:
        name = 'stub'

        def fetch(self, symbol, timeframe, start=None, end=None):
            tf = Timeframe.parse(timeframe)
            calls.append((symbol, tf))
            return qqq_5m_bars if tf is Timeframe.M5 else resample_bars(qqq_5m_bars, tf)

    catalog = DataCatalog(
        tmp_path / 'cache',
        providers={'stub': StubProvider()},
        default_provider='stub',
    )

    mtf = catalog.load_multi_timeframe(
        'QQQ',
        [Timeframe.M5, Timeframe.H1, Timeframe.H4, Timeframe.D1],
        start='2025-01-06',
        end='2025-01-10',
    )
    assert calls == [('QQQ', Timeframe.M5)]
    assert set(mtf.keys()) == {Timeframe.M5, Timeframe.H1, Timeframe.H4, Timeframe.D1}
    assert len(mtf[Timeframe.M5]) == 5 * 78
    assert len(mtf[Timeframe.H1]) == 5 * 7
    assert len(mtf[Timeframe.H4]) == 5 * 2
    assert len(mtf[Timeframe.D1]) == 5

    cached_5m = catalog.load_bars('QQQ', Timeframe.M5, start='2025-01-06', end='2025-01-08')
    assert len(calls) == 1
    assert len(cached_5m) == 3 * 78

    refreshed = catalog.load_bars(
        'QQQ', Timeframe.M5, start='2025-01-06', end='2025-01-08', refresh=True
    )
    assert len(calls) == 2
    assert len(refreshed) == 3 * 78

    derived_4h = catalog.load_bars(
        'QQQ',
        Timeframe.H4,
        start='2025-01-06',
        end='2025-01-08',
        resample_from=Timeframe.M5,
    )
    assert len(calls) == 2
    assert len(derived_4h) == 3 * 2

    csv_path = tmp_path / 'imported_qqq.csv'
    export_df = qqq_5m_bars.iloc[: 2 * 78].copy()
    export_df.insert(0, 'time', [int(ts.timestamp()) for ts in export_df.index])
    export_df.to_csv(csv_path, index=False)

    imported = catalog.import_file(csv_path, symbol='SPY', timeframe=Timeframe.M5)
    assert len(imported) == 2 * 78

    local_mtf = catalog.load_multi_timeframe(
        'SPY',
        [Timeframe.M5, Timeframe.H1, Timeframe.H4],
        provider='local',
    )
    assert len(local_mtf[Timeframe.H1]) == 2 * 7
    assert len(local_mtf[Timeframe.H4]) == 2 * 2

    inspected = catalog.inspect_cache(provider='local', symbol='SPY')
    assert len(inspected) == 1
    assert inspected[0]['rows'] == 2 * 78


def test_alpaca_sip_default_0930_anchoring_and_cache_provenance(tmp_path, qqq_5m_bars):
    assert AlpacaProvider().feed == 'sip'

    two_days = qqq_5m_bars.iloc[: 2 * 78]
    m30_df = (
        two_days.resample('30min', origin='start_day')
        .agg({'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last', 'volume': 'sum'})
        .dropna()
    )
    records = [
        {
            't': ts.tz_convert('UTC').isoformat().replace('+00:00', 'Z'),
            'o': float(row['open']),
            'h': float(row['high']),
            'l': float(row['low']),
            'c': float(row['close']),
            'v': float(row['volume']),
        }
        for ts, row in m30_df.iterrows()
    ]
    seen_queries: list[dict[str, list[str]]] = []

    def fake_urlopen(req, timeout=30.0):
        seen_queries.append(urllib.parse.parse_qs(urllib.parse.urlparse(req.full_url).query))
        resp = MagicMock()
        resp.read.return_value = json.dumps({'bars': records, 'next_page_token': None}).encode()
        resp.__enter__.return_value = resp
        resp.__exit__.return_value = None
        return resp

    prov = AlpacaProvider(api_key='k', api_secret='s', rth_only=True)
    with patch('urllib.request.urlopen', side_effect=fake_urlopen):
        h1 = prov.fetch('QQQ', Timeframe.H1)
        d1 = prov.fetch('QQQ', Timeframe.D1, start='2025-01-06', end='2025-01-07')

    assert seen_queries[0]['timeframe'] == ['30Min']
    assert seen_queries[0]['feed'] == ['sip']
    assert 'start' in seen_queries[0]
    assert 'end' not in seen_queries[0]
    assert len(h1) == 14
    assert [ts.strftime('%H:%M') for ts in h1.index[:7]] == [
        '09:30',
        '10:30',
        '11:30',
        '12:30',
        '13:30',
        '14:30',
        '15:30',
    ]
    assert seen_queries[1]['timeframe'] == ['30Min']
    assert len(d1) == 2
    assert all(ts.strftime('%H:%M') == '09:30' for ts in d1.index)

    retry_queries: list[dict[str, list[str]]] = []

    def fake_free_tier_urlopen(req, timeout=30.0):
        retry_queries.append(urllib.parse.parse_qs(urllib.parse.urlparse(req.full_url).query))
        if len(retry_queries) == 1:
            raise urllib.error.HTTPError(
                url=req.full_url,
                code=403,
                msg='Forbidden',
                hdrs=None,
                fp=io.BytesIO(
                    b'{"message": "subscription does not permit querying recent SIP data"}'
                ),
            )
        resp = MagicMock()
        resp.read.return_value = json.dumps({'bars': records, 'next_page_token': None}).encode()
        resp.__enter__.return_value = resp
        resp.__exit__.return_value = None
        return resp

    with patch('urllib.request.urlopen', side_effect=fake_free_tier_urlopen):
        with pytest.warns(UserWarning, match='15-min free-tier delay'):
            retried = prov.fetch('QQQ', Timeframe.H1, start='2025-01-06')
    assert len(retry_queries) == 2
    assert 'end' not in retry_queries[0]
    assert 'end' in retry_queries[1]
    assert len(retried) == 14

    store = ParquetBarStore(tmp_path / 'prov_cache')
    store.upsert(
        'alpaca',
        'QQQ',
        Timeframe.M5,
        two_days,
        provenance={'feed': 'iex', 'adjustment': 'split', 'rth_only': True},
    )
    with pytest.raises(DataError, match='provenance mismatch'):
        store.upsert(
            'alpaca',
            'QQQ',
            Timeframe.M5,
            two_days,
            provenance={'feed': 'sip', 'adjustment': 'split', 'rth_only': True},
        )

    store.write('alpaca', 'SPY', Timeframe.M5, two_days, provenance=None)
    with pytest.raises(DataError, match='provenance mismatch'):
        store.upsert(
            'alpaca',
            'SPY',
            Timeframe.M5,
            two_days,
            provenance={'feed': 'sip', 'adjustment': 'split', 'rth_only': True},
        )

    class _StubSip:
        name = 'alpaca'
        feed = 'sip'
        adjustment = 'split'

        def __init__(self) -> None:
            self.calls = 0

        def fetch(self, symbol, timeframe, start=None, end=None):
            self.calls += 1
            return two_days

    stub_sip = _StubSip()
    legacy_cat = DataCatalog(tmp_path / 'legacy_cache', providers={'alpaca': stub_sip})
    legacy_cat.store.write('alpaca', 'QQQ', Timeframe.M5, two_days, provenance=None)
    with pytest.raises(DataError, match='provenance mismatch'):
        legacy_cat.load_bars('QQQ', Timeframe.M5, provider='alpaca')
    assert stub_sip.calls == 1
    refreshed = legacy_cat.load_bars('QQQ', Timeframe.M5, provider='alpaca', refresh=True)
    assert len(refreshed) == len(two_days)
    assert legacy_cat.store.read_provenance('alpaca', 'QQQ', Timeframe.M5) == {
        'adjustment': 'split',
        'feed': 'sip',
        'rth_only': True,
    }

    catalog = DataCatalog(tmp_path / 'local_cov')
    catalog.store.write('local', 'QQQ', Timeframe.M5, two_days, provenance={'rth_only': True})
    with pytest.raises(DataError, match='Unknown data provider'):
        catalog.load_bars(
            'QQQ', Timeframe.H1, start='2025-01-01', end='2025-01-07', provider='local'
        )


def test_us_equity_early_close_calendar_filter_rth_and_alpaca_calendar():
    from datetime import date

    from quanteval.contracts import MarketCalendarProvider
    from quanteval.data import USEquityCalendar

    cal = USEquityCalendar()
    assert isinstance(cal, MarketCalendarProvider)
    early = cal.early_closes(date(2024, 1, 1), date(2027, 12, 31))
    assert early == {
        date(2024, 7, 3): '13:00',
        date(2024, 11, 29): '13:00',
        date(2024, 12, 24): '13:00',
        date(2025, 7, 3): '13:00',
        date(2025, 11, 28): '13:00',
        date(2025, 12, 24): '13:00',
        date(2026, 11, 27): '13:00',
        date(2026, 12, 24): '13:00',
        date(2027, 11, 26): '13:00',
    }

    idx = pd.DatetimeIndex(
        [
            '2026-11-27 09:30',
            '2026-11-27 12:55',
            '2026-11-27 13:00',
            '2026-11-27 15:55',
            '2026-11-30 09:30',
            '2026-11-30 15:55',
        ],
        tz=US_EASTERN,
    )
    df = pd.DataFrame(
        {
            'open': [650.0] * 6,
            'high': [651.0] * 6,
            'low': [649.0] * 6,
            'close': [650.5] * 6,
            'volume': [100_000.0] * 6,
        },
        index=idx,
    )
    filtered = filter_rth(df)
    assert [ts.strftime('%Y-%m-%d %H:%M') for ts in filtered.index] == [
        '2026-11-27 09:30',
        '2026-11-27 12:55',
        '2026-11-30 09:30',
        '2026-11-30 15:55',
    ]
    untrimmed = filter_rth(df, respect_early_closes=False)
    assert len(untrimmed) == 6

    cal_payload = [
        {'date': '2026-11-27', 'open': '09:30', 'close': '13:00'},
        {'date': '2026-11-30', 'open': '09:30', 'close': '16:00'},
    ]

    def fake_cal_urlopen(req, timeout=30.0):
        resp = MagicMock()
        resp.read.return_value = json.dumps(cal_payload).encode()
        resp.__enter__.return_value = resp
        resp.__exit__.return_value = None
        return resp

    prov = AlpacaProvider(api_key='k', api_secret='s')
    with patch('urllib.request.urlopen', side_effect=fake_cal_urlopen):
        fetched_early = prov.fetch_early_closes('2026-11-25', '2026-12-01')
    assert fetched_early == {date(2026, 11, 27): '13:00'}


def test_data_catalog_sync_incremental_idempotent_and_split_guard(tmp_path, qqq_5m_bars):
    day_splits = qqq_5m_bars.index.normalize().unique()
    initial = qqq_5m_bars[qqq_5m_bars.index.normalize() <= day_splits[4]]
    full_range = qqq_5m_bars[qqq_5m_bars.index.normalize() <= day_splits[7]]

    class _SyncStub:
        name = 'stub'
        feed = 'sip'
        adjustment = 'split'

        def __init__(self, frame: pd.DataFrame) -> None:
            self.frame = frame
            self.starts: list[pd.Timestamp | None] = []

        def fetch(self, symbol, timeframe, start=None, end=None):
            start_ts = pd.Timestamp(start) if start is not None else None
            self.starts.append(start_ts)
            df = self.frame
            if start_ts is not None:
                df = df[df.index >= start_ts]
            if end is not None:
                df = df[df.index <= pd.Timestamp(end)]
            return df.copy()

    stub = _SyncStub(full_range)
    catalog = DataCatalog(
        tmp_path / 'sync_cache', providers={'stub': stub}, default_provider='stub'
    )
    catalog.store.write(
        'stub',
        'QQQ',
        Timeframe.M5,
        initial,
        provenance={'feed': 'sip', 'adjustment': 'split', 'rth_only': True},
    )

    res1 = catalog.sync(provider='stub')
    assert len(res1) == 1
    assert res1[0]['status'] == 'updated'
    assert res1[0]['added_rows'] == 3 * 78
    assert res1[0]['rows_after'] == 8 * 78
    assert stub.starts[0] == day_splits[4]

    res2 = catalog.sync(provider='stub')
    assert res2[0]['status'] == 'up_to_date'
    assert res2[0]['added_rows'] == 0

    split_frame = full_range.copy()
    for col in ('open', 'high', 'low', 'close'):
        split_frame[col] = split_frame[col] * 0.5
    stub.frame = split_frame
    with pytest.raises(DataError, match='Split or adjustment discontinuity'):
        catalog.sync(provider='stub')

    res_rebuilt = catalog.sync(provider='stub', full_refresh_on_split=True)
    assert res_rebuilt[0]['status'] == 'rebuilt_split'
    rebuilt_df = catalog.store.read('stub', 'QQQ', Timeframe.M5)
    assert rebuilt_df['close'].iloc[0] == pytest.approx(split_frame['close'].iloc[0])
