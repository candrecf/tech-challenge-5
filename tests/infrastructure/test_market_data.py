import pandas as pd
import pytest

from stock_forecast.domain.errors import MarketDataUnavailableError
from stock_forecast.infrastructure import market_data
from stock_forecast.infrastructure.market_data import (
    CachedProvider,
    CsvPriceStore,
    FallbackProvider,
    YahooFinanceProvider,
)
from tests.conftest import TICKER, InMemoryStore


class Failing:
    def fetch(self, ticker):
        raise MarketDataUnavailableError("fora do ar")


def fake_yahoo(monkeypatch, result):
    class FakeTicker:
        def __init__(self, symbol):
            assert symbol == TICKER.symbol

        def history(self, **_):
            if isinstance(result, Exception):
                raise result
            return result

    monkeypatch.setattr(market_data.yf, "Ticker", FakeTicker)


def test_yahoo_response_becomes_price_series(monkeypatch):
    index = pd.DatetimeIndex(["2026-01-05", "2026-01-06", "2026-01-07"], tz="America/Sao_Paulo")
    fake_yahoo(monkeypatch, pd.DataFrame({"Close": [30.0, None, 31.0]}, index=index))
    result = YahooFinanceProvider("2026-01-01").fetch(TICKER)
    assert result.closes == (30.0, 31.0)
    assert [day.day for day in result.dates] == [5, 7]


@pytest.mark.parametrize(
    "result",
    [
        pd.DataFrame(),
        ConnectionError("429"),
        pd.DataFrame({"Close": [0.0]}, index=pd.DatetimeIndex(["2026-01-05"])),
    ],
)
def test_yahoo_failures_become_domain_errors(monkeypatch, result):
    fake_yahoo(monkeypatch, result)
    with pytest.raises(MarketDataUnavailableError):
        YahooFinanceProvider("2026-01-01").fetch(TICKER)


def test_csv_round_trip(tmp_path, series):
    store = CsvPriceStore(tmp_path)
    store.save(series)
    loaded = store.fetch(TICKER)
    assert loaded.dates == series.dates
    assert loaded.closes == pytest.approx(series.closes, abs=1e-6)


def test_missing_csv(tmp_path):
    with pytest.raises(MarketDataUnavailableError):
        CsvPriceStore(tmp_path).fetch(TICKER)


def test_fallback_uses_backup_only_on_failure(series):
    backup = InMemoryStore(series)
    assert FallbackProvider(Failing(), backup).fetch(TICKER) is series
    assert FallbackProvider(backup, Failing()).fetch(TICKER) is series


@pytest.mark.parametrize(("ttl", "calls"), [(60, 1), (0, 2)])
def test_cache_respects_ttl(series, ttl, calls):
    class Counting(InMemoryStore):
        count = 0

        def fetch(self, ticker):
            self.count += 1
            return super().fetch(ticker)

    source = Counting(series)
    provider = CachedProvider(source, ttl)
    provider.fetch(TICKER)
    provider.fetch(TICKER)
    assert source.count == calls
