from datetime import date

import pytest

from stock_forecast.domain.errors import InsufficientHistoryError, InvalidPriceSeriesError
from stock_forecast.domain.market import PriceSeries, Ticker
from tests.conftest import TICKER

DAYS = (date(2026, 1, 5), date(2026, 1, 6), date(2026, 1, 7))


@pytest.mark.parametrize("symbol", ["", "itub4", "ITUB4.SA; DROP", "../etc"])
def test_rejects_invalid_ticker(symbol):
    with pytest.raises(InvalidPriceSeriesError):
        Ticker(symbol)


@pytest.mark.parametrize(
    ("dates", "closes"),
    [
        ((), ()),
        (DAYS, (1.0, 2.0)),
        ((DAYS[1], DAYS[0]), (1.0, 2.0)),
        ((DAYS[0], DAYS[0]), (1.0, 2.0)),
        (DAYS, (1.0, 0.0, 2.0)),
        (DAYS, (1.0, float("nan"), 2.0)),
    ],
    ids=["vazia", "tamanhos", "desordenada", "repetida", "zero", "nan"],
)
def test_rejects_invalid_series(dates, closes):
    with pytest.raises(InvalidPriceSeriesError):
        PriceSeries(TICKER, dates, closes)


def test_until_is_inclusive():
    assert PriceSeries(TICKER, DAYS, (1.0, 2.0, 3.0)).until(DAYS[1]).closes == (1.0, 2.0)


def test_tail_requires_enough_history():
    prices = PriceSeries(TICKER, DAYS, (1.0, 2.0, 3.0))
    assert prices.tail(2).closes == (2.0, 3.0)
    with pytest.raises(InsufficientHistoryError):
        prices.tail(4)
