"""Fontes de cotações: Yahoo Finance, CSV local e decoradores de resiliência."""

import logging
from pathlib import Path
from threading import Lock
from time import monotonic

import pandas as pd
import yfinance as yf

from stock_forecast.domain.errors import InvalidPriceSeriesError, MarketDataUnavailableError
from stock_forecast.domain.market import PriceSeries, Ticker
from stock_forecast.domain.ports import MarketDataProvider

logger = logging.getLogger(__name__)

_CLOSE_COLUMN = "close"
_DATE_COLUMN = "date"


class YahooFinanceProvider:
    """Fechamentos ajustados por desdobramentos, mas não por proventos.

    É a cotação que aparece no home broker, ou seja, o que se quer prever.
    """

    def __init__(self, start: str) -> None:
        self._start = start

    def fetch(self, ticker: Ticker) -> PriceSeries:
        try:
            history = yf.Ticker(ticker.symbol).history(start=self._start, auto_adjust=False)
        except Exception as error:  # yfinance não documenta uma exceção base
            raise MarketDataUnavailableError(f"Yahoo Finance falhou: {error}") from error
        if history.empty:
            raise MarketDataUnavailableError(f"Yahoo Finance não retornou dados de {ticker}.")
        closes = history["Close"].dropna()
        try:
            return PriceSeries(
                ticker=ticker,
                dates=tuple(stamp.date() for stamp in pd.DatetimeIndex(closes.index)),
                closes=tuple(closes.astype(float)),
            )
        except InvalidPriceSeriesError as error:
            raise MarketDataUnavailableError(
                f"Yahoo Finance devolveu dados inválidos: {error}"
            ) from error


class CsvPriceStore:
    """Foto versionada das cotações: reprodutibilidade e plano B da API."""

    def __init__(self, directory: Path) -> None:
        self._directory = directory

    def fetch(self, ticker: Ticker) -> PriceSeries:
        path = self._path(ticker)
        if not path.exists():
            raise MarketDataUnavailableError(f"Não há cotações locais de {ticker}.")
        frame = pd.read_csv(path, parse_dates=[_DATE_COLUMN])
        return PriceSeries(
            ticker=ticker,
            dates=tuple(stamp.date() for stamp in frame[_DATE_COLUMN]),
            closes=tuple(frame[_CLOSE_COLUMN].astype(float)),
        )

    def save(self, series: PriceSeries) -> None:
        self._directory.mkdir(parents=True, exist_ok=True)
        frame = pd.DataFrame({_DATE_COLUMN: series.dates, _CLOSE_COLUMN: series.closes})
        frame.to_csv(self._path(series.ticker), index=False, float_format="%.6f")

    def _path(self, ticker: Ticker) -> Path:
        return self._directory / f"{ticker.symbol}.csv"


class FallbackProvider:
    """Usa a fonte reserva quando a principal está indisponível."""

    def __init__(self, primary: MarketDataProvider, backup: MarketDataProvider) -> None:
        self._primary = primary
        self._backup = backup

    def fetch(self, ticker: Ticker) -> PriceSeries:
        try:
            return self._primary.fetch(ticker)
        except MarketDataUnavailableError as error:
            logger.warning("Fonte principal indisponível, usando reserva: %s", error)
            return self._backup.fetch(ticker)


class CachedProvider:
    """Evita uma ida à fonte externa a cada requisição."""

    def __init__(self, provider: MarketDataProvider, ttl_seconds: float) -> None:
        self._provider = provider
        self._ttl = ttl_seconds
        self._entries: dict[Ticker, tuple[float, PriceSeries]] = {}
        self._lock = Lock()

    def fetch(self, ticker: Ticker) -> PriceSeries:
        with self._lock:
            entry = self._entries.get(ticker)
            if entry is not None and monotonic() - entry[0] < self._ttl:
                return entry[1]
            series = self._provider.fetch(ticker)
            self._entries[ticker] = (monotonic(), series)
            return series
