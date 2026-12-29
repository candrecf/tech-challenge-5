"""Objetos de valor do mercado: ticker e série de fechamentos."""

import re
from dataclasses import dataclass
from datetime import date
from itertools import pairwise
from typing import Self

import numpy as np
from numpy.typing import NDArray

from stock_forecast.domain.errors import InsufficientHistoryError, InvalidPriceSeriesError

FloatArray = NDArray[np.float64]

_TICKER_PATTERN = re.compile(r"^[A-Z0-9]{4,6}(\.SA)?$")


@dataclass(frozen=True, slots=True)
class Ticker:
    """Código de negociação no padrão do Yahoo Finance (ex.: ITUB4.SA)."""

    symbol: str

    def __post_init__(self) -> None:
        if not _TICKER_PATTERN.match(self.symbol):
            raise InvalidPriceSeriesError(f"Ticker inválido: {self.symbol!r}")

    def __str__(self) -> str:
        return self.symbol


@dataclass(frozen=True, slots=True)
class PriceSeries:
    """Fechamentos diários em ordem cronológica, sem repetição de datas."""

    ticker: Ticker
    dates: tuple[date, ...]
    closes: tuple[float, ...]

    def __post_init__(self) -> None:
        if not self.dates:
            raise InvalidPriceSeriesError("A série de preços está vazia.")
        if len(self.dates) != len(self.closes):
            raise InvalidPriceSeriesError("Datas e fechamentos têm tamanhos diferentes.")
        if any(current >= following for current, following in pairwise(self.dates)):
            raise InvalidPriceSeriesError("As datas devem ser únicas e crescentes.")
        ensure_valid_closes(self.closes)

    def __len__(self) -> int:
        return len(self.dates)

    @property
    def last_date(self) -> date:
        return self.dates[-1]

    @property
    def last_close(self) -> float:
        return self.closes[-1]

    def as_array(self) -> FloatArray:
        return np.asarray(self.closes, dtype=np.float64)

    def until(self, limit: date) -> Self:
        """Recorta a série até ``limit``, inclusive."""
        size = sum(day <= limit for day in self.dates)
        return type(self)(self.ticker, self.dates[:size], self.closes[:size])

    def tail(self, size: int) -> Self:
        if len(self) < size:
            raise InsufficientHistoryError(
                f"São necessários {size} pregões, mas há apenas {len(self)}."
            )
        return type(self)(self.ticker, self.dates[-size:], self.closes[-size:])


def ensure_valid_closes(closes: tuple[float, ...]) -> None:
    """Garante preços finitos e positivos (condição para usar log-retornos)."""
    values = np.asarray(closes, dtype=np.float64)
    if not np.all(np.isfinite(values)) or np.any(values <= 0):
        raise InvalidPriceSeriesError("Todos os fechamentos devem ser números positivos.")
