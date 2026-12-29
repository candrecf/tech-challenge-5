"""Portas: contratos que o domínio exige da infraestrutura.

São protocolos pequenos (ISP); os casos de uso dependem deles e nunca das
implementações concretas (DIP).
"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

from stock_forecast.domain.features import SupervisedDataset
from stock_forecast.domain.market import FloatArray, PriceSeries, Ticker
from stock_forecast.domain.model import ForecastRecord, ModelCard


class Clock(Protocol):
    def now(self) -> datetime: ...


class MarketDataProvider(Protocol):
    def fetch(self, ticker: Ticker) -> PriceSeries: ...


class PriceSeriesStore(MarketDataProvider, Protocol):
    def save(self, series: PriceSeries) -> None: ...


class ReturnModel(Protocol):
    """Prevê o log-retorno do próximo pregão para cada janela de features."""

    def predict(self, windows: FloatArray) -> FloatArray: ...


@dataclass(frozen=True, slots=True)
class TrainedModel:
    """Resultado do treino, já serializado e independente de framework."""

    model: ReturnModel
    payload: bytes
    algorithm: str
    hyperparameters: dict[str, float]


class ModelTrainer(Protocol):
    def train(self, train: SupervisedDataset, validation: SupervisedDataset) -> TrainedModel: ...


class BenchmarkModel(Protocol):
    """Modelo de referência que prevê ``closes[start:]`` um passo à frente."""

    @property
    def name(self) -> str: ...

    def predict_from(self, closes: FloatArray, start: int) -> FloatArray: ...


class ModelRegistry(Protocol):
    def save(self, card: ModelCard, payload: bytes) -> None: ...

    def promote(self, version: str) -> None: ...

    def production_version(self) -> str | None: ...

    def load(self, version: str) -> tuple[ModelCard, ReturnModel]: ...


class ExperimentTracker(Protocol):
    def log(self, card: ModelCard, *, approved: bool) -> None: ...


class ForecastLog(Protocol):
    def add(self, record: ForecastRecord) -> None: ...

    def list_for(self, ticker: Ticker, model_version: str) -> Sequence[ForecastRecord]: ...
