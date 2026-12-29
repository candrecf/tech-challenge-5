"""Entidades do ciclo de vida do modelo e da previsão."""

from dataclasses import dataclass
from datetime import date, datetime

import numpy as np

from stock_forecast.domain.drift import ReferenceDistribution
from stock_forecast.domain.evaluation import ForecastMetrics
from stock_forecast.domain.market import FloatArray


@dataclass(frozen=True, slots=True)
class ErrorBand:
    """Quantis do erro medidos na validação, em múltiplos da volatilidade da janela.

    Por serem relativos, o intervalo alarga em períodos agitados e estreita nos calmos.
    """

    lower: float
    upper: float
    confidence: float

    @classmethod
    def from_errors(
        cls, errors: FloatArray, volatility: FloatArray, confidence: float
    ) -> "ErrorBand":
        tail = (1 - confidence) / 2
        lower, upper = np.quantile(errors / volatility, [tail, 1 - tail])
        return cls(float(lower), float(upper), confidence)

    def coverage(self, errors: FloatArray, volatility: FloatArray) -> float:
        """Percentual de erros que caem dentro da faixa."""
        relative = errors / volatility
        return float(np.mean((relative >= self.lower) & (relative <= self.upper)) * 100)


@dataclass(frozen=True, slots=True)
class ModelCard:
    """Tudo que é preciso para usar, auditar e monitorar uma versão do modelo."""

    version: str
    ticker: str
    algorithm: str
    created_at: datetime
    lookback: int
    feature_names: tuple[str, ...]
    train_start: date
    train_end: date
    validation_end: date  # último pregão visto pelo treino (early stopping)
    test_end: date
    hyperparameters: dict[str, float]
    test_metrics: ForecastMetrics
    benchmarks: dict[str, ForecastMetrics]  # mesmos dados de teste
    interval_coverage: float  # % de fechamentos do teste dentro do intervalo
    error_band: ErrorBand
    reference_returns: ReferenceDistribution


@dataclass(frozen=True, slots=True)
class Forecast:
    """Previsão do próximo fechamento, em reais."""

    model_version: str
    last_close: float
    predicted_close: float
    lower_bound: float
    upper_bound: float
    confidence: float

    @property
    def expected_change_percent(self) -> float:
        return (self.predicted_close / self.last_close - 1) * 100


@dataclass(frozen=True, slots=True)
class ForecastRecord:
    """Previsão servida em produção, guardada para comparar com o realizado."""

    ticker: str
    model_version: str
    reference_date: date
    target_date: date
    last_close: float
    predicted_close: float
    created_at: datetime
