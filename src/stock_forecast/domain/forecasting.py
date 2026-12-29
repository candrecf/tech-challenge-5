"""Serviço de domínio que transforma fechamentos em previsão."""

from dataclasses import dataclass

import numpy as np

from stock_forecast.domain.features import (
    SupervisedDataset,
    build_dataset,
    latest_window,
    required_history,
    window_volatility,
)
from stock_forecast.domain.market import FloatArray, PriceSeries, ensure_valid_closes
from stock_forecast.domain.model import Forecast, ModelCard
from stock_forecast.domain.ports import ReturnModel


def to_prices(base_closes: FloatArray, returns: FloatArray) -> FloatArray:
    """Converte log-retornos previstos em preços."""
    prices: FloatArray = base_closes * np.exp(returns)
    return prices


@dataclass(frozen=True, slots=True)
class Forecaster:
    """Modelo treinado junto da ficha que descreve como usá-lo."""

    card: ModelCard
    model: ReturnModel

    @property
    def required_closes(self) -> int:
        return required_history(self.card.lookback)

    def forecast(self, closes: tuple[float, ...]) -> Forecast:
        ensure_valid_closes(closes)
        window = latest_window(np.asarray(closes, dtype=np.float64), self.card.lookback)
        predicted_return = float(self.model.predict(window)[0])
        volatility = float(window_volatility(window)[0])
        last_close = closes[-1]
        band = self.card.error_band
        return Forecast(
            model_version=self.card.version,
            last_close=last_close,
            predicted_close=last_close * float(np.exp(predicted_return)),
            lower_bound=last_close * float(np.exp(predicted_return + band.lower * volatility)),
            upper_bound=last_close * float(np.exp(predicted_return + band.upper * volatility)),
            confidence=band.confidence,
        )

    def backtest(self, series: PriceSeries, sessions: int) -> tuple[SupervisedDataset, FloatArray]:
        """Prevê, um passo à frente, cada um dos últimos ``sessions`` pregões."""
        recent = series.tail(self.required_closes + sessions)
        dataset = build_dataset(recent.as_array(), self.card.lookback)
        predicted = to_prices(dataset.base_closes, self.model.predict(dataset.windows))
        return dataset, predicted
