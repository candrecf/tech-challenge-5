"""Modelos de referência com os quais a LSTM é comparada."""

import warnings

import numpy as np
from statsmodels.tsa.arima.model import ARIMA

from stock_forecast.domain.market import FloatArray


class NaiveBenchmark:
    """Passeio aleatório: o próximo fechamento é igual ao último."""

    name = "naive"

    def predict_from(self, closes: FloatArray, start: int) -> FloatArray:
        return closes[start - 1 : -1]


class ArimaBenchmark:
    """ARIMA sobre o log do preço, estimado apenas com dados anteriores ao teste."""

    name = "arima"

    def __init__(self, order: tuple[int, int, int] = (2, 1, 2)) -> None:
        self._order = order

    def predict_from(self, closes: FloatArray, start: int) -> FloatArray:
        log_prices = np.log(closes)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fitted = ARIMA(log_prices[:start], order=self._order).fit()
            # Parâmetros fixos; a cada dia o filtro recebe só os preços já conhecidos.
            one_step = fitted.append(log_prices[start:], refit=False).predict(start=start)
        return np.asarray(np.exp(one_step), dtype=np.float64)
