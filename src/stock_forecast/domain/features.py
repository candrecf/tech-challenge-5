"""Engenharia de features, compartilhada por treino e inferência.

Ter uma única definição elimina o *training-serving skew*: o modelo recebe em
produção exatamente a mesma transformação que viu no treino.
"""

from dataclasses import dataclass
from typing import Self

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from stock_forecast.domain.errors import InsufficientHistoryError
from stock_forecast.domain.market import FloatArray

FEATURE_NAMES = ("log_return", "volatility_5d", "ma_gap_20d")

_VOLATILITY_WINDOW = 5
_AVERAGE_WINDOW = 20
_WARM_UP = _AVERAGE_WINDOW - 1  # pregões iniciais sem média móvel completa


@dataclass(frozen=True, slots=True)
class SupervisedDataset:
    """Janelas de features e o log-retorno do pregão seguinte a cada uma."""

    windows: FloatArray  # (amostras, lookback, features)
    targets: FloatArray  # log-retorno a prever
    base_closes: FloatArray  # último fechamento conhecido de cada janela
    next_closes: FloatArray  # fechamento realizado

    def __len__(self) -> int:
        return len(self.targets)

    def slice(self, start: int, stop: int) -> Self:
        if not 0 <= start < stop <= len(self):
            raise InsufficientHistoryError("Histórico insuficiente para dividir os dados.")
        part = slice(start, stop)
        return type(self)(
            self.windows[part],
            self.targets[part],
            self.base_closes[part],
            self.next_closes[part],
        )


def log_returns(closes: FloatArray) -> FloatArray:
    return np.diff(np.log(closes))


def window_volatility(windows: FloatArray) -> FloatArray:
    """Desvio-padrão dos log-retornos dentro de cada janela."""
    volatility: FloatArray = windows[:, :, FEATURE_NAMES.index("log_return")].std(axis=1)
    return volatility


def required_history(lookback: int) -> int:
    """Quantidade mínima de fechamentos para montar uma janela."""
    return lookback + _WARM_UP


def compute_features(closes: FloatArray) -> FloatArray:
    """Matriz (pregões - aquecimento, features) usando só informação passada."""
    if len(closes) < required_history(1):
        raise InsufficientHistoryError(
            f"São necessários ao menos {required_history(1)} fechamentos."
        )
    returns = log_returns(closes)
    volatility = sliding_window_view(returns, _VOLATILITY_WINDOW).std(axis=1)
    average = sliding_window_view(closes, _AVERAGE_WINDOW).mean(axis=1)

    size = len(closes) - _WARM_UP
    ma_gap = closes[-size:] / average - 1.0
    return np.column_stack([returns[-size:], volatility[-size:], ma_gap])


def latest_window(closes: FloatArray, lookback: int) -> FloatArray:
    """Janela (1, lookback, features) que termina no último fechamento."""
    needed = required_history(lookback)
    if len(closes) < needed:
        raise InsufficientHistoryError(
            f"São necessários {needed} fechamentos, mas foram recebidos {len(closes)}."
        )
    return compute_features(closes[-needed:])[np.newaxis, :, :]


def build_dataset(closes: FloatArray, lookback: int) -> SupervisedDataset:
    """Transforma a série em amostras supervisionadas de um passo à frente."""
    if len(closes) < required_history(lookback) + 1:
        raise InsufficientHistoryError(
            f"São necessários ao menos {required_history(lookback) + 1} fechamentos."
        )
    features = compute_features(closes)
    windows = sliding_window_view(features, lookback, axis=0).transpose(0, 2, 1)[:-1]
    first_target = required_history(lookback)
    return SupervisedDataset(
        windows=np.ascontiguousarray(windows),
        targets=log_returns(closes)[first_target - 1 :],
        base_closes=closes[first_target - 1 : -1],
        next_closes=closes[first_target:],
    )
