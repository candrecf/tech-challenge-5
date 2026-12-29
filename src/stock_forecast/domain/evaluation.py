"""Métricas de avaliação e regra de promoção de modelos."""

from dataclasses import dataclass

import numpy as np

from stock_forecast.domain.errors import InsufficientHistoryError
from stock_forecast.domain.market import FloatArray


@dataclass(frozen=True, slots=True)
class ForecastMetrics:
    """Erros em reais (MAE, RMSE), percentuais e acerto de direção."""

    samples: int
    mae: float
    rmse: float
    mape: float
    directional_accuracy: float | None  # None quando o modelo não aponta direção

    @classmethod
    def compute(
        cls, actual: FloatArray, predicted: FloatArray, previous: FloatArray
    ) -> "ForecastMetrics":
        if not len(actual) == len(predicted) == len(previous):
            raise ValueError("Os vetores de avaliação devem ter o mesmo tamanho.")
        if len(actual) == 0:
            raise InsufficientHistoryError("Não há amostras para avaliar.")
        errors = predicted - actual
        return cls(
            samples=len(actual),
            mae=float(np.mean(np.abs(errors))),
            rmse=float(np.sqrt(np.mean(errors**2))),
            mape=float(np.mean(np.abs(errors) / actual) * 100),
            directional_accuracy=_directional_accuracy(actual, predicted, previous),
        )


def _directional_accuracy(
    actual: FloatArray, predicted: FloatArray, previous: FloatArray
) -> float | None:
    """Percentual de acertos de alta/queda, ignorando dias sem movimento."""
    real_move = np.sign(actual - previous)
    predicted_move = np.sign(predicted - previous)
    comparable = (real_move != 0) & (predicted_move != 0)
    if not comparable.any():
        return None
    return float(np.mean(real_move[comparable] == predicted_move[comparable]) * 100)


@dataclass(frozen=True, slots=True)
class PromotionDecision:
    approved: bool
    reasons: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class PromotionPolicy:
    """Portão de qualidade entre o treino e a produção.

    O candidato não pode ser materialmente pior que o passeio aleatório
    ("amanhã fecha igual a hoje") nem que o modelo em produção.
    """

    tolerance: float = 0.01

    def decide(
        self,
        candidate: ForecastMetrics,
        baseline: ForecastMetrics,
        production: ForecastMetrics | None,
    ) -> PromotionDecision:
        references = {"baseline ingênuo": baseline}
        if production is not None:
            references["modelo em produção"] = production

        reasons: list[str] = []
        approved = True
        for name, reference in references.items():
            limit = reference.rmse * (1 + self.tolerance)
            passed = candidate.rmse <= limit
            approved = approved and passed
            verdict = "dentro do" if passed else "acima do"
            reasons.append(f"RMSE {candidate.rmse:.4f} {verdict} limite {limit:.4f} ({name})")
        return PromotionDecision(approved, tuple(reasons))
