"""Regras que transformam medições em um diagnóstico do modelo em produção."""

from dataclasses import dataclass
from datetime import date, datetime
from enum import StrEnum

from stock_forecast.domain.drift import DriftLevel, DriftReport
from stock_forecast.domain.evaluation import ForecastMetrics


class ModelStatus(StrEnum):
    HEALTHY = "healthy"
    WARNING = "warning"
    DEGRADED = "degraded"
    UNKNOWN = "unknown"  # sem cotações atuais não há como avaliar


@dataclass(frozen=True, slots=True)
class Diagnosis:
    status: ModelStatus
    reasons: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class MonitoringReport:
    model_version: str
    generated_at: datetime
    data_end: date  # último pregão considerado
    replay: ForecastMetrics  # modelo atual sobre os pregões recentes
    replay_baseline: ForecastMetrics  # "amanhã fecha igual a hoje", mesmos pregões
    live: ForecastMetrics | None  # previsões realmente servidas e já realizadas
    drift: DriftReport
    diagnosis: Diagnosis


@dataclass(frozen=True, slots=True)
class MonitoringPolicy:
    """Limites de alerta.

    ``max_error_growth`` compara o MAPE recente com o do teste; ``max_baseline_ratio``
    detecta quando o modelo passa a ser pior que o passeio aleatório.
    """

    max_error_growth: float = 1.5
    max_baseline_ratio: float = 1.10

    def diagnose(
        self,
        recent: ForecastMetrics,
        baseline: ForecastMetrics,
        reference: ForecastMetrics,
        drift: DriftReport,
        *,
        is_fresh: bool,
    ) -> Diagnosis:
        if not is_fresh:
            return Diagnosis(
                ModelStatus.UNKNOWN, ("Cotações desatualizadas: a fonte principal falhou.",)
            )
        failures: list[str] = []
        if recent.mape > reference.mape * self.max_error_growth:
            failures.append(
                f"MAPE recente ({recent.mape:.2f}%) acima de {self.max_error_growth}x "
                f"o do teste ({reference.mape:.2f}%)."
            )
        if recent.rmse > baseline.rmse * self.max_baseline_ratio:
            failures.append(
                f"RMSE recente ({recent.rmse:.4f}) acima de {self.max_baseline_ratio}x "
                f"o do baseline ({baseline.rmse:.4f})."
            )
        if failures:
            return Diagnosis(ModelStatus.DEGRADED, tuple(failures))
        if drift.level is not DriftLevel.STABLE:
            return Diagnosis(
                ModelStatus.WARNING,
                (f"Distribuição dos retornos mudou (PSI {drift.psi:.3f}, {drift.level}).",),
            )
        return Diagnosis(ModelStatus.HEALTHY, ("Erro e distribuição dentro dos limites.",))
