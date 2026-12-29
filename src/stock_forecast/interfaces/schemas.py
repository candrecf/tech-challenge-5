"""Contratos HTTP. Mantidos à parte do domínio para evoluírem separadamente."""

from datetime import date, datetime
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, PlainSerializer

from stock_forecast.domain.drift import DriftLevel
from stock_forecast.domain.model import Forecast
from stock_forecast.domain.monitoring import ModelStatus

MAX_CLOSES = 2_000

Price = Annotated[float, Field(ge=0.01, le=1_000_000, allow_inf_nan=False)]
# O arredondamento é de apresentação: o domínio trabalha com precisão total.
Reais = Annotated[float, PlainSerializer(lambda value: round(value, 2), return_type=float)]
Rounded = Annotated[float, PlainSerializer(lambda value: round(value, 4), return_type=float)]


class _FromDomain(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class PredictionRequest(BaseModel):
    closes: list[Price] = Field(
        max_length=MAX_CLOSES,
        description="Fechamentos diários em reais, do mais antigo para o mais recente.",
    )


class PredictionResponse(_FromDomain):
    model_version: str
    last_close: Reais = Field(description="Último fechamento conhecido, em reais")
    predicted_close: Reais = Field(description="Próximo fechamento previsto, em reais")
    lower_bound: Reais
    upper_bound: Reais
    confidence: float = Field(description="Confiança nominal do intervalo")
    expected_change_percent: Rounded


class NextSessionResponse(PredictionResponse):
    ticker: str
    reference_date: date = Field(description="Pregão do último fechamento usado")
    target_date: date = Field(description="Pregão previsto")
    is_fresh: bool = Field(description="Falso se a fonte de cotações estiver atrasada")

    @classmethod
    def build(
        cls, forecast: Forecast, *, ticker: str, reference: date, target: date, is_fresh: bool
    ) -> "NextSessionResponse":
        return cls(
            **PredictionResponse.model_validate(forecast).model_dump(),
            ticker=ticker,
            reference_date=reference,
            target_date=target,
            is_fresh=is_fresh,
        )


class MetricsResponse(_FromDomain):
    samples: int
    mae: Rounded
    rmse: Rounded
    mape: Rounded
    directional_accuracy: Rounded | None


class ModelResponse(_FromDomain):
    version: str
    ticker: str
    algorithm: str
    created_at: datetime
    lookback: int
    required_closes: int = Field(description="Mínimo de fechamentos aceito em POST /predictions")
    feature_names: tuple[str, ...]
    train_start: date
    train_end: date
    validation_end: date
    test_end: date
    hyperparameters: dict[str, float]
    test_metrics: MetricsResponse
    benchmarks: dict[str, MetricsResponse]
    interval_coverage: Rounded


class DriftResponse(_FromDomain):
    psi: Rounded
    level: DriftLevel
    samples: int


class DiagnosisResponse(_FromDomain):
    status: ModelStatus
    reasons: tuple[str, ...]


class MonitoringResponse(_FromDomain):
    model_version: str
    generated_at: datetime
    data_end: date = Field(description="Último pregão considerado")
    diagnosis: DiagnosisResponse
    replay: MetricsResponse
    replay_baseline: MetricsResponse
    live: MetricsResponse | None
    drift: DriftResponse


class HealthResponse(BaseModel):
    status: str
    model_version: str


class ErrorResponse(BaseModel):
    detail: str
