"""Métricas operacionais e de modelo no formato do Prometheus."""

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest

from stock_forecast.domain.evaluation import ForecastMetrics
from stock_forecast.domain.model import Forecast
from stock_forecast.domain.monitoring import ModelStatus, MonitoringReport

_STATUS_VALUES = {
    ModelStatus.HEALTHY: 0,
    ModelStatus.WARNING: 1,
    ModelStatus.DEGRADED: 2,
    ModelStatus.UNKNOWN: 3,
}


class PrometheusMetrics:
    def __init__(self) -> None:
        self._registry = CollectorRegistry()
        self._requests = Counter(
            "http_requests",
            "Requisições HTTP recebidas",
            ["method", "route", "status"],
            registry=self._registry,
        )
        self._latency = Histogram(
            "http_request_duration_seconds",
            "Tempo de resposta por rota",
            ["method", "route"],
            registry=self._registry,
        )
        self._predictions = Counter(
            "model_predictions",
            "Previsões realizadas",
            ["model_version", "source"],
            registry=self._registry,
        )
        self._predicted_change = Gauge(
            "model_predicted_change_percent",
            "Variação prevista na última chamada",
            registry=self._registry,
        )
        self._error = Gauge(
            "model_error",
            "Erro recente do modelo, por métrica e origem (replay, baseline, live)",
            ["metric", "origin"],
            registry=self._registry,
        )
        self._drift = Gauge(
            "model_drift_psi", "PSI dos log-retornos recentes", registry=self._registry
        )
        self._status = Gauge(
            "model_status",
            "0 saudável, 1 atenção, 2 degradado, 3 sem cotações atuais",
            registry=self._registry,
        )
        self._last_report = Gauge(
            "model_monitoring_last_success_timestamp_seconds",
            "Momento da última avaliação concluída",
            registry=self._registry,
        )
        # Sem isso, o valor inicial 0 pareceria "saudável" antes de qualquer avaliação.
        for gauge in (self._status, self._drift, self._predicted_change):
            gauge.set(float("nan"))

    def observe_request(self, method: str, route: str, status: int, seconds: float) -> None:
        self._requests.labels(method, route, str(status)).inc()
        self._latency.labels(method, route).observe(seconds)

    def observe_forecast(self, forecast: Forecast, source: str) -> None:
        self._predictions.labels(forecast.model_version, source).inc()
        self._predicted_change.set(forecast.expected_change_percent)

    def observe_report(self, report: MonitoringReport) -> None:
        self._observe_error(report.replay, "replay")
        self._observe_error(report.replay_baseline, "baseline")
        if report.live is not None:
            self._observe_error(report.live, "live")
        self._drift.set(report.drift.psi)
        self._status.set(_STATUS_VALUES[report.diagnosis.status])
        self._last_report.set(report.generated_at.timestamp())

    def render(self) -> bytes:
        return generate_latest(self._registry)

    def _observe_error(self, metrics: ForecastMetrics, origin: str) -> None:
        self._error.labels("mae", origin).set(metrics.mae)
        self._error.labels("rmse", origin).set(metrics.rmse)
        self._error.labels("mape", origin).set(metrics.mape)
