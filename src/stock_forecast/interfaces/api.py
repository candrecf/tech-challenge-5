"""API HTTP de previsão e monitoramento."""

import asyncio
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager, suppress
from time import perf_counter
from typing import Annotated, Any

from fastapi import APIRouter, Depends, FastAPI, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, RedirectResponse
from prometheus_client import CONTENT_TYPE_LATEST

from stock_forecast.composition import ServingContainer, build_serving
from stock_forecast.domain.errors import (
    DomainError,
    InsufficientHistoryError,
    InvalidPriceSeriesError,
    MarketDataUnavailableError,
)
from stock_forecast.domain.monitoring import MonitoringReport
from stock_forecast.infrastructure.metrics import PrometheusMetrics
from stock_forecast.interfaces.schemas import (
    ErrorResponse,
    HealthResponse,
    ModelResponse,
    MonitoringResponse,
    NextSessionResponse,
    PredictionRequest,
    PredictionResponse,
)
from stock_forecast.settings import Settings

logger = logging.getLogger(__name__)

_ERROR_STATUS: dict[type[DomainError], int] = {
    InsufficientHistoryError: 422,
    InvalidPriceSeriesError: 422,
    MarketDataUnavailableError: 503,
}
_MAX_REPORTED_PROBLEMS = 5
_ERROR_DOCS: dict[int | str, dict[str, Any]] = {
    422: {"model": ErrorResponse, "description": "Entrada inválida"},
    503: {"model": ErrorResponse, "description": "Cotações indisponíveis"},
}


def _container(request: Request) -> ServingContainer:
    container: ServingContainer = request.app.state.container
    return container


def _metrics(request: Request) -> PrometheusMetrics:
    metrics: PrometheusMetrics = request.app.state.metrics
    return metrics


Container = Annotated[ServingContainer, Depends(_container)]
Metrics = Annotated[PrometheusMetrics, Depends(_metrics)]

operations = APIRouter(tags=["Operação"])
forecasting = APIRouter(prefix="/api/v1", tags=["Previsão"], responses=_ERROR_DOCS)
monitoring = APIRouter(prefix="/api/v1", tags=["Monitoramento"], responses=_ERROR_DOCS)


@operations.get("/", include_in_schema=False)
def index() -> RedirectResponse:
    return RedirectResponse("/docs")


@operations.get("/health", summary="Verifica se a API está pronta")
def health(container: Container) -> HealthResponse:
    return HealthResponse(status="ok", model_version=container.forecaster.card.version)


@operations.get("/metrics", summary="Métricas no formato do Prometheus")
def prometheus(metrics: Metrics) -> Response:
    return Response(metrics.render(), media_type=CONTENT_TYPE_LATEST)


@forecasting.post("/predictions", summary="Prevê a partir de fechamentos enviados")
def predict(
    request: PredictionRequest, container: Container, metrics: Metrics
) -> PredictionResponse:
    forecast = container.predict_from_closes.execute(tuple(request.closes))
    metrics.observe_forecast(forecast, source="request")
    return PredictionResponse.model_validate(forecast)


@forecasting.get("/predictions/next", summary="Prevê o próximo pregão com cotações atuais")
def predict_next(container: Container, metrics: Metrics) -> NextSessionResponse:
    result = container.predict_next_session.execute()
    metrics.observe_forecast(result.forecast, source="market")
    return NextSessionResponse.build(
        result.forecast,
        ticker=container.forecaster.card.ticker,
        reference=result.reference_date,
        target=result.target_date,
        is_fresh=result.is_fresh,
    )


@forecasting.get("/model", summary="Ficha do modelo em produção")
def model(container: Container) -> ModelResponse:
    forecaster = container.forecaster
    fields = {name: getattr(forecaster.card, name, None) for name in ModelResponse.model_fields}
    return ModelResponse.model_validate(
        {**fields, "required_closes": forecaster.required_closes}, from_attributes=True
    )


@monitoring.get("/monitoring", summary="Desempenho recente e data drift")
def monitor(
    container: Container,
    metrics: Metrics,
    sessions: Annotated[int, Query(ge=20, le=250, description="Pregões avaliados")] = 60,
) -> MonitoringResponse:
    report: MonitoringReport = container.monitor_model.execute(sessions)
    if sessions == container.settings.monitoring_sessions:  # os painéis usam a janela padrão
        metrics.observe_report(report)
    return MonitoringResponse.model_validate(report)


async def _refresh_indicators(container: ServingContainer, metrics: PrometheusMetrics) -> None:
    """Mantém os indicadores de /metrics atuais mesmo sem tráfego."""
    settings = container.settings
    while True:
        try:
            await asyncio.to_thread(container.predict_next_session.execute)
            report = await asyncio.to_thread(
                container.monitor_model.execute, settings.monitoring_sessions
            )
            metrics.observe_report(report)
            logger.info("Modelo %s: %s", report.model_version, report.diagnosis.status)
        except Exception:  # uma falha pontual não pode encerrar o monitoramento
            logger.exception("Falha ao atualizar os indicadores do modelo")
        await asyncio.sleep(settings.monitoring_refresh_seconds)


def create_app(container: ServingContainer | None = None) -> FastAPI:
    """Cria a aplicação; os testes injetam um contêiner próprio."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
        serving = container or build_serving(Settings())
        app.state.container = serving
        task = None
        if serving.settings.monitoring_refresh_seconds > 0:
            task = asyncio.create_task(_refresh_indicators(serving, app.state.metrics))
        yield
        if task is not None:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task

    app = FastAPI(
        title="Previsão de fechamento - ITUB4",
        version="1.0.0",
        description=(
            "Prevê o próximo fechamento da ação com uma LSTM. "
            "Projeto acadêmico: não é recomendação de investimento."
        ),
        lifespan=lifespan,
    )
    metrics = PrometheusMetrics()
    app.state.metrics = metrics

    @app.middleware("http")
    async def measure(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        started, status = perf_counter(), 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            # O padrão da rota, e não a URL, evita criar séries sem limite.
            route = getattr(request.scope.get("route"), "path", "unmatched")
            metrics.observe_request(request.method, route, status, perf_counter() - started)

    @app.exception_handler(DomainError)
    async def translate_error(_: Request, error: DomainError) -> JSONResponse:
        status = _ERROR_STATUS.get(type(error), 500)
        return JSONResponse({"detail": str(error)}, status_code=status)

    @app.exception_handler(RequestValidationError)
    async def explain_invalid_input(_: Request, error: RequestValidationError) -> JSONResponse:
        # Não devolve o valor recebido: NaN, por exemplo, não é representável em JSON.
        problems = [
            f"{'.'.join(str(part) for part in item['loc'])}: {item['msg']}"
            for item in error.errors()[:_MAX_REPORTED_PROBLEMS]
        ]
        return JSONResponse({"detail": "; ".join(problems)}, status_code=422)

    for router in (operations, forecasting, monitoring):
        app.include_router(router)
    return app
