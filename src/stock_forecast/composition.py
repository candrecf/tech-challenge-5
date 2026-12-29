"""Composition root: único lugar que conhece as implementações concretas."""

from dataclasses import dataclass
from functools import cached_property

from stock_forecast.application.market_data import ClosedSessionsProvider
from stock_forecast.application.monitor_model import MonitorModel
from stock_forecast.application.predict_close import PredictFromCloses, PredictNextSession
from stock_forecast.application.train_model import TrainModel
from stock_forecast.domain.calendar import TradingCalendar
from stock_forecast.domain.errors import ModelNotFoundError
from stock_forecast.domain.evaluation import PromotionPolicy
from stock_forecast.domain.forecasting import Forecaster
from stock_forecast.domain.monitoring import MonitoringPolicy
from stock_forecast.domain.ports import Clock, ForecastLog, MarketDataProvider
from stock_forecast.infrastructure.calendar import B3Holidays, SystemClock
from stock_forecast.infrastructure.forecast_log import SqliteForecastLog
from stock_forecast.infrastructure.market_data import (
    CachedProvider,
    CsvPriceStore,
    FallbackProvider,
    YahooFinanceProvider,
)
from stock_forecast.infrastructure.model_registry import FileModelRegistry
from stock_forecast.settings import Settings


@dataclass(frozen=True)
class ServingContainer:
    """Dependências da API e do monitoramento."""

    settings: Settings
    forecaster: Forecaster
    provider: MarketDataProvider
    log: ForecastLog
    calendar: TradingCalendar
    clock: Clock

    @cached_property
    def predict_from_closes(self) -> PredictFromCloses:
        return PredictFromCloses(self.forecaster)

    @cached_property
    def predict_next_session(self) -> PredictNextSession:
        return PredictNextSession(
            forecaster=self.forecaster,
            provider=self.provider,
            log=self.log,
            calendar=self.calendar,
            clock=self.clock,
        )

    @cached_property
    def monitor_model(self) -> MonitorModel:
        return MonitorModel(
            forecaster=self.forecaster,
            provider=self.provider,
            log=self.log,
            policy=MonitoringPolicy(),
            calendar=self.calendar,
            clock=self.clock,
        )


def build_serving(settings: Settings) -> ServingContainer:
    registry = FileModelRegistry(settings.models_dir)
    version = registry.production_version()
    if version is None:
        raise ModelNotFoundError("Nenhum modelo em produção. Execute `stock-forecast train`.")

    clock = SystemClock()
    calendar = TradingCalendar(B3Holidays())
    quotes = CachedProvider(
        FallbackProvider(
            primary=YahooFinanceProvider(settings.history_start),
            backup=CsvPriceStore(settings.data_dir),
        ),
        settings.quote_cache_seconds,
    )
    return ServingContainer(
        settings=settings,
        forecaster=Forecaster(*registry.load(version)),
        provider=ClosedSessionsProvider(quotes, calendar, clock),
        log=SqliteForecastLog(settings.forecast_log_path),
        calendar=calendar,
        clock=clock,
    )


def build_training(settings: Settings, *, offline: bool = False) -> TrainModel:
    """Monta o treino. Com ``offline``, reproduz o resultado a partir do CSV versionado."""
    # Importação tardia: a imagem de produção não instala PyTorch, statsmodels nem MLflow.
    from stock_forecast.infrastructure.benchmarks import ArimaBenchmark, NaiveBenchmark
    from stock_forecast.infrastructure.lstm_trainer import LstmTrainer
    from stock_forecast.infrastructure.tracking import MlflowTracker

    settings.forecast_log_path.parent.mkdir(parents=True, exist_ok=True)
    clock = SystemClock()
    snapshot = CsvPriceStore(settings.data_dir)
    source: MarketDataProvider = (
        snapshot if offline else YahooFinanceProvider(settings.history_start)
    )
    return TrainModel(
        provider=ClosedSessionsProvider(source, TradingCalendar(B3Holidays()), clock),
        snapshot=snapshot,
        trainer=LstmTrainer(),
        benchmarks=[NaiveBenchmark(), ArimaBenchmark()],
        registry=FileModelRegistry(settings.models_dir),
        tracker=MlflowTracker(settings.mlflow_uri, settings.ticker),
        policy=PromotionPolicy(),
        clock=clock,
    )
