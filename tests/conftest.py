"""Dublês e fábricas compartilhados. Nenhum teste acessa a rede."""

from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from stock_forecast.composition import ServingContainer
from stock_forecast.domain.calendar import TradingCalendar
from stock_forecast.domain.drift import ReferenceDistribution
from stock_forecast.domain.evaluation import ForecastMetrics
from stock_forecast.domain.features import FEATURE_NAMES
from stock_forecast.domain.forecasting import Forecaster
from stock_forecast.domain.market import PriceSeries, Ticker
from stock_forecast.domain.model import ErrorBand, ModelCard
from stock_forecast.infrastructure.calendar import B3Holidays
from stock_forecast.infrastructure.forecast_log import SqliteForecastLog
from stock_forecast.settings import Settings

TICKER = Ticker("ITUB4.SA")
CALENDAR = TradingCalendar(B3Holidays())


class FixedClock:
    def __init__(self, moment: datetime) -> None:
        self.moment = moment

    def now(self) -> datetime:
        return self.moment


class InMemoryStore:
    def __init__(self, series: PriceSeries) -> None:
        self.series = series

    def fetch(self, ticker: Ticker) -> PriceSeries:
        return self.series

    def save(self, series: PriceSeries) -> None:
        self.series = series


class ConstantReturnModel:
    def __init__(self, value: float = 0.01) -> None:
        self.value = value

    def predict(self, windows):
        return np.full(len(windows), self.value)


def make_series(size: int = 400, seed: int = 7) -> PriceSeries:
    """Passeio aleatório em pregões reais da B3, a partir de 2/1/2024."""
    days = [date(2024, 1, 2)]
    while len(days) < size:
        days.append(CALENDAR.next_session(days[-1]))
    returns = np.random.default_rng(seed).normal(0, 0.015, size)
    return PriceSeries(TICKER, tuple(days), tuple((30 * np.exp(np.cumsum(returns))).tolist()))


def after_close(day: date) -> datetime:
    """20h em São Paulo: o fechamento do dia já é definitivo."""
    return datetime(day.year, day.month, day.day, 23, tzinfo=UTC)


@pytest.fixture
def series() -> PriceSeries:
    return make_series()


@pytest.fixture
def make_card(series: PriceSeries) -> Callable[..., ModelCard]:
    def factory(**changes: object) -> ModelCard:
        metrics = ForecastMetrics(100, 0.4, 0.5, 1.2, 51.0)
        fields: dict[str, object] = {
            "version": "20250101-000000",
            "ticker": TICKER.symbol,
            "algorithm": "LSTM",
            "created_at": datetime(2025, 1, 1, tzinfo=UTC),
            "lookback": 10,
            "feature_names": FEATURE_NAMES,
            "train_start": series.dates[0],
            "train_end": series.dates[150],
            "validation_end": series.dates[200],
            "test_end": series.dates[250],
            "hyperparameters": {"hidden_size": 32},
            "test_metrics": metrics,
            "benchmarks": {"naive": metrics},
            "interval_coverage": 90.0,
            "error_band": ErrorBand(-1.6, 1.6, 0.9),
            "reference_returns": ReferenceDistribution.from_sample(
                np.random.default_rng(1).normal(0, 0.015, 2000)
            ),
        }
        return ModelCard(**{**fields, **changes})  # type: ignore[arg-type]

    return factory


@pytest.fixture
def container(
    series: PriceSeries, make_card: Callable[..., ModelCard], tmp_path: Path
) -> ServingContainer:
    return ServingContainer(
        settings=Settings(monitoring_refresh_seconds=0, _env_file=None),
        forecaster=Forecaster(make_card(), ConstantReturnModel(0.001)),
        provider=InMemoryStore(series),
        log=SqliteForecastLog(tmp_path / "forecasts.db"),
        calendar=CALENDAR,
        clock=FixedClock(after_close(series.last_date) + timedelta(minutes=5)),
    )
