from dataclasses import replace
from datetime import timedelta

import numpy as np
import pytest

from stock_forecast.application.market_data import ClosedSessionsProvider
from stock_forecast.domain.errors import InsufficientHistoryError
from stock_forecast.domain.model import ForecastRecord
from stock_forecast.domain.monitoring import ModelStatus
from tests.conftest import CALENDAR, TICKER, FixedClock, InMemoryStore, after_close


def records(container):
    return container.log.list_for(TICKER, container.forecaster.card.version)


def test_forecast_applies_predicted_return_and_interval(container, series):
    forecast = container.predict_from_closes.execute(series.closes)
    assert forecast.predicted_close == pytest.approx(series.last_close * np.exp(0.001))
    assert forecast.lower_bound < forecast.predicted_close < forecast.upper_bound


def test_next_session_forecast_is_logged_only_once(container, series):
    for _ in range(2):
        result = container.predict_next_session.execute()
    assert result.is_fresh
    assert result.reference_date == series.last_date
    assert result.target_date == CALENDAR.next_session(series.last_date)
    assert len(records(container)) == 1


def test_forecast_from_late_quotes_is_flagged_and_not_logged(container):
    container.clock.moment += timedelta(days=10)
    assert not container.predict_next_session.execute().is_fresh
    assert records(container) == []


def test_running_session_is_discarded(series):
    during_session = after_close(series.last_date) - timedelta(hours=7)
    provider = ClosedSessionsProvider(InMemoryStore(series), CALENDAR, FixedClock(during_session))
    assert provider.fetch(TICKER).last_date == series.dates[-2]


def test_monitoring_without_served_forecasts(container):
    report = container.monitor_model.execute(60)
    assert report.replay.samples == report.replay_baseline.samples == 60
    assert report.live is None
    assert report.drift.samples == 120


def test_monitoring_compares_served_forecast_with_actual_close(container, series):
    record = ForecastRecord(
        ticker=TICKER.symbol,
        model_version=container.forecaster.card.version,
        reference_date=series.dates[-2],
        target_date=series.dates[-1],
        last_close=series.closes[-2],
        predicted_close=series.closes[-1] + 0.5,
        created_at=container.clock.now(),
    )
    container.log.add(record)
    future = replace(record, target_date=CALENDAR.next_session(series.last_date))
    container.log.add(future)  # ainda sem fechamento: não entra na conta

    live = container.monitor_model.execute(60).live
    assert live.samples == 1
    assert live.mae == pytest.approx(0.5)


def test_monitoring_refuses_sessions_seen_in_training(container):
    with pytest.raises(InsufficientHistoryError, match="posteriores ao treino"):
        container.monitor_model.execute(200)


def test_monitoring_with_late_quotes_is_inconclusive(container, series):
    container.clock.moment += timedelta(days=10)
    report = container.monitor_model.execute(60)
    assert report.diagnosis.status is ModelStatus.UNKNOWN
    assert report.data_end == series.last_date


def test_live_error_survives_a_stock_split(container, series):
    """Previsão registrada antes de um desdobramento 2:1, histórico já reescalado."""
    container.log.add(
        ForecastRecord(
            ticker=TICKER.symbol,
            model_version=container.forecaster.card.version,
            reference_date=series.dates[-2],
            target_date=series.dates[-1],
            last_close=series.closes[-2] * 2,
            predicted_close=series.closes[-1] * 2,
            created_at=container.clock.now(),
        )
    )
    assert container.monitor_model.execute(60).live.mae == pytest.approx(0)
