"""Caso de uso: medir a saúde do modelo em produção."""

import numpy as np

from stock_forecast.domain.calendar import TradingCalendar
from stock_forecast.domain.errors import InsufficientHistoryError
from stock_forecast.domain.evaluation import ForecastMetrics
from stock_forecast.domain.features import log_returns
from stock_forecast.domain.forecasting import Forecaster
from stock_forecast.domain.market import PriceSeries, Ticker
from stock_forecast.domain.monitoring import MonitoringPolicy, MonitoringReport
from stock_forecast.domain.ports import Clock, ForecastLog, MarketDataProvider


class MonitorModel:
    """Combina duas evidências de desempenho.

    * **live**: previsões realmente servidas, comparadas ao fechamento realizado;
    * **replay**: o modelo atual reaplicado aos pregões recentes, todos posteriores
      ao que o treino viu. Funciona desde o primeiro dia e sobrevive a hospedagens
      com disco efêmero, em que o histórico de previsões se perde.
    """

    def __init__(
        self,
        *,
        forecaster: Forecaster,
        provider: MarketDataProvider,
        log: ForecastLog,
        policy: MonitoringPolicy,
        calendar: TradingCalendar,
        clock: Clock,
        drift_sessions: int = 120,
    ) -> None:
        self._forecaster = forecaster
        self._provider = provider
        self._log = log
        self._policy = policy
        self._calendar = calendar
        self._clock = clock
        self._drift_sessions = drift_sessions

    def execute(self, sessions: int) -> MonitoringReport:
        now = self._clock.now()
        card = self._forecaster.card
        series = self._provider.fetch(Ticker(card.ticker))
        self._ensure_out_of_sample(series, sessions)

        dataset, predicted = self._forecaster.backtest(series, sessions)
        actual, previous = dataset.next_closes, dataset.base_closes
        replay = ForecastMetrics.compute(actual, predicted, previous)
        baseline = ForecastMetrics.compute(actual, previous, previous)

        recent = series.tail(self._drift_sessions + 1)
        drift = card.reference_returns.compare(log_returns(recent.as_array()))
        return MonitoringReport(
            model_version=card.version,
            generated_at=now,
            data_end=series.last_date,
            replay=replay,
            replay_baseline=baseline,
            live=self._evaluate_live(series),
            drift=drift,
            diagnosis=self._policy.diagnose(
                replay,
                baseline,
                card.test_metrics,
                drift,
                is_fresh=series.last_date >= self._calendar.last_closed_session(now),
            ),
        )

    def _ensure_out_of_sample(self, series: PriceSeries, sessions: int) -> None:
        available = sum(day > self._forecaster.card.validation_end for day in series.dates)
        if sessions > available:
            raise InsufficientHistoryError(
                f"Só há {available} pregões posteriores ao treino; foram pedidos {sessions}."
            )

    def _evaluate_live(self, series: PriceSeries) -> ForecastMetrics | None:
        closes = dict(zip(series.dates, series.closes, strict=True))
        records = [
            record
            for record in self._log.list_for(series.ticker, self._forecaster.card.version)
            if record.target_date in closes and record.reference_date in closes
        ]
        if not records:
            return None
        return ForecastMetrics.compute(
            actual=np.array([closes[record.target_date] for record in records]),
            predicted=np.array(
                [
                    # Desdobramentos reescalam o histórico da fonte; o registro acompanha.
                    record.predicted_close * closes[record.reference_date] / record.last_close
                    for record in records
                ]
            ),
            previous=np.array([closes[record.reference_date] for record in records]),
        )
