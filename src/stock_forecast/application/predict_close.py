"""Casos de uso de previsão servidos pela API."""

from dataclasses import dataclass
from datetime import date

from stock_forecast.domain.calendar import TradingCalendar
from stock_forecast.domain.forecasting import Forecaster
from stock_forecast.domain.market import Ticker
from stock_forecast.domain.model import Forecast, ForecastRecord
from stock_forecast.domain.ports import Clock, ForecastLog, MarketDataProvider


@dataclass(frozen=True, slots=True)
class NextSessionForecast:
    forecast: Forecast
    reference_date: date  # último fechamento usado
    target_date: date  # pregão previsto
    is_fresh: bool  # falso quando a fonte está atrasada em relação ao calendário


class PredictFromCloses:
    """Prevê a partir de fechamentos enviados por quem chama."""

    def __init__(self, forecaster: Forecaster) -> None:
        self._forecaster = forecaster

    def execute(self, closes: tuple[float, ...]) -> Forecast:
        return self._forecaster.forecast(closes)


class PredictNextSession:
    """Busca as cotações, prevê o próximo pregão e registra a previsão."""

    def __init__(
        self,
        *,
        forecaster: Forecaster,
        provider: MarketDataProvider,
        log: ForecastLog,
        calendar: TradingCalendar,
        clock: Clock,
    ) -> None:
        self._forecaster = forecaster
        self._provider = provider
        self._log = log
        self._calendar = calendar
        self._clock = clock

    def execute(self) -> NextSessionForecast:
        now = self._clock.now()
        series = self._provider.fetch(Ticker(self._forecaster.card.ticker))
        forecast = self._forecaster.forecast(series.closes)
        result = NextSessionForecast(
            forecast=forecast,
            reference_date=series.last_date,
            target_date=self._calendar.next_session(series.last_date),
            is_fresh=series.last_date >= self._calendar.last_closed_session(now),
        )
        if result.is_fresh:  # previsão atrasada não é evidência de desempenho
            self._log.add(
                ForecastRecord(
                    ticker=series.ticker.symbol,
                    model_version=forecast.model_version,
                    reference_date=result.reference_date,
                    target_date=result.target_date,
                    last_close=forecast.last_close,
                    predicted_close=forecast.predicted_close,
                    created_at=now,
                )
            )
        return result
