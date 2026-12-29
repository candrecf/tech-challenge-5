"""Acesso a cotações restrito a pregões já encerrados."""

from stock_forecast.domain.calendar import TradingCalendar
from stock_forecast.domain.market import PriceSeries, Ticker
from stock_forecast.domain.ports import Clock, MarketDataProvider


class ClosedSessionsProvider:
    """Descarta o pregão em andamento.

    Durante o dia a fonte devolve o preço corrente como se fosse fechamento;
    usá-lo contaminaria treino, previsão e monitoramento.
    """

    def __init__(
        self, provider: MarketDataProvider, calendar: TradingCalendar, clock: Clock
    ) -> None:
        self._provider = provider
        self._calendar = calendar
        self._clock = clock

    def fetch(self, ticker: Ticker) -> PriceSeries:
        series = self._provider.fetch(ticker)
        return series.until(self._calendar.last_closed_session(self._clock.now()))
