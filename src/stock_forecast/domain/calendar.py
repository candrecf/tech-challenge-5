"""Calendário de pregões da B3."""

from datetime import date, datetime, time, timedelta
from typing import Protocol
from zoneinfo import ZoneInfo

B3_TIMEZONE = ZoneInfo("America/Sao_Paulo")

# O pregão regular termina antes das 18h; a folga cobre o leilão de fechamento
# e o atraso da fonte de dados.
_CLOSE_CONFIRMED_AT = time(18, 30)


class HolidayCalendar(Protocol):
    def is_holiday(self, day: date) -> bool: ...


class TradingCalendar:
    def __init__(self, holidays: HolidayCalendar) -> None:
        self._holidays = holidays

    def is_session(self, day: date) -> bool:
        saturday = 5
        return day.weekday() < saturday and not self._holidays.is_holiday(day)

    def next_session(self, day: date) -> date:
        candidate = day + timedelta(days=1)
        while not self.is_session(candidate):
            candidate += timedelta(days=1)
        return candidate

    def last_closed_session(self, now: datetime) -> date:
        """Último pregão com fechamento definitivo no instante ``now``."""
        local = now.astimezone(B3_TIMEZONE)
        candidate = local.date()
        if local.time() < _CLOSE_CONFIRMED_AT:
            candidate -= timedelta(days=1)
        while not self.is_session(candidate):
            candidate -= timedelta(days=1)
        return candidate
