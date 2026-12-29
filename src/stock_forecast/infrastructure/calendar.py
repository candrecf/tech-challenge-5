"""Relógio do sistema e feriados da B3."""

from datetime import UTC, date, datetime

import holidays


class SystemClock:
    def now(self) -> datetime:
        return datetime.now(UTC)


class B3Holidays:
    def __init__(self) -> None:
        self._holidays = holidays.financial_holidays("BVMF")

    def is_holiday(self, day: date) -> bool:
        return day in self._holidays
