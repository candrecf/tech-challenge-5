from datetime import UTC, date, datetime

import pytest

from tests.conftest import CALENDAR


@pytest.mark.parametrize(
    ("day", "expected"),
    [
        (date(2026, 12, 28), date(2026, 12, 29)),
        (date(2026, 12, 30), date(2027, 1, 4)),  # 31/12, feriado e fim de semana
        (date(2027, 2, 5), date(2027, 2, 10)),  # Carnaval
    ],
)
def test_next_session(day, expected):
    assert CALENDAR.next_session(day) == expected


@pytest.mark.parametrize(
    ("now", "expected"),
    [
        (datetime(2026, 12, 29, 17, tzinfo=UTC), date(2026, 12, 28)),  # 14h: em andamento
        (datetime(2026, 12, 29, 22, tzinfo=UTC), date(2026, 12, 29)),  # 19h: encerrado
        (datetime(2026, 12, 30, 1, tzinfo=UTC), date(2026, 12, 29)),  # 22h do dia 29
        (datetime(2026, 12, 27, 15, tzinfo=UTC), date(2026, 12, 23)),  # domingo pós-Natal
    ],
)
def test_last_closed_session(now, expected):
    assert CALENDAR.last_closed_session(now) == expected
