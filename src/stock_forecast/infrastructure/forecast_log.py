"""Histórico das previsões servidas, em SQLite."""

import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import closing, contextmanager
from datetime import date, datetime
from pathlib import Path

from stock_forecast.domain.market import Ticker
from stock_forecast.domain.model import ForecastRecord

# A chave primária garante uma previsão por pregão e versão do modelo,
# não importa quantas vezes o endpoint seja chamado.
_SCHEMA = """
CREATE TABLE IF NOT EXISTS forecasts (
    ticker TEXT NOT NULL,
    model_version TEXT NOT NULL,
    reference_date TEXT NOT NULL,
    target_date TEXT NOT NULL,
    last_close REAL NOT NULL,
    predicted_close REAL NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (ticker, model_version, target_date)
)
"""


class SqliteForecastLog:
    def __init__(self, path: Path) -> None:
        self._path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as connection:
            connection.execute(_SCHEMA)

    def add(self, record: ForecastRecord) -> None:
        with self._connection() as connection:
            connection.execute(
                "INSERT OR IGNORE INTO forecasts VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    record.ticker,
                    record.model_version,
                    record.reference_date.isoformat(),
                    record.target_date.isoformat(),
                    record.last_close,
                    record.predicted_close,
                    record.created_at.isoformat(),
                ),
            )

    def list_for(self, ticker: Ticker, model_version: str) -> Sequence[ForecastRecord]:
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT ticker, model_version, reference_date, target_date, last_close, "
                "predicted_close, created_at FROM forecasts "
                "WHERE ticker = ? AND model_version = ? ORDER BY target_date",
                (ticker.symbol, model_version),
            ).fetchall()
        return [
            ForecastRecord(
                ticker=row[0],
                model_version=row[1],
                reference_date=date.fromisoformat(row[2]),
                target_date=date.fromisoformat(row[3]),
                last_close=row[4],
                predicted_close=row[5],
                created_at=datetime.fromisoformat(row[6]),
            )
            for row in rows
        ]

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        """Uma conexão por operação: seguro com as threads da API."""
        with closing(sqlite3.connect(self._path)) as connection, connection:
            yield connection
