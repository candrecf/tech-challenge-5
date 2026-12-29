"""Configuração por variáveis de ambiente (prefixo ``APP_``)."""

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="APP_", env_file=".env", extra="ignore")

    ticker: str = "ITUB4.SA"
    history_start: str = "2015-01-01"
    data_dir: Path = Path("data")
    models_dir: Path = Path("models")
    forecast_log_path: Path = Path("var/forecasts.db")
    mlflow_uri: str = "sqlite:///var/mlflow.db"
    quote_cache_seconds: float = Field(default=900, ge=0)
    monitoring_sessions: int = Field(default=60, ge=20)
    # 0 desliga a atualização periódica dos indicadores expostos em /metrics.
    monitoring_refresh_seconds: float = Field(default=3600, ge=0)
