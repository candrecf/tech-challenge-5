"""Linha de comando usada localmente e pelos workflows do GitHub Actions."""

import argparse
import logging
import sys
from collections.abc import Sequence

from pydantic import TypeAdapter

from stock_forecast.application.train_model import TrainingConfig
from stock_forecast.composition import build_serving, build_training
from stock_forecast.domain.errors import DomainError
from stock_forecast.domain.evaluation import ForecastMetrics
from stock_forecast.domain.market import Ticker
from stock_forecast.domain.monitoring import ModelStatus, MonitoringReport
from stock_forecast.infrastructure.model_registry import FileModelRegistry
from stock_forecast.settings import Settings

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_ATTENTION = 2  # candidato reprovado ou modelo degradado


def main(arguments: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    options = _parser().parse_args(arguments)
    settings = Settings()
    try:
        match options.command:
            case "train":
                return _train(settings, offline=options.offline)
            case "monitor":
                return _monitor(settings)
            case "promote":
                return _promote(settings, options.version)
            case _:
                return _list_models(settings)
    except DomainError as error:
        print(f"Erro: {error}", file=sys.stderr)
        return EXIT_ERROR


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="stock-forecast", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="treina, avalia e promove se aprovado")
    train.add_argument(
        "--offline", action="store_true", help="usa as cotações versionadas em data/"
    )
    commands.add_parser("monitor", help="emite o relatório de saúde do modelo em JSON")
    commands.add_parser("models", help="lista as versões registradas")
    promote = commands.add_parser("promote", help="põe uma versão em produção (rollback)")
    promote.add_argument("version")
    return parser


def _train(settings: Settings, *, offline: bool) -> int:
    config = TrainingConfig(ticker=Ticker(settings.ticker))
    outcome = build_training(settings, offline=offline).execute(config)
    card = outcome.card
    print(f"\nModelo {card.version} ({card.algorithm}) - {card.ticker}")
    print(f"Teste: {card.test_metrics.samples} pregões até {card.test_end}\n")
    print(f"{'':10}{'MAE':>9}{'RMSE':>9}{'MAPE':>9}{'Direção':>10}")
    for name, metrics in {card.algorithm: card.test_metrics, **card.benchmarks}.items():
        print(_metrics_row(name, metrics))
    print(
        f"\nIntervalo de {card.error_band.confidence:.0%}: "
        f"cobertura real de {card.interval_coverage:.1f}%"
    )
    for reason in outcome.decision.reasons:
        print(f"- {reason}")
    print("APROVADO: em produção." if outcome.decision.approved else "REPROVADO: não promovido.")
    return EXIT_OK if outcome.decision.approved else EXIT_ATTENTION


def _metrics_row(name: str, metrics: ForecastMetrics) -> str:
    direction = metrics.directional_accuracy
    shown = "-" if direction is None else f"{direction:.1f}%"
    return f"{name:10}{metrics.mae:9.4f}{metrics.rmse:9.4f}{metrics.mape:8.3f}%{shown:>10}"


def _monitor(settings: Settings) -> int:
    report = build_serving(settings).monitor_model.execute(settings.monitoring_sessions)
    print(TypeAdapter(MonitoringReport).dump_json(report, indent=2).decode())
    match report.diagnosis.status:
        case ModelStatus.UNKNOWN:
            return EXIT_ERROR
        case ModelStatus.DEGRADED:
            return EXIT_ATTENTION
        case _:
            return EXIT_OK


def _promote(settings: Settings, version: str) -> int:
    FileModelRegistry(settings.models_dir).promote(version)
    print(f"Versão {version} em produção.")
    return EXIT_OK


def _list_models(settings: Settings) -> int:
    registry = FileModelRegistry(settings.models_dir)
    production = registry.production_version()
    for version in registry.versions():
        print(f"{version}{'  <- produção' if version == production else ''}")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
