import json
from datetime import timedelta

import pytest

from stock_forecast.application.train_model import TrainingOutcome
from stock_forecast.domain.errors import MarketDataUnavailableError
from stock_forecast.domain.evaluation import PromotionDecision
from stock_forecast.infrastructure.model_registry import FileModelRegistry
from stock_forecast.interfaces import cli


@pytest.fixture(autouse=True)
def models_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("APP_MODELS_DIR", str(tmp_path))
    return tmp_path


@pytest.mark.parametrize(("approved", "code"), [(True, 0), (False, 2)])
def test_train_exit_code_reflects_decision(monkeypatch, capsys, make_card, approved, code):
    class FakeTraining:
        def execute(self, config):
            return TrainingOutcome(make_card(), PromotionDecision(approved, ("motivo",)))

    monkeypatch.setattr(cli, "build_training", lambda settings, offline: FakeTraining())
    assert cli.main(["train"]) == code
    assert "motivo" in capsys.readouterr().out


def test_expected_errors_are_reported(monkeypatch, capsys):
    def unavailable(settings, offline):
        raise MarketDataUnavailableError("sem dados")

    monkeypatch.setattr(cli, "build_training", unavailable)
    assert cli.main(["train"]) == 1
    assert "sem dados" in capsys.readouterr().err


def test_monitor_prints_json(monkeypatch, capsys, container):
    monkeypatch.setattr(cli, "build_serving", lambda settings: container)
    assert cli.main(["monitor"]) in (0, 2)
    assert "diagnosis" in json.loads(capsys.readouterr().out)


def test_list_and_promote(models_dir, make_card, capsys):
    registry = FileModelRegistry(models_dir)
    registry.save(make_card(version="v1"), b"modelo")
    assert cli.main(["promote", "v1"]) == 0
    assert cli.main(["models"]) == 0
    assert "v1  <- produção" in capsys.readouterr().out
    assert cli.main(["promote", "inexistente"]) == 1


def test_monitor_fails_when_quotes_are_late(monkeypatch, container):
    container.clock.moment += timedelta(days=10)
    monkeypatch.setattr(cli, "build_serving", lambda settings: container)
    assert cli.main(["monitor"]) == 1
