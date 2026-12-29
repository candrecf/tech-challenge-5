import pytest

from stock_forecast.composition import build_serving, build_training
from stock_forecast.domain.errors import ModelNotFoundError
from stock_forecast.domain.features import build_dataset
from stock_forecast.domain.ports import TrainedModel
from stock_forecast.infrastructure.lstm_trainer import LstmHyperparameters, LstmTrainer
from stock_forecast.infrastructure.model_registry import FileModelRegistry
from stock_forecast.settings import Settings
from tests.conftest import make_series


@pytest.fixture
def settings(tmp_path):
    return Settings(
        models_dir=tmp_path / "models",
        data_dir=tmp_path / "data",
        forecast_log_path=tmp_path / "var" / "forecasts.db",
        _env_file=None,
    )


@pytest.fixture
def trained() -> TrainedModel:
    dataset = build_dataset(make_series(200).as_array(), 10)
    trainer = LstmTrainer(LstmHyperparameters(hidden_size=4, max_epochs=1))
    return trainer.train(dataset.slice(0, 100), dataset.slice(100, 150))


def test_serving_requires_a_production_model(settings):
    with pytest.raises(ModelNotFoundError, match="Nenhum modelo em produção"):
        build_serving(settings)


def test_serving_loads_the_production_version(settings, make_card, trained):
    registry = FileModelRegistry(settings.models_dir)
    registry.save(make_card(version="v1"), trained.payload)
    registry.promote("v1")
    container = build_serving(settings)
    forecast = container.predict_from_closes.execute(make_series(60).closes)
    assert forecast.model_version == "v1"


def test_training_graph_is_buildable_offline(settings):
    assert build_training(settings, offline=True) is not None
