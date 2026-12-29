"""Treino, serialização, registro e rastreamento com as bibliotecas reais."""

import mlflow
import numpy as np
import pytest

from stock_forecast.domain.errors import ModelNotFoundError
from stock_forecast.domain.features import build_dataset
from stock_forecast.infrastructure.benchmarks import ArimaBenchmark, NaiveBenchmark
from stock_forecast.infrastructure.lstm_trainer import LstmHyperparameters, LstmTrainer
from stock_forecast.infrastructure.model_registry import FileModelRegistry
from stock_forecast.infrastructure.onnx_model import OnnxReturnModel
from stock_forecast.infrastructure.tracking import MlflowTracker
from tests.conftest import make_series

FAST = LstmHyperparameters(hidden_size=4, max_epochs=2)


@pytest.fixture(scope="module")
def dataset():
    return build_dataset(make_series(250).as_array(), 10)


@pytest.fixture(scope="module")
def trained(dataset):
    return LstmTrainer(FAST).train(dataset.slice(0, 150), dataset.slice(150, 200))


def test_serialized_model_keeps_predictions_for_any_batch_size(trained, dataset):
    restored = OnnxReturnModel(trained.payload)
    batch = restored.predict(dataset.windows)
    assert batch.shape == (len(dataset),)
    one_by_one = [restored.predict(dataset.windows[i : i + 1])[0] for i in range(5)]
    np.testing.assert_allclose(batch[:5], one_by_one, atol=1e-6)


def test_training_is_reproducible(trained, dataset):
    again = LstmTrainer(FAST).train(dataset.slice(0, 150), dataset.slice(150, 200))
    np.testing.assert_allclose(
        again.model.predict(dataset.windows), trained.model.predict(dataset.windows), atol=1e-7
    )


@pytest.mark.parametrize("benchmark", [NaiveBenchmark(), ArimaBenchmark((1, 1, 0))])
def test_benchmarks_do_not_use_the_future(benchmark, series):
    closes = series.as_array()
    changed = closes.copy()
    changed[-1] *= 2  # o último preço só poderia influenciar previsões posteriores
    original = benchmark.predict_from(closes, 380)
    assert original.shape == (20,)
    np.testing.assert_allclose(benchmark.predict_from(changed, 380), original)


def test_registry_round_trip_promotion_and_rollback(tmp_path, trained, make_card, dataset):
    registry = FileModelRegistry(tmp_path)
    assert registry.production_version() is None
    for version in ("v1", "v2"):
        registry.save(make_card(version=version), trained.payload)
        registry.promote(version)
    assert registry.production_version() == "v2"
    registry.promote("v1")
    assert registry.production_version() == "v1"

    card, model = registry.load("v1")
    assert card == make_card(version="v1")
    np.testing.assert_allclose(
        model.predict(dataset.windows), trained.model.predict(dataset.windows)
    )


def test_registry_rejects_unknown_tampered_and_repeated_versions(tmp_path, trained, make_card):
    registry = FileModelRegistry(tmp_path)
    registry.save(make_card(version="v1"), trained.payload)
    with pytest.raises(FileExistsError):
        registry.save(make_card(version="v1"), trained.payload)
    for operation in (registry.promote, registry.load):
        with pytest.raises(ModelNotFoundError):
            operation("../v1")
    (tmp_path / "v1" / "model.onnx").write_bytes(b"adulterado")
    with pytest.raises(ModelNotFoundError, match="corrompido"):
        registry.load("v1")


def test_experiment_is_tracked(tmp_path, make_card):
    uri = f"sqlite:///{tmp_path}/mlflow.db"
    MlflowTracker(uri, "teste").log(make_card(), approved=True)
    (run,) = mlflow.search_runs(experiment_names=["teste"], output_format="list")
    assert run.data.metrics["test_rmse"] == 0.5
    assert run.data.tags["approved"] == "true"
