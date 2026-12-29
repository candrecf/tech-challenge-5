"""O modelo que está no repositório precisa funcionar: é ele que vai ao ar."""

import json
from pathlib import Path

import pytest

from stock_forecast.domain.features import FEATURE_NAMES
from stock_forecast.domain.forecasting import Forecaster
from stock_forecast.infrastructure.model_registry import FileModelRegistry

ROOT = Path(__file__).parents[1]


@pytest.fixture
def forecaster() -> Forecaster:
    registry = FileModelRegistry(ROOT / "models")
    version = registry.production_version()
    assert version is not None
    return Forecaster(*registry.load(version))


def test_production_model_predicts_the_documented_example(forecaster):
    closes = json.loads((ROOT / "docs" / "exemplo-requisicao.json").read_text())["closes"]
    forecast = forecaster.forecast(tuple(closes))
    assert forecast.lower_bound < forecast.predicted_close < forecast.upper_bound
    assert abs(forecast.expected_change_percent) < 5


def test_production_model_was_trained_with_the_current_features(forecaster):
    assert forecaster.card.feature_names == FEATURE_NAMES
