import numpy as np
import pytest

from stock_forecast.domain.errors import InsufficientHistoryError
from stock_forecast.domain.features import (
    build_dataset,
    compute_features,
    latest_window,
    required_history,
)

LOOKBACK = 10


@pytest.fixture
def closes(series):
    return series.as_array()


def test_target_is_the_return_right_after_each_window(closes):
    dataset = build_dataset(closes, LOOKBACK)
    np.testing.assert_allclose(dataset.next_closes, closes[required_history(LOOKBACK) :])
    np.testing.assert_allclose(dataset.base_closes * np.exp(dataset.targets), dataset.next_closes)


def test_training_and_serving_build_identical_windows(closes):
    """Sem training-serving skew: a janela servida é a mesma do treino."""
    dataset = build_dataset(closes, LOOKBACK)
    for index in (0, 57, len(dataset) - 1):
        known = closes[: required_history(LOOKBACK) + index]
        np.testing.assert_allclose(latest_window(known, LOOKBACK)[0], dataset.windows[index])


def test_features_never_look_ahead(closes):
    changed = closes.copy()
    changed[300:] *= 3
    original, modified = compute_features(closes), compute_features(changed)
    boundary = 300 - required_history(1) + 1
    np.testing.assert_array_equal(original[:boundary], modified[:boundary])
    assert not np.allclose(original[boundary], modified[boundary])


def test_short_history_is_rejected(closes):
    with pytest.raises(InsufficientHistoryError):
        latest_window(closes[: required_history(LOOKBACK) - 1], LOOKBACK)
    with pytest.raises(InsufficientHistoryError):
        build_dataset(closes[: required_history(LOOKBACK)], LOOKBACK)
    with pytest.raises(InsufficientHistoryError):
        compute_features(closes[:5])


def test_slice_rejects_invalid_limits(closes):
    with pytest.raises(InsufficientHistoryError):
        build_dataset(closes, LOOKBACK).slice(-10, 5)
