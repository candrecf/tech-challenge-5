import numpy as np
import pytest

from stock_forecast.domain.errors import InsufficientHistoryError
from stock_forecast.domain.evaluation import ForecastMetrics, PromotionPolicy


def metrics(rmse):
    return ForecastMetrics(samples=10, mae=rmse, rmse=rmse, mape=1.0, directional_accuracy=50.0)


def test_metrics_match_manual_calculation():
    result = ForecastMetrics.compute(
        actual=np.array([10.0, 20.0]),
        predicted=np.array([11.0, 17.0]),
        previous=np.array([9.0, 19.0]),
    )
    assert result.mae == pytest.approx(2.0)
    assert result.rmse == pytest.approx(np.sqrt(5))
    assert result.mape == pytest.approx(12.5)
    assert result.directional_accuracy == pytest.approx(50.0)


def test_naive_forecast_has_no_direction():
    previous = np.array([10.0, 11.0])
    result = ForecastMetrics.compute(np.array([11.0, 12.0]), previous, previous)
    assert result.directional_accuracy is None


def test_metrics_reject_bad_input():
    with pytest.raises(ValueError, match="mesmo tamanho"):
        ForecastMetrics.compute(np.ones(2), np.ones(3), np.ones(2))
    with pytest.raises(InsufficientHistoryError):
        ForecastMetrics.compute(np.array([]), np.array([]), np.array([]))


@pytest.mark.parametrize(
    ("candidate", "baseline", "production", "approved"),
    [
        (1.00, 1.00, None, True),
        (1.005, 1.00, None, True),
        (1.02, 1.00, None, False),
        (0.95, 1.00, 0.90, False),
        (0.90, 1.00, 0.95, True),
    ],
)
def test_promotion_policy(candidate, baseline, production, approved):
    decision = PromotionPolicy(tolerance=0.01).decide(
        metrics(candidate),
        metrics(baseline),
        None if production is None else metrics(production),
    )
    assert decision.approved is approved
    assert len(decision.reasons) == (1 if production is None else 2)
