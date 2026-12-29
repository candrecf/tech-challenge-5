import numpy as np
import pytest

from stock_forecast.domain.drift import DriftLevel, DriftReport, ReferenceDistribution
from stock_forecast.domain.evaluation import ForecastMetrics
from stock_forecast.domain.model import ErrorBand
from stock_forecast.domain.monitoring import ModelStatus, MonitoringPolicy

STABLE = DriftReport(psi=0.02, samples=120)


def metrics(rmse=1.0, mape=1.0):
    return ForecastMetrics(60, rmse, rmse, mape, 50.0)


def test_same_distribution_is_stable_and_shifted_is_significant():
    rng = np.random.default_rng(0)
    reference = ReferenceDistribution.from_sample(rng.normal(0, 0.01, 2000))
    assert reference.compare(rng.normal(0, 0.01, 1000)).level is DriftLevel.STABLE
    assert reference.compare(rng.normal(0.03, 0.01, 120)).level is DriftLevel.SIGNIFICANT


@pytest.mark.parametrize(
    ("psi", "level"),
    [(0.05, "stable"), (0.10, "moderate"), (0.25, "significant")],
)
def test_drift_levels(psi, level):
    assert DriftReport(psi, 120).level == level


@pytest.mark.parametrize(
    ("recent", "drift", "status"),
    [
        (metrics(), STABLE, ModelStatus.HEALTHY),
        (metrics(), DriftReport(0.3, 120), ModelStatus.WARNING),
        (metrics(mape=1.6), STABLE, ModelStatus.DEGRADED),
        (metrics(rmse=1.2), STABLE, ModelStatus.DEGRADED),
    ],
)
def test_diagnosis(recent, drift, status):
    diagnosis = MonitoringPolicy().diagnose(recent, metrics(), metrics(), drift, is_fresh=True)
    assert diagnosis.status is status
    assert diagnosis.reasons


def test_stale_data_is_never_healthy():
    diagnosis = MonitoringPolicy().diagnose(metrics(), metrics(), metrics(), STABLE, is_fresh=False)
    assert diagnosis.status is ModelStatus.UNKNOWN


def test_error_band_adapts_to_volatility():
    rng = np.random.default_rng(0)
    volatility = np.repeat([0.01, 0.03], 2000)
    errors = rng.normal(0, volatility)
    band = ErrorBand.from_errors(errors, volatility, confidence=0.9)
    assert band.coverage(errors, volatility) == pytest.approx(90, abs=0.5)
    assert band.coverage(errors[2000:], volatility[2000:]) == pytest.approx(90, abs=2)
