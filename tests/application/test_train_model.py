from datetime import timedelta

import numpy as np
import pytest

from stock_forecast.application.train_model import TrainingConfig, TrainModel
from stock_forecast.domain.errors import InsufficientHistoryError
from stock_forecast.domain.evaluation import PromotionPolicy
from stock_forecast.domain.ports import TrainedModel
from tests.conftest import (
    TICKER,
    ConstantReturnModel,
    FixedClock,
    InMemoryStore,
    after_close,
    make_series,
)

CONFIG = TrainingConfig(ticker=TICKER, lookback=10, validation_sessions=60, test_sessions=60)


class SpyTrainer:
    def __init__(self, predicted_return):
        self.model = ConstantReturnModel(predicted_return)

    def train(self, train, validation):
        self.train_set, self.validation_set = train, validation
        return TrainedModel(self.model, b"payload", "LSTM", {"hidden_size": 8})


class NaiveStub:
    name = "naive"

    def predict_from(self, closes, start):
        return closes[start - 1 : -1]


class InMemoryRegistry:
    def __init__(self):
        self.saved, self.production = {}, None

    def save(self, card, payload):
        self.saved[card.version] = card

    def promote(self, version):
        self.production = version

    def production_version(self):
        return self.production

    def load(self, version):
        return self.saved[version], ConstantReturnModel(0.0)


class SpyTracker:
    def __init__(self):
        self.runs = []

    def log(self, card, *, approved):
        self.runs.append((card.version, approved))


@pytest.fixture
def scenario(series):
    class Scenario:
        store = InMemoryStore(series)
        registry = InMemoryRegistry()
        tracker = SpyTracker()
        clock = FixedClock(after_close(series.last_date))

        def run(self, predicted_return):
            self.trainer = SpyTrainer(predicted_return)
            return TrainModel(
                provider=self.store,
                snapshot=self.store,
                trainer=self.trainer,
                benchmarks=[NaiveStub()],
                registry=self.registry,
                tracker=self.tracker,
                policy=PromotionPolicy(),
                clock=self.clock,
            ).execute(CONFIG)

    return Scenario()


def test_good_candidate_is_saved_promoted_and_tracked(scenario):
    outcome = scenario.run(predicted_return=0.0)
    assert outcome.decision.approved
    assert scenario.registry.production == outcome.card.version
    assert scenario.tracker.runs == [(outcome.card.version, True)]


def test_bad_candidate_is_kept_for_audit_but_not_promoted(scenario):
    outcome = scenario.run(predicted_return=0.05)
    assert not outcome.decision.approved
    assert outcome.card.version in scenario.registry.saved
    assert scenario.registry.production is None


def test_new_candidate_must_not_lose_to_production(scenario):
    first = scenario.run(predicted_return=0.0)
    scenario.clock.moment += timedelta(days=1)
    second = scenario.run(predicted_return=0.05)
    assert any("produção" in reason for reason in second.decision.reasons)
    assert scenario.registry.production == first.card.version


def test_split_is_chronological(scenario, series):
    card = scenario.run(predicted_return=0.0).card
    closes = series.as_array()
    np.testing.assert_allclose(scenario.trainer.validation_set.next_closes, closes[-120:-60])
    np.testing.assert_allclose(scenario.trainer.train_set.next_closes[-1], closes[-121])
    assert card.train_end == series.dates[-121]
    assert card.validation_end == series.dates[-61]
    assert card.test_metrics.samples == 60


def test_short_history_is_rejected(scenario):
    scenario.store.series = make_series(100)
    with pytest.raises(InsufficientHistoryError):
        scenario.run(predicted_return=0.0)
