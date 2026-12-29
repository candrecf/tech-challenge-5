"""Caso de uso: treinar, avaliar e, se aprovado, promover um modelo."""

from collections.abc import Sequence
from dataclasses import dataclass

from stock_forecast.domain.drift import ReferenceDistribution
from stock_forecast.domain.evaluation import (
    ForecastMetrics,
    PromotionDecision,
    PromotionPolicy,
)
from stock_forecast.domain.features import (
    FEATURE_NAMES,
    SupervisedDataset,
    build_dataset,
    required_history,
    window_volatility,
)
from stock_forecast.domain.forecasting import Forecaster, to_prices
from stock_forecast.domain.market import FloatArray, PriceSeries, Ticker
from stock_forecast.domain.model import ErrorBand, ModelCard
from stock_forecast.domain.ports import (
    BenchmarkModel,
    Clock,
    ExperimentTracker,
    MarketDataProvider,
    ModelRegistry,
    ModelTrainer,
    PriceSeriesStore,
    TrainedModel,
)

NAIVE_BENCHMARK = "naive"


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    ticker: Ticker
    lookback: int = 30
    validation_sessions: int = 250  # cerca de um ano de pregões
    test_sessions: int = 250
    confidence: float = 0.90


@dataclass(frozen=True, slots=True)
class TrainingOutcome:
    card: ModelCard
    decision: PromotionDecision


@dataclass(frozen=True, slots=True)
class _Split:
    """Divisão cronológica: o futuro nunca aparece no treino."""

    train: SupervisedDataset
    validation: SupervisedDataset
    test: SupervisedDataset


class TrainModel:
    def __init__(
        self,
        *,
        provider: MarketDataProvider,
        snapshot: PriceSeriesStore,
        trainer: ModelTrainer,
        benchmarks: Sequence[BenchmarkModel],
        registry: ModelRegistry,
        tracker: ExperimentTracker,
        policy: PromotionPolicy,
        clock: Clock,
    ) -> None:
        self._provider = provider
        self._snapshot = snapshot
        self._trainer = trainer
        self._benchmarks = benchmarks
        self._registry = registry
        self._tracker = tracker
        self._policy = policy
        self._clock = clock

    def execute(self, config: TrainingConfig) -> TrainingOutcome:
        series = self._provider.fetch(config.ticker)
        self._snapshot.save(series)

        split = _split(build_dataset(series.as_array(), config.lookback), config)
        trained = self._trainer.train(split.train, split.validation)
        card = self._describe(config, series, split, trained)
        decision = self._policy.decide(
            candidate=card.test_metrics,
            baseline=card.benchmarks[NAIVE_BENCHMARK],
            production=self._evaluate_production(series, config.test_sessions),
        )

        self._registry.save(card, trained.payload)
        if decision.approved:
            self._registry.promote(card.version)
        self._tracker.log(card, approved=decision.approved)
        return TrainingOutcome(card, decision)

    def _describe(
        self,
        config: TrainingConfig,
        series: PriceSeries,
        split: _Split,
        trained: TrainedModel,
    ) -> ModelCard:
        created_at = self._clock.now()
        band = ErrorBand.from_errors(
            split.validation.targets - trained.model.predict(split.validation.windows),
            window_volatility(split.validation.windows),
            config.confidence,
        )
        predicted_returns = trained.model.predict(split.test.windows)
        first_target = required_history(config.lookback)
        train_size = len(split.train)
        return ModelCard(
            version=created_at.strftime("%Y%m%d-%H%M%S"),
            ticker=config.ticker.symbol,
            algorithm=trained.algorithm,
            created_at=created_at,
            lookback=config.lookback,
            feature_names=FEATURE_NAMES,
            train_start=series.dates[0],
            train_end=series.dates[first_target + train_size - 1],
            validation_end=series.dates[first_target + train_size + len(split.validation) - 1],
            test_end=series.last_date,
            hyperparameters=trained.hyperparameters,
            test_metrics=_measure(split.test, to_prices(split.test.base_closes, predicted_returns)),
            benchmarks=self._evaluate_benchmarks(series, split.test),
            interval_coverage=band.coverage(
                split.test.targets - predicted_returns, window_volatility(split.test.windows)
            ),
            error_band=band,
            reference_returns=ReferenceDistribution.from_sample(split.train.targets),
        )

    def _evaluate_benchmarks(
        self, series: PriceSeries, test: SupervisedDataset
    ) -> dict[str, ForecastMetrics]:
        closes = series.as_array()
        start = len(closes) - len(test)
        return {
            benchmark.name: _measure(test, benchmark.predict_from(closes, start))
            for benchmark in self._benchmarks
        }

    def _evaluate_production(self, series: PriceSeries, sessions: int) -> ForecastMetrics | None:
        """Mede o modelo atual nos mesmos pregões de teste do candidato."""
        version = self._registry.production_version()
        if version is None:
            return None
        dataset, predicted = Forecaster(*self._registry.load(version)).backtest(series, sessions)
        return _measure(dataset, predicted)


def _split(dataset: SupervisedDataset, config: TrainingConfig) -> _Split:
    test_start = len(dataset) - config.test_sessions
    validation_start = test_start - config.validation_sessions
    return _Split(
        train=dataset.slice(0, validation_start),
        validation=dataset.slice(validation_start, test_start),
        test=dataset.slice(test_start, len(dataset)),
    )


def _measure(dataset: SupervisedDataset, predicted: FloatArray) -> ForecastMetrics:
    return ForecastMetrics.compute(dataset.next_closes, predicted, dataset.base_closes)
