"""Rastreamento de experimentos com MLflow."""

from dataclasses import asdict

import mlflow

from stock_forecast.domain.model import ModelCard


class MlflowTracker:
    def __init__(self, tracking_uri: str, experiment: str) -> None:
        self._tracking_uri = tracking_uri
        self._experiment = experiment

    def log(self, card: ModelCard, *, approved: bool) -> None:
        mlflow.set_tracking_uri(self._tracking_uri)
        mlflow.set_experiment(self._experiment)
        with mlflow.start_run(run_name=card.version):
            mlflow.set_tags({"ticker": card.ticker, "algorithm": card.algorithm})
            mlflow.set_tag("approved", str(approved).lower())
            mlflow.log_params({**card.hyperparameters, "lookback": card.lookback})
            for prefix, metrics in {"test": card.test_metrics, **card.benchmarks}.items():
                mlflow.log_metrics(
                    {
                        f"{prefix}_{name}": value
                        for name, value in asdict(metrics).items()
                        if value is not None
                    }
                )
            mlflow.log_metric("interval_coverage", card.interval_coverage)
