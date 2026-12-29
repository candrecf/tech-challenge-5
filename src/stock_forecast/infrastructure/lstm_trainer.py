"""Treino da LSTM em PyTorch e serialização para ONNX."""

import copy
import io
import logging
from dataclasses import asdict, dataclass

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, TensorDataset

from stock_forecast.domain.features import SupervisedDataset
from stock_forecast.domain.market import FloatArray
from stock_forecast.domain.ports import TrainedModel
from stock_forecast.infrastructure.onnx_model import INPUT_NAME, OUTPUT_NAME, OnnxReturnModel

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class LstmHyperparameters:
    hidden_size: int = 32
    dropout: float = 0.2
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 64
    max_epochs: int = 100
    patience: int = 10
    seed: int = 42


class LstmNetwork(nn.Module):
    """LSTM de uma camada com a normalização embutida.

    As estatísticas do treino viram parte do grafo exportado: não existe um
    scaler separado que possa ser esquecido ou trocado em produção.
    """

    feature_mean: Tensor
    feature_std: Tensor
    target_mean: Tensor
    target_std: Tensor

    def __init__(self, windows: Tensor, targets: Tensor, params: LstmHyperparameters) -> None:
        super().__init__()
        self.register_buffer("feature_mean", windows.mean(dim=(0, 1)))
        self.register_buffer("feature_std", windows.std(dim=(0, 1)))
        self.register_buffer("target_mean", targets.mean())
        self.register_buffer("target_std", targets.std())
        self.lstm = nn.LSTM(windows.shape[2], params.hidden_size, batch_first=True)
        self.dropout = nn.Dropout(params.dropout)
        self.head = nn.Linear(params.hidden_size, 1)

    def forward(self, windows: Tensor) -> Tensor:
        output, _ = self.lstm((windows - self.feature_mean) / self.feature_std)
        scaled: Tensor = self.head(self.dropout(output[:, -1, :])).squeeze(-1)
        return scaled * self.target_std + self.target_mean


class LstmTrainer:
    def __init__(self, params: LstmHyperparameters | None = None) -> None:
        self._params = params or LstmHyperparameters()

    def train(self, train: SupervisedDataset, validation: SupervisedDataset) -> TrainedModel:
        torch.manual_seed(self._params.seed)
        windows, targets = _to_tensors(train)
        network = LstmNetwork(windows, targets, self._params)
        best_epoch = self._fit(network, windows, targets, *_to_tensors(validation))

        payload = _export_to_onnx(network, windows[:1])
        return TrainedModel(
            model=OnnxReturnModel(payload),  # avalia-se o mesmo artefato que vai ao ar
            payload=payload,
            algorithm="LSTM",
            hyperparameters={**asdict(self._params), "best_epoch": best_epoch},
        )

    def _fit(
        self,
        network: LstmNetwork,
        windows: Tensor,
        targets: Tensor,
        validation_windows: Tensor,
        validation_targets: Tensor,
    ) -> int:
        """Treina com early stopping e deixa na rede os melhores pesos."""
        params = self._params
        loader = DataLoader(
            TensorDataset(windows, targets), batch_size=params.batch_size, shuffle=True
        )
        optimizer = torch.optim.Adam(
            network.parameters(), lr=params.learning_rate, weight_decay=params.weight_decay
        )
        huber = nn.HuberLoss()  # menos sensível a dias extremos (ex.: março de 2020)

        def loss_of(batch_windows: Tensor, batch_targets: Tensor) -> Tensor:
            errors = (network(batch_windows) - batch_targets) / network.target_std
            loss: Tensor = huber(errors, torch.zeros_like(errors))
            return loss

        best_loss, best_epoch = float("inf"), 0
        best_weights = copy.deepcopy(network.state_dict())
        for epoch in range(1, params.max_epochs + 1):
            network.train()
            batch_losses: list[float] = []
            for batch_windows, batch_targets in loader:
                optimizer.zero_grad()
                loss = loss_of(batch_windows, batch_targets)
                loss.backward()  # type: ignore[no-untyped-call]
                batch_losses.append(loss.item())
                nn.utils.clip_grad_norm_(network.parameters(), max_norm=1.0)
                optimizer.step()

            network.eval()
            with torch.no_grad():
                validation_loss = loss_of(validation_windows, validation_targets).item()
            improved = validation_loss < best_loss
            logger.info(
                "Época %3d | erro no treino %.4f | erro na validação %.4f%s",
                epoch,
                sum(batch_losses) / len(batch_losses),
                validation_loss,
                "  <- melhor até agora" if improved else "",
            )
            if improved:
                best_loss, best_epoch = validation_loss, epoch
                best_weights = copy.deepcopy(network.state_dict())
            elif epoch - best_epoch >= params.patience:
                break

        logger.info("Fim do treino: ficou a época %d.", best_epoch)
        network.load_state_dict(best_weights)
        network.eval()
        return best_epoch


def _to_tensors(dataset: SupervisedDataset) -> tuple[Tensor, Tensor]:
    return _tensor(dataset.windows), _tensor(dataset.targets)


def _tensor(values: FloatArray) -> Tensor:
    return torch.tensor(values, dtype=torch.float32)


def _export_to_onnx(network: LstmNetwork, sample: Tensor) -> bytes:
    buffer = io.BytesIO()
    torch.onnx.export(
        network,
        (sample,),
        buffer,  # type: ignore[arg-type]
        input_names=[INPUT_NAME],
        output_names=[OUTPUT_NAME],
        dynamic_axes={INPUT_NAME: {0: "batch"}, OUTPUT_NAME: {0: "batch"}},
        dynamo=False,
    )
    return buffer.getvalue()
