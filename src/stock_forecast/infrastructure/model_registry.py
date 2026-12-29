"""Registro de modelos em arquivos, versionado junto com o código.

models/
  production.json        ponteiro para a versão no ar
  <versão>/model.onnx    modelo serializado
  <versão>/card.json     métricas, hiperparâmetros e período dos dados
  <versão>/model.sha256  integridade do artefato
"""

import hashlib
import json
from pathlib import Path

from pydantic import TypeAdapter

from stock_forecast.domain.errors import ModelNotFoundError
from stock_forecast.domain.model import ModelCard
from stock_forecast.domain.ports import ReturnModel
from stock_forecast.infrastructure.onnx_model import OnnxReturnModel

_CARD_ADAPTER = TypeAdapter(ModelCard)


class FileModelRegistry:
    def __init__(self, directory: Path) -> None:
        self._directory = directory

    @property
    def _pointer(self) -> Path:
        return self._directory / "production.json"

    def save(self, card: ModelCard, payload: bytes) -> None:
        folder = self._directory / card.version
        folder.mkdir(parents=True, exist_ok=False)  # versões são imutáveis
        (folder / "model.onnx").write_bytes(payload)
        (folder / "card.json").write_bytes(_CARD_ADAPTER.dump_json(card, indent=2))
        (folder / "model.sha256").write_text(_digest(payload) + "\n")

    def promote(self, version: str) -> None:
        if version not in self.versions():
            raise ModelNotFoundError(f"Versão {version!r} não existe no registro.")
        temporary = self._pointer.with_suffix(".tmp")
        temporary.write_text(json.dumps({"version": version}, indent=2) + "\n")
        temporary.replace(self._pointer)  # troca atômica

    def production_version(self) -> str | None:
        if not self._pointer.exists():
            return None
        return str(json.loads(self._pointer.read_text())["version"])

    def versions(self) -> list[str]:
        return sorted(path.parent.name for path in self._directory.glob("*/card.json"))

    def load(self, version: str) -> tuple[ModelCard, ReturnModel]:
        if version not in self.versions():
            raise ModelNotFoundError(f"Versão {version!r} não existe no registro.")
        folder = self._directory / version
        payload = (folder / "model.onnx").read_bytes()
        if _digest(payload) != (folder / "model.sha256").read_text().strip():
            raise ModelNotFoundError(f"O artefato da versão {version!r} está corrompido.")
        card = _CARD_ADAPTER.validate_json((folder / "card.json").read_bytes())
        return card, OnnxReturnModel(payload)


def _digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()
