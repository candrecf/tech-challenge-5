"""Detecção de data drift pelo Population Stability Index (PSI)."""

from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from stock_forecast.domain.market import FloatArray

# Poucas faixas de propósito: sem drift algum, o PSI esperado é da ordem de
# (faixas - 1) / amostras. Com 10 faixas e janelas curtas o ruído já passaria de 0,1.
_BINS = 5
_MIN_SHARE = 1e-4


class DriftLevel(StrEnum):
    STABLE = "stable"
    MODERATE = "moderate"
    SIGNIFICANT = "significant"


@dataclass(frozen=True, slots=True)
class DriftReport:
    psi: float
    samples: int

    @property
    def level(self) -> DriftLevel:
        """Faixas usuais do PSI: < 0,10 estável; < 0,25 moderado."""
        if self.psi < 0.10:  # noqa: PLR2004
            return DriftLevel.STABLE
        if self.psi < 0.25:  # noqa: PLR2004
            return DriftLevel.MODERATE
        return DriftLevel.SIGNIFICANT


@dataclass(frozen=True, slots=True)
class ReferenceDistribution:
    """Resumo da distribuição de treino, salvo junto com o modelo."""

    edges: tuple[float, ...]  # cortes internos entre as faixas
    shares: tuple[float, ...]

    @classmethod
    def from_sample(cls, sample: FloatArray) -> "ReferenceDistribution":
        edges = np.quantile(sample, np.linspace(0, 1, _BINS + 1)[1:-1])
        return cls(tuple(edges.tolist()), tuple(_shares(sample, edges).tolist()))

    def compare(self, sample: FloatArray) -> DriftReport:
        expected = np.asarray(self.shares)
        observed = _shares(sample, np.asarray(self.edges))
        psi = float(np.sum((observed - expected) * np.log(observed / expected)))
        return DriftReport(psi=psi, samples=len(sample))


def _shares(sample: FloatArray, edges: FloatArray) -> FloatArray:
    counts = np.bincount(np.searchsorted(edges, sample), minlength=_BINS)
    shares: FloatArray = np.maximum(counts / len(sample), _MIN_SHARE)
    return shares
