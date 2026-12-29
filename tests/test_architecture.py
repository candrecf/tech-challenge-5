"""A regra de dependência da arquitetura, verificada como teste."""

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1] / "src" / "stock_forecast"
PACKAGE = "stock_forecast"
FORBIDDEN = {
    "domain": {"application", "infrastructure", "interfaces", "composition", "settings"},
    "application": {"infrastructure", "interfaces", "composition", "settings"},
    "infrastructure": {"application", "interfaces", "composition"},
}
FRAMEWORKS = {"fastapi", "torch", "onnxruntime", "yfinance", "mlflow", "pandas", "pydantic"}


def imported_modules(path):
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom) and node.module:
            yield node.module
        elif isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)


@pytest.mark.parametrize("layer", FORBIDDEN)
def test_layers_only_depend_inwards(layer):
    forbidden = {f"{PACKAGE}.{name}" for name in FORBIDDEN[layer]}
    for path in (ROOT / layer).glob("*.py"):
        for module in imported_modules(path):
            assert ".".join(module.split(".")[:2]) not in forbidden, f"{path.name}: {module}"


@pytest.mark.parametrize("layer", ["domain", "application"])
def test_core_is_framework_free(layer):
    for path in (ROOT / layer).glob("*.py"):
        used = {module.split(".")[0] for module in imported_modules(path)}
        assert not used & FRAMEWORKS, path.name
