.PHONY: setup check test train demo monitor serve up down mlflow requirements

setup:            ## cria o ambiente virtual com as versões travadas
	uv sync
check:            ## formatação, lint e tipos
	uv run ruff format --check
	uv run ruff check
	uv run mypy
test:             ## testes com cobertura
	uv run pytest -n auto --cov
train:            ## coleta, treina, avalia e promove se aprovado
	uv run stock-forecast train
demo:             ## treino de demonstração: não altera o modelo em produção
	APP_MODELS_DIR=var/demo uv run stock-forecast train --offline
monitor:          ## relatório de saúde do modelo
	uv run stock-forecast monitor
serve:            ## API local em http://localhost:8000
	uv run uvicorn stock_forecast.interfaces.api:create_app --factory --reload
up:               ## API, Prometheus e Grafana
	docker compose up --build -d
down:
	docker compose down
mlflow:           ## interface de experimentos em http://localhost:5001
	uv run mlflow ui --backend-store-uri sqlite:///var/mlflow.db --port 5001
requirements:     ## exporta o lock para quem usa pip
	uv export -q --no-default-groups --no-hashes --no-emit-project -o requirements.txt
