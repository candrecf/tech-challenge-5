# Previsão de fechamento da ITUB4 com MLOps

[![CI](https://github.com/candrecf/tech-challenge-5/actions/workflows/ci.yml/badge.svg)](https://github.com/candrecf/tech-challenge-5/actions/workflows/ci.yml)

Prevê o **próximo fechamento** da ação preferencial do Itaú Unibanco (ITUB4, B3) com uma LSTM e
cobre o ciclo de vida completo: coleta, treino, avaliação, registro, API, monitoramento e retreino.

> Projeto acadêmico (Pós Tech MLET, Fase 5). Não é recomendação de investimento.

**API publicada:** <https://itub4-forecast-api.onrender.com/docs> · **Vídeo:** _preencher após a gravação_

## Requisitos do desafio

| Requisito | Onde está |
|---|---|
| Empresa listada e dados históricos | ITUB4, desde 2015, via Yahoo Finance: [`market_data.py`](src/stock_forecast/infrastructure/market_data.py), [`data/`](data) |
| Algoritmo para séries temporais | LSTM em PyTorch: [`lstm_trainer.py`](src/stock_forecast/infrastructure/lstm_trainer.py) |
| Avaliação nos dados de teste | MAE, RMSE, MAPE, direção e cobertura do intervalo: [`evaluation.py`](src/stock_forecast/domain/evaluation.py) |
| Serialização | ONNX com SHA-256 e ficha do modelo: [`models/`](models) |
| Ambiente virtualizado | `uv` com versões travadas ([`uv.lock`](uv.lock)) e [`Dockerfile`](Dockerfile) |
| API | FastAPI: [`api.py`](src/stock_forecast/interfaces/api.py) |
| Monitoramento em produção | Desempenho, drift, Prometheus e Grafana: [`monitor_model.py`](src/stock_forecast/application/monitor_model.py), [`ops/`](ops) |
| Documentação | Este arquivo e [`docs/`](docs) |

## Resultado

Teste em 250 pregões que o treino nunca viu, até 28/12/2026:

| Modelo | MAE (R$) | RMSE (R$) | MAPE | Acerto de direção |
|---|---:|---:|---:|---:|
| **LSTM** | 0,604 | 0,878 | 1,41% | 49,4% |
| Ingênuo ("amanhã fecha igual a hoje") | 0,601 | 0,873 | 1,41% | – |
| ARIMA(2,1,2) | 0,610 | 0,882 | 1,43% | 48,2% |

**Leitura honesta:** o erro médio de 1,41% parece ótimo, mas a LSTM apenas empata com o baseline
ingênuo e não acerta a direção melhor que uma moeda. É o esperado para preços diários usando só o
histórico de preços. O valor prático está no **intervalo de 90%**, que conteve 91,6% dos fechamentos
do teste, e na operação em torno do modelo. Detalhes em [docs/modelo.md](docs/modelo.md).

## Como executar

Pré-requisito: [uv](https://docs.astral.sh/uv/) (ele instala o Python 3.12).

```bash
uv sync          # cria .venv com as versões exatas do uv.lock
make serve       # API em http://localhost:8000/docs
```

O repositório já traz um modelo treinado, então a API funciona sem treinar. Para o restante:

```bash
make train       # coleta, treina, avalia e promove se aprovado
make demo        # o mesmo treino, sem internet e sem alterar a produção
make monitor     # relatório de saúde do modelo
make check test  # lint, tipos e testes
make up          # API (8000), Prometheus (9090) e Grafana (3000) no Docker
make mlflow      # experimentos em http://localhost:5001
```

Sem `uv`, para servir a API com Python 3.12:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install --no-deps .
uvicorn stock_forecast.interfaces.api:create_app --factory
```

## API

| Rota | O que faz |
|---|---|
| `POST /api/v1/predictions` | Recebe fechamentos e prevê o próximo |
| `GET /api/v1/predictions/next` | Busca as cotações e prevê o próximo pregão |
| `GET /api/v1/model` | Ficha do modelo: métricas, dados e hiperparâmetros |
| `GET /api/v1/monitoring` | Desempenho recente, drift e diagnóstico |
| `GET /metrics` | Métricas no formato do Prometheus |
| `GET /health` | Verificação de saúde |

```bash
curl -X POST http://localhost:8000/api/v1/predictions \
  -H 'Content-Type: application/json' -d @docs/exemplo-requisicao.json
```

```json
{
  "model_version": "20261229-172048",
  "last_close": 39.34,
  "predicted_close": 39.35,
  "lower_bound": 38.11,
  "upper_bound": 40.69,
  "confidence": 0.9,
  "expected_change_percent": 0.0171
}
```

São necessários ao menos 49 fechamentos, do mais antigo para o mais recente. Entradas inválidas
recebem 422 com o motivo.

## Documentação

- [Arquitetura](docs/arquitetura.md): camadas, DDD e SOLID na prática
- [Modelo](docs/modelo.md): dados, features, avaliação e limitações
- [MLOps](docs/mlops.md): ciclo de vida, monitoramento, deploy e rollback
