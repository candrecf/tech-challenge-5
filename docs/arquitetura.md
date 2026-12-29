# Arquitetura

Arquitetura hexagonal (portas e adaptadores): as dependências apontam sempre para o domínio.

```mermaid
flowchart LR
    subgraph interfaces
        api[API FastAPI]
        cli[CLI]
    end
    subgraph application
        train[TrainModel]
        predict[PredictNextSession<br/>PredictFromCloses]
        monitor[MonitorModel]
    end
    subgraph domain
        rules[PriceSeries, features, Forecaster<br/>métricas, drift, políticas]
        ports[[Portas]]
    end
    subgraph infrastructure
        yahoo[Yahoo Finance / CSV]
        lstm[LSTM PyTorch → ONNX]
        registry[Registro de modelos]
        log[SQLite]
        mlflow[MLflow]
    end
    api --> predict & monitor
    cli --> train & monitor
    train & predict & monitor --> rules & ports
    yahoo & lstm & registry & log & mlflow -. implementam .-> ports
```

| Camada | Responsabilidade | Pode depender de |
|---|---|---|
| `domain` | Regras de negócio puras, com NumPy como única biblioteca | nada |
| `application` | Casos de uso | `domain` |
| `infrastructure` | Yahoo, PyTorch, ONNX, SQLite, MLflow, Prometheus | `domain` |
| `interfaces` | HTTP e linha de comando | `application`, `domain`, `infrastructure` |
| `composition.py` | Único ponto que monta as peças | todas |

A regra é verificada por [`tests/test_architecture.py`](../tests/test_architecture.py): um import
proibido quebra o build.

## DDD

- **Objetos de valor** imutáveis que se validam ao nascer: `Ticker`, `PriceSeries`,
  `ForecastMetrics`, `ErrorBand`. Não existe `PriceSeries` com datas fora de ordem ou preço negativo.
- **Entidades** com identidade: `ModelCard` (versão) e `ForecastRecord` (pregão e versão do modelo).
- **Serviços e políticas de domínio**: `Forecaster`, `PromotionPolicy`, `MonitoringPolicy`,
  `TradingCalendar`. Os critérios de negócio ficam em um lugar só, com nome.
- **Repositórios** como portas: `ModelRegistry`, `ForecastLog`, `PriceSeriesStore`.

## SOLID

| Princípio | Exemplo |
|---|---|
| Responsabilidade única | `LstmTrainer` só treina; quem decide promover é a `PromotionPolicy` |
| Aberto/fechado | Cache, plano B e filtro de pregão aberto são decoradores de `MarketDataProvider` |
| Substituição de Liskov | Yahoo, CSV e os dublês de teste são intercambiáveis |
| Segregação de interfaces | Portas de um a quatro métodos em [`ports.py`](../src/stock_forecast/domain/ports.py) |
| Inversão de dependência | Os casos de uso recebem portas; trocar SQLite por Postgres não os altera |

## Decisões

| Decisão | Motivo | Custo aceito |
|---|---|---|
| Servir com ONNX Runtime | A imagem de produção dispensa PyTorch e a API usa cerca de 110 MB de RAM | Um passo de exportação, coberto por teste |
| Normalização dentro da rede | Não há scaler separado para perder ou trocar | – |
| Registro de modelos em arquivos no Git | Cada deploy é reprodutível e auditável por commit | Não serve para modelos grandes |
| MLflow só para experimentos | A produção não depende de um servidor extra | O histórico de experimentos é local |
| SQLite para previsões | Sem servidor para operar | Requer disco persistente; ver [mlops.md](mlops.md) |
