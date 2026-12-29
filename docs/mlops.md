# Estratégia de MLOps

```mermaid
flowchart LR
    A[Coleta] --> B[Treino e avaliação] --> C{Portão de<br/>qualidade}
    C -- reprovado --> X[Produção não muda]
    C -- aprovado --> D[Registro ONNX + ficha] --> E[Pull request]
    E --> F[CI: lint, tipos,<br/>testes, imagem] --> G[Deploy no Render]
    G --> H[Monitoramento diário]
    H -- degradado --> B
    S[Agenda semanal] --> B
```

## Reprodutibilidade

Código, dados, modelo e dependências têm versão no mesmo commit (`uv.lock`, `data/`, `models/`).
`uv run stock-forecast train --offline` treina a partir das cotações versionadas, sem internet.

## Portão de qualidade

Um candidato só vai à produção se o RMSE de teste for no máximo 1% pior que:

1. o baseline ingênuo; e
2. o modelo em produção, medido nos mesmos pregões.

Candidatos reprovados ficam no registro local e no MLflow, para auditoria.

## Entrega contínua

| Workflow | Quando | O que faz |
|---|---|---|
| `ci.yml` | push e pull request | Lint, tipos, testes e teste de fumaça da imagem Docker |
| `monitor.yml` | dias úteis, 19h30 | Avalia o modelo; se degradado, dispara o retreino |
| `retrain.yml` | sábados ou sob demanda | Treina e, se aprovado, testa e abre um pull request |

O modelo novo entra por pull request de propósito: uma pessoa revisa as métricas antes da troca. O
Render publica a `main` só depois que o CI passa e mantém a versão anterior se `/health` falhar.

### Publicar no Render

1. Em <https://dashboard.render.com>, **New > Blueprint** e selecione este repositório.
2. Confirme o serviço descrito em [`render.yaml`](../render.yaml).
3. No GitHub, em **Settings > Actions > General**, marque *Allow GitHub Actions to create and approve
   pull requests*, exigido pelo retreino.

O plano gratuito hiberna após 15 minutos sem tráfego; a primeira chamada depois disso leva cerca de
um minuto.

### Rollback

```bash
uv run stock-forecast models              # lista as versões
uv run stock-forecast promote <versão>    # troca o ponteiro; basta commitar
```

## Monitoramento

**Desempenho.** Duas evidências complementares em `GET /api/v1/monitoring`:

- `live`: previsões realmente servidas por `/predictions/next`, comparadas ao fechamento realizado.
- `replay`: o modelo em produção reaplicado aos últimos 60 pregões, todos posteriores ao treino.
  Existe porque hospedagens gratuitas têm disco efêmero e apagam o histórico de `live`; o replay só
  depende das cotações.

**Data drift.** PSI entre os retornos do treino e os dos últimos 120 pregões. São cinco faixas, e não
as dez usuais, porque com amostras pequenas o PSI de dez faixas acusa drift por puro ruído.

| Situação | Critério | Ação |
|---|---|---|
| `healthy` | Dentro dos limites | – |
| `warning` | PSI ≥ 0,10 | Acompanhar |
| `unknown` | Cotações desatualizadas | Verificar a fonte; o workflow diário falha de propósito |
| `degraded` | MAPE recente > 1,5x o do teste, ou RMSE > 1,1x o do baseline | Retreinar ou fazer rollback |

**Operação.** `/metrics` expõe requisições, latência, previsões, erro e drift. O Prometheus tem
alertas para API fora do ar, modelo degradado, monitoramento parado e erros 5xx ([`ops/alerts.yml`](../ops/alerts.yml)).

![Painel do Grafana](grafana.png)

## Resiliência

- As cotações ficam 15 minutos em cache.
- Se o Yahoo falhar, a API usa a cópia versionada. Se ela estiver atrasada, a resposta traz
  `is_fresh: false` e a previsão não entra no histórico de desempenho.
- O hash do modelo é conferido na carga; um arquivo alterado impede a subida.
