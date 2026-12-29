# Modelo

## Dados

- Fechamentos diários da ITUB4 desde 02/01/2015, do Yahoo Finance, com cópia em `data/ITUB4.SA.csv`.
- Ajustados por desdobramentos, mas não por proventos: é a cotação vista no home broker.
- **Pregão em andamento é descartado.** Durante o dia a fonte devolve o preço corrente como se fosse
  o fechamento; só valem pregões encerrados, segundo o calendário da B3.

Divisão cronológica, sem embaralhar:

| Conjunto | Uso | Tamanho |
|---|---|---|
| Treino | Ajuste dos pesos | restante, desde 2015 |
| Validação | Early stopping e intervalo de erro | 250 pregões |
| Teste | Métricas publicadas | 250 pregões mais recentes |

O modelo publicado é **exatamente** o avaliado. Não há retreino com os dados de teste, então as
métricas da ficha valem para o arquivo em produção e o monitoramento usa só pregões inéditos.

## Entrada e saída

Janela de 30 pregões com três features derivadas do fechamento: log-retorno, volatilidade de 5 dias
e distância da média móvel de 20 dias. A rede prevê o **log-retorno** seguinte, convertido em preço.
Prever retorno, e não preço, evita uma série não estacionária e a ilusão de acerto de um modelo que
apenas repete o último valor.

Treino e API chamam a mesma função de features, o que elimina o *training-serving skew*.

## Rede

LSTM de uma camada com 32 unidades, dropout de 0,2, perda de Huber (menos sensível a dias extremos),
Adam e early stopping. A semente é fixa.

A escolha usou **somente a validação**: 18 configurações (janela de 20, 30 ou 60; 16, 32 ou 64
unidades; duas taxas de aprendizado), três sementes cada. O RMSE dos retornos ficou entre 1,380% e
1,383%, contra 1,388% do baseline. A diferença entre configurações é ruído, por isso a busca parou aí.

## Intervalo de previsão

Quantis do erro na validação, em múltiplos da volatilidade da janela. A primeira versão usava uma
faixa fixa e cobriu só 80,8% do teste, para 90% nominais, porque o período ficou mais volátil. Com a
escala pela volatilidade a cobertura foi a 91,6%. Como o ajuste foi motivado pelo próprio teste, essa
cobertura pode estar um pouco otimista; o monitoramento em produção é a confirmação independente.

## Resultado e limitações

As métricas estão no [README](../README.md#resultado) e em `models/<versão>/card.json`.

- **A LSTM não supera o passeio aleatório.** Empata com o baseline ingênuo e acerta a direção em 49,4%
  dos dias. Não deve orientar compra ou venda.
- Usa apenas preços. Notícias, resultados, juros e o próprio Ibovespa ficam de fora.
- Saltos são imprevisíveis: em 26/10/2026 a ação caiu 13,7% em um dia.
- Só prevê um pregão à frente.
