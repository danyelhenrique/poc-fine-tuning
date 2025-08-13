# Relatório de avaliação

| Abordagem | Acurácia | F1 macro | ms por item |
|---|---|---|---|
| regra | 0.633 | 0.642 | 0.00 |
| tfidf | 1.000 | 1.000 | 1.35 |

## Matriz de confusão: regra

| real \ previsto | cobranca | acesso | erro |
|---|---|---|---|
| cobranca | 21 | 0 | 24 |
| acesso | 0 | 27 | 20 |
| erro | 0 | 0 | 28 |

## Matriz de confusão: tfidf

| real \ previsto | cobranca | acesso | erro |
|---|---|---|---|
| cobranca | 45 | 0 | 0 |
| acesso | 0 | 47 | 0 |
| erro | 0 | 0 | 28 |
