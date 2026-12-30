# Detecção de fraude em transações de cartão de crédito

Projeto desenvolvido no desafio de detecção de anomalias/fraude do bootcamp Bradesco na DIO. O objetivo foi treinar e comparar modelos para identificar transações fraudulentas em uma base real e fortemente desbalanceada.

## O problema

A base possui 284.807 transações e 31 colunas. Apenas 0,1727% dos registros são fraude, enquanto 99,8273% são transações normais.

Por isso, a acurácia não é uma métrica adequada para avaliar o modelo isoladamente. Um modelo que classificasse todas as transações como normais teria aproximadamente 99,83% de acurácia, mas não encontraria nenhuma fraude.

A avaliação foi feita principalmente com as métricas da classe fraude:

- **Recall:** quantas fraudes reais foram encontradas.
- **Precisão:** quantas transações marcadas como fraude realmente eram fraude.
- **F1:** equilíbrio entre recall e precisão.

## Preparação dos dados

O dataset foi carregado diretamente pelo link fornecido no desafio, sem incluir o arquivo CSV no repositório.

Na preparação:

- foi criada a variável `Amount_log` com `np.log1p`, para reduzir o impacto de valores muito altos;
- a coluna original `Amount` foi removida para não duplicar a informação;
- os dados foram divididos em 80% para treino e 20% para teste;
- a divisão utilizou `stratify=y`, mantendo a proporção de fraudes nos dois conjuntos;
- na regressão logística, a padronização com `StandardScaler` foi colocada dentro de um `Pipeline`.

Não foram encontrados valores ausentes na base.

## Modelos comparados

Foram treinados três modelos:

1. Regressão logística com `class_weight="balanced"`;
2. Random Forest com `class_weight="balanced_subsample"`;
3. XGBoost com `scale_pos_weight` calculado a partir da proporção entre as classes.

Resultados no conjunto de teste, considerando a classe fraude:

| Modelo | Precisão | Recall | F1 | Fraudes encontradas | Alarmes falsos |
|---|---:|---:|---:|---:|---:|
| Regressão logística | 0,0603 | 0,9184 | 0,1131 | 90 de 98 | 1.403 |
| Random Forest | 0,9605 | 0,7449 | 0,8391 | 73 de 98 | 3 |
| XGBoost | 0,7685 | 0,8469 | 0,8058 | 83 de 98 | 25 |

A regressão logística encontrou mais fraudes, mas gerou alarmes falsos demais. O Random Forest foi o mais preciso. O XGBoost apresentou um equilíbrio intermediário entre recall e precisão.

Também foram comparadas as curvas ROC e precisão-recall:

| Modelo | ROC-AUC | Average Precision |
|---|---:|---:|
| Regressão logística | 0,9711 | 0,7113 |
| Random Forest | 0,9471 | 0,8585 |
| XGBoost | 0,9809 | 0,8605 |

A curva precisão-recall foi considerada mais informativa porque avalia diretamente o desempenho na classe rara.

## Limiar de decisão

Além do limiar padrão de 0,5, foi testado o limiar de 0,3 no Random Forest e no XGBoost.

No XGBoost, baixar o limiar não encontrou fraudes adicionais e aumentou os alarmes falsos. No Random Forest, o resultado melhorou:

| Modelo e limiar | Precisão | Recall | F1 | Fraudes encontradas | Alarmes falsos |
|---|---:|---:|---:|---:|---:|
| Random Forest — 0,5 | 0,9605 | 0,7449 | 0,8391 | 73 de 98 | 3 |
| Random Forest — 0,3 | 0,9318 | 0,8367 | 0,8817 | 82 de 98 | 6 |
| XGBoost — 0,5 | 0,7685 | 0,8469 | 0,8058 | 83 de 98 | 25 |
| XGBoost — 0,3 | 0,6148 | 0,8469 | 0,7124 | 83 de 98 | 52 |

Por esse resultado, o modelo escolhido foi o **Random Forest com limiar de decisão 0,3**. Ele encontrou 82 das 98 fraudes do teste, deixou passar 16 e gerou apenas 6 alarmes falsos.

## Busca de hiperparâmetros

Também foi feita uma busca com `GridSearchCV` na regressão logística, testando diferentes valores de `C` e escolhendo pelo recall. O melhor valor encontrado foi `C=1`, com recall de validação de 0,9163. Mesmo assim, no teste, o modelo continuou gerando 1.403 alarmes falsos, mostrando que otimizar apenas o recall pode prejudicar muito a precisão.

## Explicação do modelo

A importância das variáveis do Random Forest indicou principalmente `V14`, `V4`, `V10`, `V12` e `V17`.

A análise com SHAP também destacou `V14`, `V12`, `V10`, `V17` e `V4` entre as variáveis de maior impacto nas previsões da amostra analisada.

As variáveis `V1` a `V28` foram transformadas por PCA para proteger a privacidade. Portanto, a explicação mostra quais sinais estatísticos pesaram na decisão, mas não permite afirmar diretamente qual comportamento real do cliente causou a classificação.

## O que foi feito além do caminho básico

Além de seguir o pipeline proposto no desafio, este projeto:

- comparou o limiar 0,3 tanto no Random Forest quanto no XGBoost;
- utilizou a curva precisão-recall e o Average Precision para comparar os modelos;
- fez uma busca de hiperparâmetros escolhendo pelo recall e observou o custo dessa escolha na precisão;
- escolheu o modelo final pelo equilíbrio entre fraudes encontradas e alarmes falsos, e não apenas pela acurácia ou pelo recall isolado.

## Conclusão

O principal aprendizado foi que, em um problema desbalanceado, a escolha da métrica muda a conclusão sobre qual modelo é melhor. A regressão logística teve o maior recall, mas seria difícil de usar por causa da quantidade de alarmes falsos. O Random Forest com limiar 0,3 apresentou o melhor equilíbrio neste experimento, com precisão de 0,9318, recall de 0,8367 e F1 de 0,8817 na classe fraude.

## Como executar

Abra o notebook `deteccao_fraude_cartao_credito.ipynb` no Google Colab e execute as células em ordem. O dataset é carregado pelo link fornecido no desafio; o arquivo CSV não faz parte deste repositório.
