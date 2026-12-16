# Código da metodologia de Neves (2022) aplicada ao Norte

Scripts em Python (scikit-learn, statsmodels, pandas) que recalculam os modelos, as correlações, as importâncias, as projeções até 2050 e a validação de 2025.

## Dependências

- Python 3
- pandas, numpy, openpyxl, scipy, scikit-learn (1.9+), statsmodels (0.15+)

## Como rodar

```bash
python3 analise_neves.py ../dados/base_tratada_desmatamento_norte_final.xlsx resultados/resultados_neves.json
python3 analise_desmat.py ../dados/base_tratada_desmatamento_norte_final.xlsx resultados/resultados_desmat.json
```

- `analise_neves.py`: análise completa, com área acumulada (AD) como alvo.
- `analise_desmat.py`: só o desempenho dos modelos com a taxa anual (DESMAT) como alvo.

A base deve ter a aba `Base_tratada` com as colunas Estado, Ano, DESMAT e as 13 variáveis explicativas.

## Observações

- Sementes fixas (`random_state=42`).
- A DESP_ORCAM entra em R$ correntes, como está na base; não há deflacionamento no script.
- As grades de GridSearch são as definidas no próprio script.

## Arquivos

- `../dados/base_tratada_desmatamento_norte_final.xlsx`: base usada nos scripts.
- `resultados/resultados_neves.json` e `resultados/resultados_desmat.json`: saídas geradas pelos dois scripts.

## Versão final

- Holt-Winters em três variantes: sem sazonalidade, com sazonalidade de 5 anos e com sazonalidade de 10 anos. Na validação de 2025, a de 5 anos entra como candidata.
- Resultados em `resultados/resultados_neves.json` correspondem ao documento.
