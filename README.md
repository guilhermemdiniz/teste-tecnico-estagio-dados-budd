# Teste Técnico — Estágio em Dados no budd

Guia rápido para reproduzir o notebook [main.ipynb](main.ipynb), dividido em três partes:

1. **Parte 1 — Modelo de Previsão**: engenharia de atributos, validação temporal estrita e calibração de probabilidade de resgate.
2. **Parte 2 — Plano de Promoções (MILP)**: otimização de menor custo (SciPy/HiGHS), *baseline* gulosa e risco via Monte Carlo.
3. **Parte 3 (Bônus) — Conversão O2O**: penetração digital (`vendas_mensais.csv`), regressão com Efeitos Fixos e priorização comercial.

## Estrutura do Projeto

```text
teste-estagio-dados-budd/
├── .gitignore                               # Arquivos e pastas ignorados pelo Git
├── README.md                                # Guia rápido de execução e estrutura
├── Relatorio.md                             # Relatório técnico executivo
├── requirements.txt                         # Dependências Python
├── main.ipynb                               # Notebook com a resolução completa
├── validar.py                               # Script de validação das entregas
├── dados/                                   # Bases de entrada (CSV)
│   ├── cardapio.csv
│   ├── clientes.csv
│   ├── estabelecimentos.csv
│   ├── historico_promocoes.csv
│   ├── pares_teste.csv
│   └── vendas_mensais.csv
├── entregas/                                # Saídas geradas pelo notebook
│   ├── plano.csv
│   ├── previsibilidade_mc.csv
│   ├── previsoes_teste.csv
│   └── top10_prioritarios_bonus.csv
└── graficos/                                # Figuras referenciadas no relatório
    ├── cobertura_milp_vs_baseline.png
    ├── correlacao_de_pearson.png
    ├── curva_calibracao_rl.png
    ├── evolucao_mensal_e_distribuicao_budd.png
    └── graficos_simulacao_de_monte_carlo.png
```

## Como Executar

### 1. Criar ambiente e instalar dependências

```bash
python -m venv .venv
```

Ative o ambiente:
- **Windows (PowerShell):** `.\.venv\Scripts\Activate.ps1`
- **Linux/macOS:** `source .venv/bin/activate`

Instale os pacotes:

```bash
pip install -r requirements.txt
```

### 2. Rodar o notebook

O `DATA_PATH` já está configurado para `"dados/"` (execução a partir da raiz do projeto). No Google Colab, ajuste para `"/content/"` após enviar os CSVs para a raiz do repositório no ambiente.

- **Interativo:** abra `main.ipynb` (Jupyter, VS Code ou Colab) e execute **Run All**.
- **Linha de comando:**
  ```bash
  jupyter nbconvert --to notebook --execute --inplace main.ipynb
  ```

> Execute as células em ordem, pois as partes seguintes dependem de variáveis criadas anteriormente (`df_treino_full`, `modelo_final`, `cand_feat`, `plano_otimo`, `df_mc`).

## Pontos de Atenção

- **Tempo do solver (célula 19):** `resolver_milp` usa `cand_reduzido` e pode encerrar por `time_limit=60` (`HiGHS Status 13: Time limit reached`); aumente `time_limit` se quiser buscar o gap ótimo de 1%.
- **Pasta `entregas/`:** criada automaticamente nas células 16 e 22; rode-as antes da célula 26.
- **Warnings esperados:** avisos de `FutureWarning` do `scikit-learn` (uso de `C` em `LogisticRegression` e `strategy` em `calibration_curve`) e `UserWarning` do `LGBMClassifier` não afetam os resultados.
