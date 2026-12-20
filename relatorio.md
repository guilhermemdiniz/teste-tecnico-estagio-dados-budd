# Relatório Técnico: Otimização Promocional e Estratégia de Crescimento (O2O) no budd

**Candidato:** Guilherme de Matos Diniz  
**Data:** 19 de dezembro de 2026   
**Ferramentas Utilizadas:** Python, Scipy (MILP / HiGHS Solver), Scikit-Learn, Statsmodels, Seaborn, Matplotlib  

---

## 1. Parte 1 — Modelo de Previsão e Engenharia de Features

### 1.1 Metodologia de Validação Estrita contra Data Leakage
Para garantir que o modelo reflita cenários de produção reais e evitar o vazamento de informações temporais (*data leakage*), o histórico de 5.600 promoções (junho a outubro de 2026) foi particionado de forma cronológica estrita:
* **Treino:** Junho a Setembro de 2026 (4.667 linhas)
* **Validação:** Outubro de 2026 (933 linhas)

As taxas históricas de conversão para clientes (`cli_taxa_suavizada`) e estabelecimentos (`est_taxa_suavizada`) foram calculadas utilizando apenas transações de meses estritamente anteriores ao mês alvo da predição, aplicando **suavização Bayesiana** com peso $m = 5.0$ para estabilizar estimativas com pouca exposição histórica.

### 1.2 Engenharia de Atributos (Features)
As variáveis explicativas foram desenhadas sob 4 pilares comportamentais:
1. **Atrito Geográfico Não-Linear:** Criação de `log_distancia` (atrito marginal decrescente) e `dist_quadrado` (penalização severa para longos deslocamentos) a partir da distância linear em km.
2. **Afinidade de Custo e Orçamento:** `ratio_preco_gasto` (preço do item / gasto médio histórico do cliente) e `ratio_preco_cardapio` (posicionamento do item vs. cardápio do bar).
3. **Engajamento Ativo:** `cliente_engajado_notif` (notificações ativas conjugadas com atividade de compra recente).
4. **Interações Lineares:** `inter_dist_notif` (interação da barreira física com o canal push) e `inter_dist_match` (interação da distância com a afinidade de categoria).

**Variáveis mais importantes (correlação com `retirou`):** o **atrito espacial** domina negativamente (`distancia_km`: **-0,342**; `dist_quadrado`: **-0,330**; `log_distancia`: **-0,329**), enquanto **engajamento e proximidade** lideram positivamente (`notificacoes_ativas`: **+0,249**; `cliente_engajado_notif`: **+0,236**; `mesmo_bairro`: **+0,204**), seguidos por posicionamento de preço e hábito (`ratio_preco_cardapio`: **+0,144**; `compras_90d`: **+0,140**; `preco_reais`: **+0,134**; `match_categoria`: **+0,130**).

![Gráfico correlação de Pearson das Variáveis com o Resgate](graficos/correlacao_de_pearson.png)

### 1.3 Avaliação Comparativa e Calibração
Três abordagens de modelagem foram testadas na validação de Outubro:

* **Regressão Logística (L2, $C=0.5$):** AUC de **0.8004** | LogLoss: **0.5446** | Brier: **0.1827** | Média Prevista: **0.498** (Real: **0.523**).
* **LightGBM Calibrado (Platt Scaling):** AUC de **0.7864** | LogLoss: **0.5591** | Brier: **0.1885**.

A **Regressão Logística** foi selecionada como modelo de produção. Sua curva de calibração seguiu estritamente a linha de 45°, provando que suas probabilidades estimadas são reflexos fiéis da propensão de conversão empírica, crucial para a robustez financeira do otimizador matemático.

![Gráfico curva de calibração da regressão logística](graficos/curva_calibracao_rl.png)

---

## 2. Parte 2 — Plano de Promoções de Menor Custo (MILP)

### 2.1 Formulação Matemática
Para encontrar o plano de cupons de menor custo sob restrições severas, foi formulado um problema de **Programação Linear Inteira Mista (MILP)**:

$$\min_{x_{c,e,p}} \sum (x_{c,e,p} \times \text{Custo Esperado}_{c,e,p})$$
Onde:
* $x_{c,e,p} \in \{0, 1\}$ indica o envio da promoção do produto $p$, do estabelecimento $e$, para o cliente $c$.
* $\text{Custo Esperado}_{c,e,p} = (\text{Chance Prevista}_{c,e,p} \times \text{Preço Reais}_{p}) + \text{R\$ } 1,00$.

**Restrições Operacionais Implementadas:**
1. **Meta de Conversão:** $\sum_{c,p} (x_{c,e,p} \times \text{Chance Prevista}_{c,e,p}) \ge 20.0, \quad \forall e$.
2. **Limite de Comunicação:** $\sum_{e,p} x_{c,e,p} \le 5, \quad \forall c$.
3. **Exclusividade do Bar:** $\sum_{p} x_{c,e,p} \le 1, \quad \forall c, e$.
4. **Fronteira Geográfica:** Filtro de elegibilidade física para distância $\le 5.0\text{ km}$ via fórmula de Haversine.

**Por que o plano é barato:** em vez de escolher apenas o produto mais barato ou os clientes com maior chance isoladamente, o MILP decide **globalmente** qual produto oferecer para qual cliente equilibrando o subsídio esperado (`p × preço`) e o custo fixo de disparo (**R\$ 1,00**). Com isso, evita desperdiçar cupons em excesso para o mesmo bar, preserva o limite de 5 envios/cliente para atender estabelecimentos mais difíceis e usa poda prévia (`cand_reduzido`, mantendo por par cliente–bar o item de menor custo por cliente esperado e o de maior chance de retirada) para acelerar a busca por uma solução de custo mínimo viável para todos os 50 parceiros.

### 2.2 Eficiência Financeira: MILP vs. Solução Gulosa

| Indicador Métrica | Plano Ótimo (MILP) | Baseline Gulosa (Óbvia) |
| :--- | :---: | :---: |
| **Total de Promoções Enviadas** | **1.776** | 1.665 |
| **Custo Esperado Total** | **R\$ 9.818,04** | R\$ 8.246,00 |
| **Custo Médio por Cupom** | **R\$ 5,53** | R\$ 4,95 |
| **Meta Coberta (\ge 20 Conversões)** | **50 / 50 (100%)** | 36 / 50 (72%) |
| **Status de Viabilidade** | **Aprovado** | **Inviável (Falha em 14 bares)** |

*Nota de Análise:* A Baseline Gulosa economiza recursos financeiros diretamente, mas gera um colapso de atendimento contratual. Ela concentra múltiplos cupons em clientes fáceis e ignora bares localizados na periferia geográfica, falhando em cumprir o contrato de serviço com 14 parceiros. O MILP distribui inteligentemente a verba para garantir a meta de resgate de 100% dos bares credenciados.

![Cobertura de Metas por Estabelecimento (comparação)](graficos/cobertura_milp_vs_baseline.png)

### 2.3 Simulação de Risco de Monte Carlo (10.000 Cenários)
A vida real é estocástica. Simulando 10.000 cenários de binomial independente com as probabilidades do modelo:
* **Risco Médio de Subalimentação:** O risco médio de um bar ficar abaixo de 20 clientes reais é de **40.8%** no limite exato de 20.00 esperados.
* **Casos Críticos:** Estabelecimentos como `E030` (esperado de 20.03) apresentam **43.7%** de risco de resgates reais < 20, com intervalo de confiança (90%) entre **15 e 25** resgates.
* **Faixa Prevista por Estabelecimento e Outros Riscos:** Os 50 estabelecimentos têm valor esperado entre **20,00 e 20,68** clientes, com IC 90% típico de **15 a 25** resgates e risco individual entre **31,5%** (`E050`) e **44,7%** (`E030`) — o detalhamento completo por bar está em `entregas/previsibilidade_mc.csv`. Além da variância natural dos sorteios, há risco de **erro de estimação do modelo** (média prevista ligeiramente abaixo da real em out/2026: `0,498` vs. `0,523`), **correlação entre resgates** (ex.: clima, feriados ou eventos locais derrubando vários clientes ao mesmo tempo) e **capacidade/ruptura operacional** no local.
* *Mitigação Sugerida:* Para rodar o plano com segurança de 95% em produção, deve-se elevar a restrição do solver para uma margem de segurança maior de clientes esperados por bar.

![Gráficos Simulação de Monte Carlo](graficos/graficos_simulacao_de_monte_carlo.png)

---

## 3. Parte 3 (Bônus) — Análise de Canal Digital e Conversão Offline-to-Online

### 3.1 Diagnóstico Geral de Penetração (In-app vs. Out-of-app)
O volume total transacionado na rede de parceiros no período histórico é de **R\$ 5,85 milhões**:
* **Fora do budd (mesa/caixa):** **R\$ 4,77 milhões (81,4%)** — Dinheiro represado fora do ecossistema de monetização.
* **Pelo budd (app/site):** **R\$ 1,09 milhão (18,6%)**.
* *Tendência Temporal:* A rampa de penetração digital é saudável, saltando de **6,93% de market share em junho** para **32,68% em novembro de 2026**.

![Gráfico de evolução mensal e distribuição de % pelo budd entre estabelecimentos](graficos/evolucao_mensal_e_distribuicao_budd.png)

### 3.2 Alavancas e Barreiras de Adoção Digital
* **Fator Portfólio (+0,335):** Correlação positiva forte entre estabelecimentos com alto número de produtos em promoção com o indicador `% pelo budd`, mostrando que ofertas tracionam adoção de conta.
* **Ticket Médio (-0,463):** Correlação altamente negativa. Bares (consumo rápido, chope) possuem penetração média de **26,77%**. Restaurantes (refeições em grupo de ticket elevado) têm apenas **12,41%**.

### 3.3 Efeito Causal das Promoções via Regressão de Efeitos Fixos (FE)
Para isolar o efeito real das promoções de fatores estruturais dos bares e sazonalidade de mercado, rodou-se uma regressão de painel com efeitos fixos por bar e por mês:

$$\text{pct_budd}_{e,t} = \beta_1 (\text{promos_retiradas}) + \beta_2 (\text{promos_enviadas}) + \alpha_e + \gamma_t + \epsilon_{e,t}$$

* **`promos_enviadas`:** Coeficiente de **-0,444% por promoção enviada** (estatisticamente significante com **p-valor = 0.0002**).
* **`promos_retiradas`:** Não possui significância estatística (p-valor = 0.425).
* *Implicação Estratégica:* Disparos em massa reduzem a penetração do Budd. Isso ocorre por fadiga de canal e canibalização: o cliente vai ao bar apenas pelo produto gratuito subsidiado, reduzindo o gasto orgânico in-app. O crescimento sustentável da penetração digital depende da retenção, e não do volume bruto de cupons.

### 3.4 Priorização Comercial de Alto Impacto (Top 10 Bares)
A força de vendas e trade marketing deve focar nos 10 bares com maior volume transacionado na mesa/caixa:

1. **`E039` (Cozinha Esquina - Calhau):** R\$ 921.224,50 fora do Budd (Apenas 6,5% de penetração digital).
2. **`E036` (Restaurante Caboclo - Cohab):** R\$ 325.993,00 fora do Budd.
3. **`E035` (Cozinha Varanda - Ponta d'Areia):** R\$ 234.210,50 fora do Budd.
4. [Bares adicionais: `E024`, `E028`, `E037`, `E033`, `E038`, `E032`, `E014`]

Este Top 10 representa **R\$ 2,64 milhões em vendas físicas (55,4% de todo o volume fora do Budd)**.

* **Plano Tático O2O:** Integrar o plano de cupons da Parte 2 com ativação presencial (displays de mesa com QR Code direcionado, treinamento de garçons para incentivar o fechamento in-app). Um ganho de eficiência de apenas 15% na conversão offline-to-online desse Top 10 retornará mais de **R\$ 390.000** em transações digitais adicionais para o budd.

---

## 4. Próximos Passos: O que Faria com Mais Tempo ou Mais Dados

* **Com mais tempo (modelagem e otimização):**
  * **Validação e calibração mais robustas:** validação temporal em janela deslizante (*rolling window*), ajuste de hiperparâmetros e comparação com *CatBoost*/XGBoost e calibração isotônica/Platt dedicada.
  * **Otimização sob incerteza:** substituir a meta determinística (`>= 20`) por uma formulação com margem de segurança (*chance-constrained* / meta robusta) para garantir **P(resgates reais ≥ 20) ≥ 95%**, além de ampliar o `time_limit` do solver sobre o espaço completo de candidatos.
  * **Experimentação:** validar em produção via **teste A/B** (controle vs. plano otimizado) para medir *uplift* incremental real e calibrar o impacto de fadiga de cupom.
* **Com mais dados (sinal preditivo e negócio):**
  * **Contexto temporal e operacional:** data/hora e dia da semana do envio, validade do cupom, clima, feriados e eventos locais.
  * **Comportamento no app e valor do pedido:** taxas de abertura de push/cliques, histórico completo da comanda (não só o item promocionado) e **margem por produto** para otimizar retorno líquido em vez de apenas custo do cupom.
  * **Atribuição O2O:** rastreamento de QR Code em mesa e identificação de clientes recorrentes para diferenciar aquisição genuína de canibalização.
