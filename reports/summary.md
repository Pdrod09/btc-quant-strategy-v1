# Relatório Final — Pipeline Quantitativo BTC/USDT (Prompt v2.3)

- **Data de conclusão:** `2026-12-21`
- **`config_hash` oficial (SHA-256, excl. `n_trials_prior`):** `d497fb67be6b4c7596e2915869833d293281cf73291a086461149b61ef35b0f9`
- **Dataset congelado (`data/btc_usdt_1d.parquet`):** `3.275` dias (`2018-01-01` a `2026-12-19`, real Binance Vision + REST, `sha256 = c23bea56573c3a6ef8e91fe0d06a6ce0f9e2f76139727e1290383029d4d2df93`)
- **Hold-out (`reports/holdout_executed.lock`):** Executado **exatamente uma vez** (`2026-06-23` a `2026-12-19`, 180 dias de calendário / 178 avaliados com `h=1`), **ausente de `reports/trials_log.csv`**.
- **DSR (`n_trials_prior = 0`):** *"DSR assume nenhuma pesquisa prévia"*, com `N = 16` tentativas únicas elegíveis (`research` + `sensitivity`; `6` `stress_test` excluídos).

> ## Conclusão Final: **SEM EVIDÊNCIA DE EDGE**
>
> **Recomendação explícita: NÃO operar esta estratégia com capital real.**  
> No período de pesquisa fora da amostra (`2020-07-20` a `2026-06-20`, `2.162` dias), o ensemble oficial (Modo A, `h=1`, Kelly contínuo) entregou **Sharpe `0.357` (IC 95% `[-0.447, +1.162]`)**, ficando **estatisticamente inferior** ao Buy & Hold (`ΔSR = -0.495`, IC 95% `[-0.891, -0.115]`), à exposição constante equivalente (`ΔSR = -0.490`, IC 95% `[-0.892, -0.114]`) e à melhor baseline (`trend_plus_vol`, `ΔSR = -0.668`, IC 95% `[-1.251, -0.097]`), além de cair no **percentil `12,4%`** da distribuição nula de *circular block shift* (`DSR = 0.533`). No hold-out virgem (`178` dias avaliados), apresentou **IC preditivo `-0.059` (`p=0.434`)** e **Sharpe `-1.037`** (vs `-1.069` do Buy & Hold).

---

## 1. A estratégia superou o Buy & Hold de BTC em Sharpe e em drawdown, e a diferença é estatisticamente distinguível de zero?

**Não em Sharpe; reduziu o drawdown apenas por manter ~46,6% de exposição média.**

| Métrica (Pesquisa OOS, `2020-07-20`..`2026-06-20`, `2.162` dias) | Estratégia Oficial (Modo A) | Buy & Hold BTC |
|---|---:|---:|
| Retorno Total | `+44.38%` | `+590.09%` |
| CAGR | `+6.40%` | `+38.56%` |
| Volatilidade Anualizada (`365`) | `29.59%` | `57.93%` |
| **Sharpe Anualizado** | **`0.357`** | **`0.852`** |
| **SE Mertens/Lo (`SR_anual`) / IC 95%** | `0.411` / **`[-0.447, +1.162]`** | `0.410` / `[+0.048, +1.656]` |
| Sortino Anualizado | `0.516` | `1.270` |
| **Maximum Drawdown (duração)** | **`-49.73%`** (`1.062` d) | **`-76.63%`** (`846` d) |
| Calmar | `0.129` | `0.503` |

- **Bootstrap de blocos pareado (`bloco médio = 20`, `n_boot = 2.000`):**
  - `ΔSharpe (Estratégia - Buy & Hold)`: **`-0.495`**, IC 95% **`[-0.891, -0.115]`** (`P(Estratégia > B&H) = 0.55%`) → **estatisticamente pior**.
  - `ΔMDD (Estratégia - Buy & Hold)`: `+26.90 pp`, IC 95% `[-2.31, +33.52] pp` (`P(MDD menor) = 95.9%`) → redução de drawdown explicada pela menor exposição média (`46.65%` vs `100%`), não por *timing*. Contra a exposição constante equivalente (`46.6%`), a estratégia teve `ΔMDD = -2.98 pp` (pior).
- **Deflated Sharpe Ratio (DSR completo):**
  - `N = 16` tentativas únicas elegíveis (`research`/`sensitivity`), `n_trials_prior = 0`, `6` `stress_test` excluídos, `Var[SR_d] = 8.83e-5`, `SR_0 (diário) = 0.0169`.
  - **`DSR = 0.533`** (muito abaixo do patamar `0.95`).

---

## 2. A estratégia superou as baselines simples e a distribuição nula? O XGBoost acrescentou algo à âncora linear?

**Não.** A estratégia oficial perdeu em Sharpe para **todas** as baselines obrigatórias e para 87,6% das permutações circulares nulas:

| Benchmark / Baseline | Retorno Total | CAGR | Sharpe (IC 95%) | MDD | Custos (%) | Exp. Média |
|---|---:|---:|---:|---:|---:|---:|
| **Estratégia Oficial (Modo A)** | `+44.38%` | `+6.40%` | **`0.357`** `[-0.447, 1.162]` | `-49.73%` | `44.00%` | `46.65%` |
| **Trend + Vol (melhor baseline)** | `+400.91%` | `+31.26%` | **`1.026`** `[0.232, 1.820]` | **`-43.60%`** | `29.11%` | `46.17%` |
| Trend (`SMA_200`) | `+611.55%` | `+39.28%` | `0.979` `[0.180, 1.777]` | `-64.37%` | `39.34%` | `59.07%` |
| Buy & Hold BTC | `+590.09%` | `+38.56%` | `0.852` `[0.048, 1.656]` | `-76.63%` | `0.15%` | `100.00%` |
| Exp. Constante Equiv. (`46.6%`) | `+210.98%` | `+21.11%` | `0.848` `[0.044, 1.651]` | `-46.74%` | `0.79%` | `46.59%` |
| Vol Targeting (`40%`) | `+346.57%` | `+28.74%` | `0.830` `[0.025, 1.634]` | `-61.51%` | `15.25%` | `75.56%` |
| Linear sozinho (`Ridge 100`) | `+53.56%` | `+7.51%` | `0.394` `[-0.412, 1.199]` | `-47.25%` | `67.74%` | `44.24%` |
| *Contexto 252:* S&P 500 (s/ div.) | `+130.66%` | `+15.23%` | `0.930` | `-25.43%` | — | — |
| *Contexto 252:* IBOV USD (s/ div.) | `+67.78%` | `+9.26%` | `0.498` | `-31.78%` | — | — |

- **Bootstrap pareado vs melhores referências:**
  - vs `trend_plus_vol`: `ΔSR = -0.668`, IC 95% `[-1.251, -0.097]` (`P(strat > best) = 1.10%`).
  - vs `const_exposure_eq`: `ΔSR = -0.490`, IC 95% `[-0.892, -0.114]` (`P(strat > CE) = 0.45%`).
- **Distribuição nula (*circular block shift*, `500` shifts, mín. `30` dias):** média nula `0.584` (`std = 0.204`, `p5 = 0.268`, `p50 = 0.582`, `p95 = 0.901`). A estratégia oficial (`0.357`) ficou no **percentil `12,4%`**.
- **Valor incremental do XGBoost:**
  - **Modo A (preditivo OOS):** XGBoost **piorou** a âncora linear em MSE (`0.0009247` vs `0.0009200`), R² OOS (`-0.0067` vs `-0.0016`) e Spearman IC (`-0.0034`, `p=0.875` vs `+0.0343`, `p=0.111`). No backtest, reduziu o turnover (`23.67×` vs `43.97×` do Ridge), mas o ensemble permaneceu com Sharpe `0.357` (abaixo do Ridge `0.394` e muito abaixo de todas as baselines simples).
  - **Modo B (comparativo):** XGBoost adicionou apenas `+0.0002` de AUC sobre a regressão logística (`0.5352` vs `0.5350`).

---

## 3. Qual foi a exposição média, o giro, a distribuição da alocação e a fração de dias saturados?

- **Exposição média realizada:** `46.65%`
- **Giro (*turnover*) anualizado:** **`30.99×/ano`** (`1.372` trades executados; custo total pago = **`44.00%`** do capital inicial)
- **Distribuição da alocação-alvo (`w_target` pós-EMA):**
  - Média `46.72%`, Mediana `43.41%`, `p5 = 5.74%`, `p25 = 23.76%`, `p75 = 67.75%`, `p95 = 97.58%`, Máximo `100.00%`.
- **Saturação nos extremos (`0%` / `100%`):** `0.37%` em `0%` e `0.00%` em `100%` (**total `0.37%`**) — sem comportamento *bang-bang* e sem warnings na regra oficial Kelly contínuo (em contraste com a referência `kelly_binary`, que ficou subdimensionada em `2.09%` de exposição média).

---

## 4. Como foi o desempenho no hold-out em relação ao período de pesquisa?

O hold-out foi executado em modo `continue_wf` (6 blocos mensais, capital reiniciando em `100` em caixa e EMA a frio em `2026-06-23`). Das `180` linhas (`2026-06-23` a `2026-12-19`), as **2 últimas (`2026-12-18` e `2026-12-19`)** não possuem `P_open[t+2]` dentro do Parquet, resultando em **`178` dias avaliados** (`2026-06-23` a `2026-12-17`).

| Métrica (Hold-out `2026-06-23`..`2026-12-17`, `178` dias) | Estratégia Oficial (Modo A) | Buy & Hold BTC |
|---|---:|---:|
| Retorno Total | `-14.27%` | `-27.20%` |
| CAGR | `-27.08%` | `-47.84%` |
| Volatilidade Anualizada | `26.93%` | `49.32%` |
| **Sharpe Anualizado** | **`-1.037`** | **`-1.069`** |
| **SE Mertens/Lo / IC 95%** | `1.398` / **`[-3.777, +1.704]`** | `1.405` / `[-3.823, +1.686]` |
| Sortino Anualizado | `-1.345` | `-1.387` |
| Maximum Drawdown (duração) | `-29.91%` (`75` d) | `-50.27%` (`88` d) |
| Trades / Turnover / Custos | `117` / `33.12×` / `2.47%` | `1` / `2.05×` / `0.15%` |
| Exposição Média | `47.62%` | `100.00%` |
| Preditivo OOS (`ensemble_shrunk`) | `R² = -0.0073`, `IC = -0.0590 (p=0.434)`, `DirAcc = 49.44%` | — |

> **Nota obrigatória de poder estatístico:** Com `T ≈ 0,49` ano, `SE(SR) ≈ 1,40` (IC 95% de `±2,74` pontos de Sharpe). O hold-out serve **exclusivamente como teste de sanidade (*smoke test*)** contra falhas catastróficas e **não** como prova isolada de edge ou overfitting. A queda menor em dólar (`-14.27%` vs `-27.20%`) deve-se exclusivamente à exposição média de `~47.6%`, não a poder preditivo (`IC = -0.059`).

---

## 5. Os resultados dependem de um único ano, da taxa zero, do horário `00:00 UTC` ou de um ponto isolado?

- **Anos calendário:** A estratégia ficou atrás do Buy & Hold em Sharpe em **todos** os anos da janela de pesquisa (`2020`: `2.99` vs `4.80`; `2021`: `0.44` vs `1.00`; `2022`: `-1.50` vs `-1.33`; `2023`: `1.45` vs `2.43`; `2024`: `1.18` vs `1.70`; `2025`: `-0.30` vs `+0.06`; `2026`: `-2.16` vs `-1.20`).
- **Período de taxa zero (`2022-07-08` a `2023-03-21`, 257 dias):** Estratégia perdeu `-2.16%` (`SR = -0.029`, exp. `29.3%`) contra `+26.19%` (`SR = +0.865`) do Buy & Hold — não há dependência positiva desse regime.
- **Horário de execução (`00:00 UTC`):** Estresses de execução (`close_t+1`: `SR = 0.360`; `mid_hl_t+1`: `SR = 0.322`) mostram comportamento próximo ao oficial (`0.357`), indicando que o fracasso não é artefato do ruído de rollover à meia-noite UTC.
- **Sensibilidade OFAT (diagnóstica):** Nenhum ponto da grade OFAT superou o Buy & Hold (`0.852`) nem `trend_plus_vol` (`1.026`). Aumentar `ema_span` (`7`: `SR = 0.474`) ou usar `horizon=3` com `tranches` (`SR = 0.734`, turnover `11.56×`) reduz drasticamente o arrasto de custos, mas continua inferior às baselines simples.
- **Sensibilidade a custos e caixa:** Com custos `×2.0`, o Sharpe cai para `0.197` (`CAGR +1.47%`); com `cash_apy = 4%`, cai para `0.259`.

---

## 6. Principais Riscos

1. **Ausência de edge preditivo em `h = 1`:** Retornos diários de BTC/USDT com 12 features puramente técnicas/volume têm razão sinal-ruído extremamente baixa frente ao custo de transação de `0.30%` ida-e-volta.
2. **Arrasto de giro (*turnover*):** `30.99×/ano` consumiu `44.00%` do capital inicial em custos ao longo de 5,92 anos.
3. **Amostra curta & mudança de regime:** ~5,9 anos de pesquisa e ~0,5 ano de hold-out cobrem poucos ciclos completos de halving/liquidez cripto.
4. **Custos reais maiores:** Em períodos de estresse ou tamanho relevante, *slippage* e impacto de mercado podem exceder `0.05%`/lado.
5. **Comparação com `^GSPC` / `^BVSP`:** Ambos são índices de preço (sem dividendos), subestimando o retorno total de ações no comparativo visual/contextual.
6. **Risco futuro de *train/serve skew* e *overfitting*:** Caso novos horizontes (`h=3`, `h=7`) ou features exógenas venham a ser testados, devem abrir uma nova rodada formal de pesquisa com registro no `trials_log.csv`.

---

## 7. Artefatos Principais

- **Código:** [config.py](file:///c:/Users/pedro/Documents/Codagem%20-%20Programação/ML_Bitcoin2026/config.py), [main.py](file:///c:/Users/pedro/Documents/Codagem%20-%20Programação/ML_Bitcoin2026/main.py), [src/data_loader.py](file:///c:/Users/pedro/Documents/Codagem%20-%20Programação/ML_Bitcoin2026/src/data_loader.py), [src/features.py](file:///c:/Users/pedro/Documents/Codagem%20-%20Programação/ML_Bitcoin2026/src/features.py), [src/model.py](file:///c:/Users/pedro/Documents/Codagem%20-%20Programação/ML_Bitcoin2026/src/model.py), [src/walk_forward.py](file:///c:/Users/pedro/Documents/Codagem%20-%20Programação/ML_Bitcoin2026/src/walk_forward.py), [src/backtest.py](file:///c:/Users/pedro/Documents/Codagem%20-%20Programação/ML_Bitcoin2026/src/backtest.py), [src/baselines.py](file:///c:/Users/pedro/Documents/Codagem%20-%20Programação/ML_Bitcoin2026/src/baselines.py), [src/evaluate.py](file:///c:/Users/pedro/Documents/Codagem%20-%20Programação/ML_Bitcoin2026/src/evaluate.py)
- **Testes (`23/23` passando):** [tests/test_no_leakage.py](file:///c:/Users/pedro/Documents/Codagem%20-%20Programação/ML_Bitcoin2026/tests/test_no_leakage.py), [tests/test_allocation.py](file:///c:/Users/pedro/Documents/Codagem%20-%20Programação/ML_Bitcoin2026/tests/test_allocation.py), [tests/test_calendar.py](file:///c:/Users/pedro/Documents/Codagem%20-%20Programação/ML_Bitcoin2026/tests/test_calendar.py), [tests/test_inference.py](file:///c:/Users/pedro/Documents/Codagem%20-%20Programação/ML_Bitcoin2026/tests/test_inference.py)
- **Relatórios e travas:** [reports/phase_1_report.md](file:///c:/Users/pedro/Documents/Codagem%20-%20Programação/ML_Bitcoin2026/reports/phase_1_report.md), [reports/phase_2_report.md](file:///c:/Users/pedro/Documents/Codagem%20-%20Programação/ML_Bitcoin2026/reports/phase_2_report.md), [reports/phase_3a_report.md](file:///c:/Users/pedro/Documents/Codagem%20-%20Programação/ML_Bitcoin2026/reports/phase_3a_report.md), [reports/config_frozen.json](file:///c:/Users/pedro/Documents/Codagem%20-%20Programação/ML_Bitcoin2026/reports/config_frozen.json), [reports/holdout_result.json](file:///c:/Users/pedro/Documents/Codagem%20-%20Programação/ML_Bitcoin2026/reports/holdout_result.json), [reports/trials_log.csv](file:///c:/Users/pedro/Documents/Codagem%20-%20Programação/ML_Bitcoin2026/reports/trials_log.csv)
- **Gráficos:** [equity_curve_comparison.png](file:///c:/Users/pedro/Documents/Codagem%20-%20Programação/ML_Bitcoin2026/reports/equity_curve_comparison.png), [drawdowns.png](file:///c:/Users/pedro/Documents/Codagem%20-%20Programação/ML_Bitcoin2026/reports/drawdowns.png), [allocation_evolution.png](file:///c:/Users/pedro/Documents/Codagem%20-%20Programação/ML_Bitcoin2026/reports/allocation_evolution.png), [allocation_and_null_hist.png](file:///c:/Users/pedro/Documents/Codagem%20-%20Programação/ML_Bitcoin2026/reports/allocation_and_null_hist.png), [holdout_equity_curve.png](file:///c:/Users/pedro/Documents/Codagem%20-%20Programação/ML_Bitcoin2026/reports/holdout_equity_curve.png)
