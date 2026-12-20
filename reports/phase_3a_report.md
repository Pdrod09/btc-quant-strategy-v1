# Relatório da Fase 3a — Backtest, Baselines, Inferência e Sensibilidade (Prompt v2.3)

- **Status:** Concluída — **aguardando usuário informar `n_trials_prior` e autorizar `--freeze` (Fase 3b) e `--holdout` (Fase 3c)**
- **Data:** `2026-12-20`
- **Período OOS de pesquisa:** `2020-07-20` a `2026-06-20` (`2.162` dias ≈ `5,92` anos)
- **Hold-out (`2026-06-23` a `2026-12-19`):** **INTOCADO** (não executado)
- **`config_hash` oficial (Modo A, excl. `n_trials_prior`):** `d497fb67be6b4c7596e2915869833d293281cf73291a086461149b61ef35b0f9`
- **Dataset SHA-256:** `c23bea56573c3a6ef8e91fe0d06a6ce0f9e2f76139727e1290383029d4d2df93`

> **Veredito preliminar de pesquisa (antes do hold-out): SEM EVIDÊNCIA DE EDGE.**  
> A estratégia oficial (Modo A, `h=1`, Kelly contínuo) entregou **Sharpe `0.357` (IC 95%: `[-0.447, +1.162]`)**, ficando **estatisticamente pior** que Buy & Hold (`ΔSR = -0.495`, IC 95% `[-0.891, -0.115]`), pior que exposição constante equivalente (`ΔSR = -0.490`, IC 95% `[-0.892, -0.114]`), pior que `trend_plus_vol` (`ΔSR = -0.668`, IC 95% `[-1.251, -0.097]`) e no **percentil `12,4%`** da distribuição nula de *circular block shift*.

---

## 1. Verificação de Sanidade da Alocação (Seção 6.2)

### Estratégia Oficial (Modo A — `kelly_cont`, `h=1`, EMA `span=3`)
- **Média / mediana alvo:** `46.72%` / `43.41%`
- **Percentis (`p5 / p25 / p75 / p95 / max`):** `5.74%` / `23.76%` / `67.75%` / `97.58%` / `100.00%`
- **Exposição média realizada:** **`46.65%`**
- **Dias saturados:** `0.37%` em `0%` e `0.00%` em `100%` (total `0.37%` — **sem** comportamento *bang-bang*)
- **Warnings (Seção 6.2):** **Nenhum** para a estratégia oficial.

*(Para fins de comparação, a referência **Opção 3 `kelly_binary` (teto 25%)** disparou WARNINGs esperados: exposição média `2.09% < 10%` e `p95 = 3.39% < 30%`, demonstrando empiricamente o subdimensionamento do Kelly binário clássico.)*

---

## 2. Tabela Comparativa de Desempenho (OOS Pesquisa, `2020-07-20`..`2026-06-20`)

Todos os ativos cripto/estratégias usam calendário **365**, custos **`0.15%` por lado** (`0.10%` taxa + `0.05%` slippage), contabilidade em saldo real (`qty_btc`, `cash_usdt`) e trava `5%`. `SP500` e `IBOV_USD` usam **calendário nativo 252** (*índices de preço, sem dividendos*).

| Estratégia | Total Ret | CAGR | Vol Anual | Sharpe (IC 95% M/L) | Sortino | MDD | Max DD (dias) | Calmar | Trades | Turnover/ano | Custos (% cap. ini.) | Exp. Média |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Oficial Modo A (`kelly_cont`)** | +44.38% | +6.40% | 29.59% | **0.357** `[-0.447, 1.162]` | 0.516 | -49.73% | 1.062 | 0.129 | 1.372 | **30.99×** | **44.00%** | 46.65% |
| Buy & Hold BTC | +590.09% | +38.56% | 57.93% | 0.852 `[0.048, 1.656]` | 1.270 | -76.63% | 846 | 0.503 | 1 | 0.17× | 0.15% | 100.00% |
| Trend (`SMA_200`) | +611.55% | +39.28% | 43.44% | 0.979 `[0.180, 1.777]` | 1.504 | -64.37% | 1.050 | 0.610 | 52 | 8.77× | 39.34% | 59.07% |
| Vol Targeting (`40%`) | +346.57% | +28.74% | 40.15% | 0.830 `[0.025, 1.634]` | 1.230 | -61.51% | 825 | 0.467 | 359 | 4.92× | 15.25% | 75.56% |
| **Trend + Vol (melhor baseline)** | +400.91% | +31.26% | 31.26% | **1.026** `[0.232, 1.820]` | **1.599** | **-43.60%** | 993 | **0.717** | 256 | 9.13× | 29.11% | 46.17% |
| Exp. Constante Eq. (`46.6%`) | +210.98% | +21.11% | 26.85% | 0.848 `[0.044, 1.651]` | 1.264 | -46.74% | 840 | 0.452 | 38 | 0.43× | 0.79% | 46.59% |
| Linear sozinho (`Ridge 100`) | +53.56% | +7.51% | 29.34% | 0.394 `[-0.412, 1.199]` | 0.567 | -47.25% | 1.316 | 0.159 | 1.609 | 43.97× | 67.74% | 44.24% |
| *Diagnóstico:* XGBoost sozinho | +90.75% | +11.52% | 31.15% | 0.505 `[-0.297, 1.307]` | 0.749 | -55.20% | 1.055 | 0.209 | 1.111 | 23.67× | 39.50% | 48.65% |
| *Comparativo:* Modo A (`z-score` 1b) | +91.44% | +11.59% | 34.89% | 0.488 `[-0.313, 1.289]` | 0.725 | -54.95% | 1.498 | 0.211 | 1.481 | 35.11× | 61.01% | 49.29% |
| *Comparativo:* Modo B (`prob_linear`) | +159.55% | +17.47% | 23.47% | 0.802 `[0.016, 1.589]` | 1.264 | -34.34% | 1.323 | 0.509 | 1.107 | 27.55× | 56.96% | 18.51% |
| *Referência:* Modo B (`kelly_binary`) | +7.29% | +1.19% | 1.59% | 0.754 `[-0.042, 1.550]` | 1.150 | -3.40% | 846 | 0.352 | 9 | 0.09× | 0.08% | 2.09% |
| *Contexto 252:* S&P 500 (`^GSPC`, s/ div.) | +130.66% | +15.23% | 16.76% | 0.930 | 1.339 | -25.43% | — | 0.599 | — | — | — | — |
| *Contexto 252:* IBOV USD (`^BVSP/USDBRL`, s/ div.) | +67.78% | +9.26% | 23.20% | 0.498 | 0.714 | -31.78% | — | 0.291 | — | — | — | — |

> *Aviso sobre dividendos:* `^GSPC` e `^BVSP` são índices de preço (sem reinvestimento de dividendos), o que subestima seus retornos totais frente ao BTC em janelas longas.

---

## 3. Inferência Estatística e Controle de *Overfitting* (Seção 8.2)

### 3.1 Erro-padrão de Mertens/Lo (unidade diária `sr_diario = 0.0187`, `skew = +0.144`, `kurt = 12.97`, `T = 5.92` anos)
- **SE(`SR_anual`):** `0.411` (`radicand_ok = True`)
- **IC 95% do Sharpe oficial:** **`[-0.447, +1.162]`** (inclui zero com folga)

### 3.2 Bootstrap Estacionário Pareado (`bloco médio = 20`, `n_boot = 2.000`)

| Comparação | `ΔSharpe` obs | IC 95% `ΔSharpe` | `P(Estrat > Bench)` | `ΔMDD` obs | IC 95% `ΔMDD` | `P(MDD melhor)` |
|---|---:|---:|---:|---:|---:|---:|
| vs **Buy & Hold BTC** | **`-0.495`** | `[-0.891, -0.115]` | **`0.55%`** | `+26.90 pp` | `[-2.31, +33.52] pp` | `95.9%` |
| vs **Trend + Vol** (melhor baseline) | **`-0.668`** | `[-1.251, -0.097]` | **`1.10%`** | `-6.12 pp` | `[-32.65, +10.51] pp` | `19.3%` |
| vs **Exp. Constante Eq. (`46.6%`)** | **`-0.490`** | `[-0.892, -0.114]` | **`0.45%`** | `-2.98 pp` | `[-30.93, +3.57] pp` | `6.7%` |

- Em **todas as três comparações**, o IC 95% de `ΔSharpe` é **inteiramente negativo**. A estratégia oficial destruiu valor ajustado ao risco em relação à própria exposição média constante (`46.6%` fixo), evidenciando *market timing* líquido negativo após custos.

### 3.3 Distribuição Nula (*Circular Block Shift*, `500` shifts, mín. `30` dias)
- Média nula: **`0.584`** (`std = 0.204`, `p5 = 0.268`, `p50 = 0.582`, `p95 = 0.901`)
- Estratégia oficial (`0.357`): **percentil `12,4%`** (pior que `87,6%` dos deslocamentos aleatórios da própria série de pesos!).

### 3.4 Deflated Sharpe Ratio (DSR — **provisório com `n_trials_prior = 0`**)
- `reports/trials_log.csv`: `22` linhas totais (`6` `stress_test` **excluídos**), **`N = 16`** tentativas únicas elegíveis (`research`/`sensitivity`).
- `Var[SR_d] = 8.83e-5` → `SR_0 (diário) = 0.0169` (anual `0.323`).
- **`DSR = 0.533`** (muito abaixo do limiar padrão `0.95` — e diminuirá ainda mais caso o usuário informe `n_trials_prior > 0` antes da Fase 3b).

---

## 4. Análise de Sensibilidade OFAT (`origem="sensitivity"`) e Testes de Estresse (`origem="stress_test"`)

> **Estritamente diagnósticos (Princípio 3).** Nenhum valor abaixo altera a configuração oficial.

### 4.1 OFAT (`origem="sensitivity"`, entra no DSR)

| Variante | Sharpe | CAGR | MDD | Turnover/ano | Custos (%) | Exp. Média |
|---|---:|---:|---:|---:|---:|---:|
| **Oficial (`k=0.25, s=0.5, th=0.05, ema=3, h=1`)** | **0.357** | **+6.40%** | **-49.73%** | **30.99×** | **44.00%** | **46.65%** |
| `kelly_fraction = 0.1` | 0.162 | +1.27% | -28.90% | 11.87× | 12.54% | 20.17% |
| `kelly_fraction = 0.5` | 0.601 | +17.99% | -65.07% | 38.33× | 85.60% | 68.28% |
| `mu_shrinkage = 0.25` | 0.389 | +7.17% | -49.98% | 16.92× | 23.28% | 47.99% |
| `mu_shrinkage = 1.0` | 0.402 | +8.11% | -50.54% | 43.82× | 69.56% | 45.83% |
| `shrink_target = "zero"` | 0.289 | +4.07% | -41.83% | 29.62× | 37.62% | 32.41% |
| `min_trade_threshold = 0.00` | 0.357 | +6.38% | -50.23% | 33.83× | 48.25% | 46.73% |
| `min_trade_threshold = 0.02` | 0.361 | +6.53% | -50.03% | 33.35× | 47.67% | 46.70% |
| `min_trade_threshold = 0.10` | 0.362 | +6.51% | -49.88% | 26.23× | 36.76% | 46.32% |
| `ema_span = 5` | 0.419 | +8.22% | -48.99% | 20.51× | 30.25% | 46.48% |
| `ema_span = 7` | 0.474 | +9.85% | -47.16% | 15.30× | 23.95% | 46.49% |
| `horizon = 3` (`tranches`) | 0.734 | +18.49% | -43.54% | 11.56× | 23.33% | 48.06% |
| `horizon = 7` (`tranches`) | 0.591 | +13.83% | -48.21% | 7.25× | 12.74% | 49.05% |

**Leitura OFAT:**
- Aumentar `ema_span` (`3 → 5 → 7`) e `horizon` (`1 → 3 → 7` com `tranches`) melhora monotonicamente o Sharpe porque **corta o turnover e o arrasto brutal de custos** (`31× → 15× → 7×`). Mesmo assim, **nenhum ponto da grade OFAT supera o Buy & Hold (`0.852`) nem `trend_plus_vol` (`1.026`)**.
- Nota para `h > 1`: em `h=3`, `ensemble_shrunk` teve `IC = +0.042` (`p=0.050` ingênuo, sem ajuste HAC); em `h=7`, `xgb` teve `IC = +0.081` (`p=0.0002` ingênuo, sobreposto `MA(6)`). Isso justifica pesquisar horizontes maiores em uma *nova rodada* futura (nunca alterando esta rodada congelada).

### 4.2 Testes de Estresse (`origem="stress_test"`, excluídos do DSR)

| Teste de Estresse | Sharpe | CAGR | MDD | Turnover/ano | Custos (%) | Exp. Média |
|---|---:|---:|---:|---:|---:|---:|
| `exec_price_mode = close_t+1` (~24h atraso) | 0.360 | +6.41% | -51.49% | 30.36× | 42.08% | 46.63% |
| `exec_price_mode = mid_hl_t+1` (proxy TWAP) | 0.322 | +4.86% | -54.37% | 30.71× | 41.10% | 46.61% |
| Custos `×0.5` (`0.075%/lado`) | 0.435 | +8.87% | -47.85% | 30.98× | 23.70% | 46.65% |
| Custos `×2.0` (`0.30%/lado`) | 0.197 | +1.47% | -54.28% | 30.97× | 75.70% | 46.66% |
| Taxa BNB (`0.075% + 0.05% slip.`) | 0.384 | +7.22% | -49.11% | 30.99× | 37.59% | 46.65% |
| `cash_apy = 0.04` (vs BH SR `0.785`) | 0.259 | +7.51% | -45.77% | 31.19× | 45.47% | 43.40% |

---

## 5. Desempenho por Ano / Regime (destaque taxa zero Binance)

| Regime | Dias | Strat Ret | Strat SR | Strat MDD | Strat Exp | BH Ret | BH SR | BH MDD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `2020` (parcial) | 165 | +46.68% | +2.99 | -11.77% | 41.4% | +219.71% | +4.80 | -17.54% |
| `2021` | 365 | +10.15% | +0.44 | -28.03% | 44.8% | +62.70% | +1.00 | -53.14% |
| `2022` | 365 | -30.99% | -1.50 | -34.19% | 26.1% | -65.18% | -1.33 | -66.73% |
| `2023` | 365 | +41.74% | +1.45 | -20.49% | 53.2% | +165.87% | +2.43 | -20.00% |
| `2024` | 366 | +35.55% | +1.18 | -22.99% | 50.1% | +114.11% | +1.70 | -26.15% |
| `2025` | 365 | -10.19% | -0.30 | -24.20% | 62.4% | -6.08% | +0.06 | -32.02% |
| `2026` (até 06-20) | 171 | -24.95% | -2.16 | -29.04% | 44.6% | -28.73% | -1.20 | -37.20% |
| **Zero-Fee (`2022-07-08..2023-03-21`)** | 257 | **-2.16%** | **-0.03** | -18.33% | 29.3% | **+26.19%** | **+0.87** | -35.44% |

A estratégia não depende do período de taxa zero (na verdade perdeu `-2.16%` contra `+26.19%` do BH lá), mas ficou atrás do BH em Sharpe em **todos** os anos individuais avaliados.

---

## 6. Testes Automatizados (Suíte Completa)

Comando: `.venv\Scripts\python.exe -m pytest tests/ -v`

- **23/23 PASSED em `69.08s` (zero warnings em `src`)**
  - `tests/test_allocation.py`: #7, #8, #9, #10, #11, #12 (**6 passed**)
  - `tests/test_calendar.py`: #13, #14, #15, #18 + `config_hash` (**5 passed**)
  - `tests/test_inference.py`: #16 (conversões, Lo/Mertens, cálculo manual, guarda `|sr_diario| > 0.5`, monotonicidade DSR e `logging.warning` para `N < 2`) (**4 passed**)
  - `tests/test_no_leakage.py`: #1, #2, #3, #4 (completo), #5, #6a (20 seeds), #6b (20 seeds), #17 (**8 passed**)

---

## 7. Gráficos e Artefatos Gerados

- [equity_curve_comparison.png](file:///c:/Users/pedro/Documents/Codagem%20-%20Programação/ML_Bitcoin2026/reports/equity_curve_comparison.png)
- [drawdowns.png](file:///c:/Users/pedro/Documents/Codagem%20-%20Programação/ML_Bitcoin2026/reports/drawdowns.png)
- [allocation_evolution.png](file:///c:/Users/pedro/Documents/Codagem%20-%20Programação/ML_Bitcoin2026/reports/allocation_evolution.png)
- [allocation_and_null_hist.png](file:///c:/Users/pedro/Documents/Codagem%20-%20Programação/ML_Bitcoin2026/reports/allocation_and_null_hist.png)
- [trials_log.csv](file:///c:/Users/pedro/Documents/Codagem%20-%20Programação/ML_Bitcoin2026/reports/trials_log.csv)
- [phase_3a_diagnostics.json](file:///c:/Users/pedro/Documents/Codagem%20-%20Programação/ML_Bitcoin2026/reports/phase_3a_diagnostics.json)

---

## Próximo passo — Pausa humana obrigatória (Seção 11, Fase 3a → 3b/3c)

Antes de eu executar `python main.py --freeze` (Fase 3b) e `python main.py --holdout` **uma única vez** (Fase 3c), por favor informe:
1. **`n_trials_prior`** (número de tentativas/ideias prévias fora deste `trials_log.csv`; excluído do `config_hash`). Se não informar, usarei `0` e registrarei explicitamente: *"DSR assume nenhuma pesquisa prévia"*.
2. Confirmação explícita para **congelar a configuração (`--freeze`) e executar o hold-out virgem (`--holdout`)**, gerar `reports/summary.md` final e publicar o repositório privado **`btc-quant-strategy-v1`** no GitHub.
