# Relatório da Fase 2 — Modelos e Walk-Forward Purgado (Prompt v2.3)

- **Status:** Concluída — **aguardando aprovação explícita do usuário para iniciar a Fase 3a**
- **Data:** `2026-12-20`
- **`config_hash` Modo A (oficial):** `d497fb67be6b4c7596e2915869833d293281cf73291a086461149b61ef35b0f9`
- **`config_hash` Modo B (comparativo):** `8dca2dca75625a20b2480f9228cd72453aee05c44df93e964106ea76812e9335`
- **Dataset SHA-256:** `c23bea56573c3a6ef8e91fe0d06a6ce0f9e2f76139727e1290383029d4d2df93`
- **Hold-out tocado?** **NÃO** (`2026-06-23` a `2026-12-19` totalmente intocado)

---

## 1. O que foi feito

1. **[src/model.py](file:///c:/Users/pedro/Documents/Codagem%20-%20Programação/ML_Bitcoin2026/src/model.py):**
   - **Modo A (oficial):** `Pipeline([TrainOnlyClipper, StandardScaler, Ridge(alpha=100.0)])` (com alternativa `HuberRegressor`) + `XGBRegressor` (parâmetros congelados da seção 1.1, `n_jobs=1`, `tree_method="hist"`), ensemble 50/50, *shrinkage* `s = 0.5` em direção a `train_mean` (ou `zero`) e variância EWMA `zero-mean` RiskMetrics (`lambda = 0.94`, escalada linearmente em `h`).
   - **Modo B (comparativo):** `make_logreg()` verificado para **`scikit-learn==1.10.0`** — na versão 1.10, a perda é normalizada por `1 / n_samples` tanto no *logloss* quanto na penalidade L2, logo `LogisticRegression(l1_ratio=0.0, alpha=2.0, max_iter=1000)` equivale exatamente a `C = 0.5` sem `DeprecationWarning`. `CalibratedClassifierCV(method="sigmoid", cv=PurgedTimeSeriesSplit(...))` envolve sempre o `Pipeline` completo (`clipper + scaler + model`) quando `n >= 1000`; `p0`/`p1` são estimados exclusivamente de probabilidades *out-of-fold* temporais dentro de cada janela de treino.
   - Métricas preditivas OOS sempre contra `y_raw` (nunca winsorizado), incluindo suporte a erro-padrão HAC Newey-West para `h > 1`.
2. **[src/walk_forward.py](file:///c:/Users/pedro/Documents/Codagem%20-%20Programação/ML_Bitcoin2026/src/walk_forward.py):**
   - `PurgedTimeSeriesSplit` compatível com `scikit-learn`.
   - Walk-forward expansivo com `min_train_days = 730` inclusivo, `test_step_days = 30`, barreira `h + 1 + embargo = 3` dias tanto entre folds quanto entre pesquisa (`<= 2026-06-20`) e hold-out (`>= 2026-06-23`).
   - `run_holdout_walk_forward` implementado em modo `continue_wf` (**não executado** nesta fase).
   - `train_final_production_model()` opcional implementado.
3. **[main.py](file:///c:/Users/pedro/Documents/Codagem%20-%20Programação/ML_Bitcoin2026/main.py):**
   - Comandos `--freeze` (grava `reports/config_frozen.json` com `config_hash`, `data_sha256` e commit git) e `--holdout` (recusa rodar sem `config_frozen.json`, com `--allow-synthetic`, com divergência de hashes ou se `reports/holdout_executed.lock` existir).
   - `n_trials_prior` aceito via `--n-trials-prior` e excluído do `config_hash`.
4. **Incidentes corrigidos durante execução:**
   - Um `write_file` inicial salvou o conteúdo de `walk_forward.py` em `src/model.py`, causando importação circular imediata; ambos os arquivos foram reescritos corretamente e validados por toda a suíte.

---

## 2. Métricas Preditivas OOS — Período de Pesquisa (`2020-07-20` a `2026-06-20`)

- **73 folds mensais** (`fold 0`: treino `2018-07-19..2020-07-17` (`n=730`), teste `2020-07-20..2020-08-18`; `fold 72`: treino `2018-07-19..2026-06-16` (`n=2890`), teste `2026-06-19..2026-06-20`).
- **2.162 observações avaliadas** contra `y_raw` (`h = 1`).

### 2.1 Modo A (Regressão — oficial)

| Modelo | MSE | MAE | R² OOS (CT) | Spearman IC | p-valor IC | Dir. Acc | Δ MSE vs Base |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline (`train_mean`) | `0.00091855` | `0.020859` | `0.00000` | `0.0000` | — | `50.46%` | `0.0` |
| Linear (`Ridge 100`) | `0.00092000` | `0.020893` | `-0.00157` | `+0.0343` | `0.1111` | `49.81%` | `+1.44e-6` |
| `XGBRegressor` | `0.00092473` | `0.021087` | `-0.00672` | `-0.0034` | `0.8753` | `50.09%` | `+6.18e-6` |
| Ensemble 50/50 (bruto) | `0.00092001` | `0.020953` | `-0.00158` | `+0.0138` | `0.5227` | `49.68%` | `+1.45e-6` |
| Ensemble *shrunk* (`s=0.5`) | `0.00091744` | `0.020874` | **`+0.00121`** | `+0.0065` | `0.7644` | `49.95%` | `-1.11e-6` |

**Leitura honesta (Modo A):**
- **Nenhum modelo apresenta IC de Spearman estatisticamente significativo** em `h=1` (`p >= 0.11`).
- O **XGBoost piorou** a âncora linear em MSE, MAE, R² OOS e IC (`-0.0034` vs `+0.0343`).
- O pequeno R² OOS positivo (`+0.00121`) do `ensemble_shrunk` reflete sobretudo redução de variância por encolhimento em direção à média histórica, **não** forte poder direcional (`dir_acc = 49.95%` < baseline `50.46%`).

### 2.2 Modo B (Classificação — comparativo)

- **64 de 73 folds calibrados** (primeiros 9 folds com `n < 1000` sem calibração, conforme regra da seção 4).
- Percentis OOF médios: `p0 = 0.5178`, `p1 = 0.6044`.

| Modelo | Log-Loss | Brier Score | AUC |
|---|---:|---:|---:|
| Baseline (`base_rate` treino) | `0.69349` | `0.25017` | `0.4962` |
| Linear (`LogReg alpha=2.0`) | `0.69076` | `0.24882` | `0.5350` |
| `XGBClassifier` | `0.69133` | `0.24911` | `0.5319` |
| Ensemble 50/50 | **`0.69047`** | **`0.24868`** | **`0.5352`** |

**Leitura honesta (Modo B):**
- No problema binário de direção, há um sinal fraco mas consistente acima da baseline constante (AUC `~0.535`, queda de `0.0030` em log-loss). Contudo, o **XGBoost acrescentou apenas `+0.0002` de AUC** sobre a regressão logística isolada (`0.5352` vs `0.5350`). A relevância econômica líquida de custos (`0.15%` por lado) será avaliada apenas na Fase 3.

---

## 3. Resultados dos Testes da Fase 2

Comando: `.venv\Scripts\python.exe -m pytest tests/test_no_leakage.py tests/test_calendar.py -v`

| Teste | Prompt Ref | Resultado |
|---|---|---|
| `test_01_feature_causal_invariance` | #1 | **PASSED** |
| `test_02_and_03_walk_forward_separation_and_purge_embargo` | #2, #3 | **PASSED** |
| `test_04_part1_train_only_clipper_isolation` | #4 (clipper) | **PASSED** |
| `test_04_complete_scaler_winsor_and_mode_b_calibration` | #4 (completo) | **PASSED** |
| `test_06a_oracle_shuffled_target_predictive` (20 seeds, A & B) | #6a | **PASSED** |
| `test_17_holdout_lock_guards` | #17 | **PASSED** |
| `test_13_dynamic_timestamp_parser_ms_and_us` | #13 | **PASSED** |
| `test_14_benchmark_alignment_and_native_sortino` | #14 | **PASSED** |
| `test_15_no_silent_synthetic_fallback` | #15 | **PASSED** |
| `test_18_forming_candle_end_date_and_parquet_hash` | #18 | **PASSED** |
| `test_config_hash_excludes_n_trials_prior` | Sec 1.1 | **PASSED** |

**Total: 11 passed in 76.26s** (zero warnings em `src`).

---

## 4. Artefatos gerados

- [src/model.py](file:///c:/Users/pedro/Documents/Codagem%20-%20Programação/ML_Bitcoin2026/src/model.py)
- [src/walk_forward.py](file:///c:/Users/pedro/Documents/Codagem%20-%20Programação/ML_Bitcoin2026/src/walk_forward.py)
- [main.py](file:///c:/Users/pedro/Documents/Codagem%20-%20Programação/ML_Bitcoin2026/main.py)
- [reports/phase_2_diagnostics.json](file:///c:/Users/pedro/Documents/Codagem%20-%20Programação/ML_Bitcoin2026/reports/phase_2_diagnostics.json)
- `reports/phase_2_oos_mode_a.parquet`, `reports/phase_2_oos_mode_b.parquet`

---

## 5. Desvios e próximos passos

- **Desvios:** Nenhum em relação à configuração oficial congelada (seção 1.1). O Modo B é estritamente comparativo; o backtest oficial da Fase 3 seguirá o **Modo A** (`allocation_rule="kelly_cont"`).
- **Decisão registrada:** Nome do repositório privado no GitHub confirmado como **`btc-quant-strategy-v1`**.

**Pausa humana (Seção 11).** Aguardando sua aprovação explícita para iniciar a **Fase 3a: Backtest, baselines, inferência estatística e sensibilidade** (`src/backtest.py`, `src/baselines.py`, `src/evaluate.py`, testes #5, #6b, #7–12 e #16, `trials_log.csv`, gráficos PNG e relatório de pesquisa).
