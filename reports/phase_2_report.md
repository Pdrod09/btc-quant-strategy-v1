# Relatório da Fase 2 — Modelos e Walk-Forward Purgado (Prompt v2.3)

- **Status:** Concluída — **aguardando aprovação explícita do usuário para iniciar a Fase 3a**
- **Data:** `2026-12-20`
- **`config_hash` Modo A (oficial, excl. `n_trials_prior`):** `d497fb67be6b4c7596e2915869833d293281cf73291a086461149b61ef35b0f9`
- **`config_hash` Modo B (comparativo):** `8dca2dca75625a20b2480f9228cd72453aee05c44df93e964106ea76812e9335`
- **SHA-256 dos dados (`data/btc_usdt_1d.parquet`):** `c23bea56573c3a6ef8e91fe0d06a6ce0f9e2f76139727e1290383029d4d2df93`
- **Hold-out (`2026-06-23`..`2026-12-19`):** **INTOCADO** (`holdout_touched = false`)

---

## 1. O que foi feito

1. **Verificação da API `scikit-learn==1.10.0`:**
   - Confirmado via inspeção direta da assinatura e docstring de `LogisticRegression`:
     - A perda é normalizada por `1 / n_samples` tanto no log-loss quanto no termo L2:
       `(1/n) * sum(logloss) + 0.5 * alpha * (1/n) * ||w||^2`.
     - Portanto, **`LogisticRegression(l1_ratio=0.0, alpha=2.0, max_iter=1000)`** é exatamente equivalente a `C = 0.5`, sem emitir `DeprecationWarning`.
   - `make_logreg()` implementado em [src/model.py](file:///c:/Users/pedro/Documents/Codagem%20-%20Programação/ML_Bitcoin2026/src/model.py) com ramos de contingência para `1.8–1.9` e `< 1.8`.
2. **Modelos ([src/model.py](file:///c:/Users/pedro/Documents/Codagem%20-%20Programação/ML_Bitcoin2026/src/model.py)):**
   - **Modo A (oficial):** `Pipeline([("clipper", TrainOnlyClipper()), ("scaler", StandardScaler()), ("model", Ridge(alpha=100.0))])` (com suporte opcional a `HuberRegressor`), `XGBRegressor` determinístico (`n_jobs=1`, `tree_method="hist"`, `max_depth=2`, `min_child_weight=15`, `lr=0.03`, `n_estimators=100`, `subsample=0.75`, `colsample_bytree=0.75`, `random_state=42`), ensemble 50/50, *shrinkage* `s = 0.5` em direção a `train_mean` (ou `zero`) e variância EWMA `zero-mean` RiskMetrics (`lambda = 0.94`) escalada a `h`.
   - **Modo B (comparativo):** `make_logreg()` + `XGBClassifier` com calibração sigmoide **estritamente temporal** (`CalibratedClassifierCV` envolvendo o **`Pipeline` completo** com `cv=PurgedTimeSeriesSplit(n_splits=3, purge=h+1, embargo=embargo)` quando `n_train >= 1000`; nos primeiros 9 folds com `n_train < 1000`, calibração pulada e registrada em log). Percentis `p0` (p50) e `p1` (p90) calculados sobre probabilidades *out-of-fold* dentro do treino.
   - Métricas preditivas OOS avaliadas **sempre contra `y_raw`** (nunca winsorizado), incluindo suporte a erro-padrão Newey-West (HAC) quando `h > 1`.
3. **Walk-forward purgado ([src/walk_forward.py](file:///c:/Users/pedro/Documents/Codagem%20-%20Programação/ML_Bitcoin2026/src/walk_forward.py)):**
   - `PurgedTimeSeriesSplit` reutilizável em `CalibratedClassifierCV`.
   - Expansivo mensal (`min_train_days = 730` inclusivo, `test_step_days = 30`, `purge = h + 1 = 2`, `embargo = h = 1`, barreira total `= 3`).
   - Mesma barreira imposta na fronteira pesquisa → hold-out (`last_research = 2026-06-20`, `first_holdout = 2026-06-23`).
   - `run_holdout_walk_forward` (`continue_wf`) implementado, **não executado**.
4. **Trava de execução única do hold-out ([main.py](file:///c:/Users/pedro/Documents/Codagem%20-%20Programação/ML_Bitcoin2026/main.py)):**
   - Comandos `--freeze` (`reports/config_frozen.json`) e `--holdout` (`reports/holdout_executed.lock` + `reports/holdout_result.json`), recusando execução se `--allow-synthetic` estiver ativo, se `config_frozen.json` faltar, se `config_hash` ou `data_sha256` divergirem, ou se `.lock` já existir.

---

## 2. Fronteiras Executadas (73 folds mensais)

| Item | Valor |
|---|---|
| Período OOS de pesquisa | `2020-07-20` a `2026-06-20` (**`2.162` dias**) |
| Fold 0 (primeiro) | Treino `2018-07-19..2020-07-17` (`730` linhas) → barreira 3d → Teste `2020-07-20..2020-08-18` (`30` dias) |
| Fold 72 (último) | Treino `2018-07-19..2026-06-16` (`2.890` linhas) → barreira 3d → Teste `2026-06-19..2026-06-20` (`2` dias) |
| Hold-out reservado | `2026-06-23` a `2026-12-19` (`180` dias calendário / `178` avaliados) — **NÃO EXECUTADO** |
| Folds calibrados (Modo B) | `64 / 73` (`9` folds iniciais com `730..970 < 1000` sem calibração) |

---

## 3. Métricas Preditivas OOS (sempre contra `y_raw`)

### 3.1 Modo A — Regressão (OFICIAL, `n_eval = 2.162`)

| Modelo | MSE | MAE | R² OOS (C-T) | Spearman IC | p-valor IC | Dir. Acc. |
|---|---:|---:|---:|---:|---:|---:|
| Baseline constante (`train_mean`) | `0.0009186` | `0.02086` | `0.00000` | `0.0000` | — | `50.46%` |
| **Ridge (`alpha=100.0`)** | `0.0009200` | `0.02089` | `-0.00157` | **`+0.0343`** | `0.1111` | `49.81%` |
| XGBoost (`xgb_params`) | `0.0009247` | `0.02109` | `-0.00672` | `-0.0034` | `0.8753` | `50.09%` |
| Ensemble 50/50 (bruto) | `0.0009200` | `0.02095` | `-0.00158` | `+0.0138` | `0.5227` | `49.68%` |
| **Ensemble shrunk (`s=0.5`)** | `0.0009174` | `0.02087` | **`+0.00121`** | `+0.0065` | `0.7644` | `49.95%` |

**Leitura honesta (Modo A):**
- **O XGBoost não acrescentou valor à âncora linear em regressão:** o IC caiu de `+0.0343` (Ridge) para `-0.0034` (XGB) e o MSE piorou (`-0.00672` vs `-0.00157` de R² OOS).
- Nenhum IC é estatisticamente significativo a 5% (`p = 0.111` para Ridge, `p = 0.523` para ensemble, `p = 0.764` para shrunk).
- O pequeno R² OOS positivo (`+0.00121`) do `ensemble_shrunk` reflete redução de variância por encolhimento em direção a `train_mean`, mas a acurácia direcional (`49.95%`) está abaixo da baseline constante (`50.46%`).

### 3.2 Modo B — Classificação (COMPARATIVO, `n_eval = 2.162`)

| Modelo | Log-Loss | Brier Score | AUC |
|---|---:|---:|---:|
| Baseline constante (`base_rate`) | `0.69349` | `0.25017` | `0.4962` |
| LogReg (`l1_ratio=0.0, alpha=2.0`) | `0.69076` | `0.24882` | `0.5350` |
| XGBoost (`xgb_params`) | `0.69133` | `0.24911` | `0.5319` |
| **Ensemble 50/50** | **`0.69047`** | **`0.24868`** | **`0.5352`** |

*Médias dos percentis OOF de calibração: `p0 = 0.5178`, `p1 = 0.6044`.*

**Leitura honesta (Modo B):** há um leve ganho marginal de Log-Loss/Brier/AUC sobre a taxa-base constante (em linha com pequena autocorrelação/momentum diário-semanal), sendo que o ensemble supera marginalmente o LogReg isolado (`AUC 0.5352` vs `0.5350`). A significância econômica (após custos de `0.15%`/lado e comparação contra trend/vol/nulo) será testada rigorosamente na Fase 3a. **A configuração oficial permanece congelada no Modo A (princípio 3).**

---

## 4. Resultados dos Testes da Fase 2

Comando: `.venv\Scripts\python.exe -m pytest tests/test_no_leakage.py tests/test_calendar.py -v`

| Teste | Prompt Ref | Resultado |
|---|---|---|
| `test_01_feature_causal_invariance` | #1 | **PASSED** |
| `test_02_and_03_walk_forward_separation_and_purge_embargo` | #2, #3 | **PASSED** |
| `test_04_part1_train_only_clipper_isolation` | #4 (clipper) | **PASSED** |
| `test_04_complete_scaler_winsor_and_mode_b_calibration` | #4 (completo) | **PASSED** |
| `test_06a_oracle_shuffled_target_predictive` | #6a (20 seeds) | **PASSED** |
| `test_17_holdout_lock_guards` | #17 | **PASSED** |
| `test_13..18` + `test_config_hash_excludes_n_trials_prior` | #13, #14, #15, #18 | **PASSED** |

**Total: 11 passed in 76.26s** (sem warnings em `src`).

---

## 5. Artefatos gerados

- [src/model.py](file:///c:/Users/pedro/Documents/Codagem%20-%20Programação/ML_Bitcoin2026/src/model.py)
- [src/walk_forward.py](file:///c:/Users/pedro/Documents/Codagem%20-%20Programação/ML_Bitcoin2026/src/walk_forward.py)
- [main.py](file:///c:/Users/pedro/Documents/Codagem%20-%20Programação/ML_Bitcoin2026/main.py)
- [tests/test_no_leakage.py](file:///c:/Users/pedro/Documents/Codagem%20-%20Programação/ML_Bitcoin2026/tests/test_no_leakage.py)
- [reports/phase_2_diagnostics.json](file:///c:/Users/pedro/Documents/Codagem%20-%20Programação/ML_Bitcoin2026/reports/phase_2_diagnostics.json)
- `reports/phase_2_oos_mode_a.parquet` e `reports/phase_2_oos_mode_b.parquet`

## 6. Decisões e Desvios

- **Desvios:** Nenhum.
- **Nota técnica:** Durante a Fase 2 foi corrigido um erro inicial de gravação de arquivo que havia deixado o conteúdo de `walk_forward.py` em `model.py`; ambos foram separados e validados pelos 11 testes.
- **Repositório privado confirmado:** `btc-quant-strategy-v1` (conta `Pdrod09`), a ser criado e publicado ao final da Fase 3c.

---

## Próximo passo

**Pausa humana (Seção 11).** Aguardando sua aprovação explícita para iniciar a **Fase 3a: Backtest, baselines, inferência estatística e sensibilidade** (`src/backtest.py`, `src/baselines.py`, `src/evaluate.py`, testes #5, #6b, #7–#12 e #16, análise OFAT e `reports/trials_log.csv`).
