# Relatório da Fase 1 — Dados e Engenharia de Features (Prompt v2.3)

- **Status:** Concluída — **aguardando aprovação explícita do usuário para iniciar a Fase 2**
- **Data:** `2026-12-20`
- **`config_hash` (SHA-256, excl. `n_trials_prior`):** `d497fb67be6b4c7596e2915869833d293281cf73291a086461149b61ef35b0f9`
- **Ambiente:** Python `3.12.9` (`.venv` com `--system-site-packages`), `scikit-learn==1.10.0`, `xgboost==3.4.1`, `statsmodels==0.15.0`, `pandas==3.0.6`, `numpy==2.3.5`, `scipy==1.18.0`, `yfinance==1.9.0`, `pyarrow==26.0.0`, `pytest==9.1.1`.

---

## 1. O que foi feito

1. **Configuração congelada e testes:**
   - Criado [config.py](file:///c:/Users/pedro/Documents/Codagem%20-%20Programação/ML_Bitcoin2026/config.py) com dataclass imutável `Config` contendo **todos** os valores oficiais da seção 1.1 do `prompt_v2.3`, serialização JSON determinística e `config_hash` SHA-256 excluindo `n_trials_prior`.
   - Criado [pytest.ini](file:///c:/Users/pedro/Documents/Codagem%20-%20Programação/ML_Bitcoin2026/pytest.ini) com `filterwarnings = error` escopado a `^src(\.|$)` (e exceções explícitas para warnings internos de terceiros: `yfinance`, `matplotlib`, `statsmodels`).
   - Criado [requirements.txt](file:///c:/Users/pedro/Documents/Codagem%20-%20Programação/ML_Bitcoin2026/requirements.txt) com versões exatas pinadas (`==`).
2. **Coleta, validação e congelamento de dados ([src/data_loader.py](file:///c:/Users/pedro/Documents/Codagem%20-%20Programação/ML_Bitcoin2026/src/data_loader.py)):**
   - Download real de **107 arquivos mensais** (`2018-01` a `2026-11`) em `data.binance.vision`, **todos verificados via SHA-256 (`.CHECKSUM`)**.
   - Cauda parcial `2026-12-01` a `2026-12-19` obtida via API REST pública Binance (`/api/v3/klines`).
   - Parser dinâmico `ms` (13 dígitos, pré-2025) / `µs` (16 dígitos, 2025+) normalizado para `datetime64[ns, UTC]`.
   - Descarte obrigatório de candle em formação (`close_time > now(UTC)`) e checagem explícita caso `end_date > last_closed_date`.
   - Todas as colunas completas de klines preservadas (`open`, `high`, `low`, `close`, `volume`, `quote_asset_volume`, `number_of_trades`, `taker_buy_base_asset_volume`, `taker_buy_quote_asset_volume`, `open_time`, `close_time`).
   - Flag diagnóstica `is_zero_fee_regime` criada para **`2022-07-08` a `2023-03-21`** (inclusive): **257 linhas**.
   - Dataset congelado em `data/btc_usdt_1d.parquet` e `data/btc_usdt_1d.meta.json`:
     - **Linhas:** `3.275` (`2018-01-01` a `2026-12-19`, **0 lacunas, 0 duplicatas, 0 NaNs**)
     - **SHA-256:** `c23bea56573c3a6ef8e91fe0d06a6ce0f9e2f76139727e1290383029d4d2df93`
     - **Sintético:** `false`
   - Benchmarks via `yfinance==1.9.0` (`auto_adjust=True`, `MultiIndex` achatado, alinhamento UTC):
     - `^GSPC`: OK (`2.254` linhas)
     - `^BVSP`: OK (`2.228` linhas)
     - `USDBRL=X`: OK (`2.334` linhas)
     - `IBOV_USD` (`^BVSP / USDBRL=X`): OK (`2.228` linhas, **`fx_ffilled = 1` data** preenchida apenas em `USDBRL=X` para pregão B3)
     - **Aviso de dividendos:** `^GSPC` e `^BVSP` são índices de preço (sem dividendos), subestimando retorno total em janelas longas frente ao BTC.
3. **Engenharia de features ([src/features.py](file:///c:/Users/pedro/Documents/Codagem%20-%20Programação/ML_Bitcoin2026/src/features.py)):**
   - Conjunto fechado em **exatamente 12 variáveis estacionárias** (`FEATURES_12`).
   - `TrainOnlyClipper` compatível com `sklearn` (`percentile` p1/p99 e `mad` ±5 × 1,4826 × MAD com salvaguarda para `MAD == 0`).
   - Construtor de alvo `y_raw[t, h] = ln(open[t+1+h] / open[t+1])`, `build_binary_target` (sem desconto de custos) e `winsorize_train_target` (registrando viés de média induzido).
   - Diagnósticos salvos em [phase_1_diagnostics.json](file:///c:/Users/pedro/Documents/Codagem%20-%20Programação/ML_Bitcoin2026/reports/phase_1_diagnostics.json) e [phase_1_feature_corr.csv](file:///c:/Users/pedro/Documents/Codagem%20-%20Programação/ML_Bitcoin2026/reports/phase_1_feature_corr.csv).

---

## 2. Verificação das Datas de Split (exatas)

| Marco | Data | Observação |
|---|---|---|
| Primeira feature válida (pós burn-in `SMA_200`) | `2018-07-19` | `3.076` linhas com todas as 12 features válidas |
| Fim do treino inicial (`730` linhas inclusivas) | `2020-07-17` | Inclui bear de 2018 e crash COVID mar/2020 |
| Barreira `purge + embargo` (`h + 1 + embargo = 3`) | `2020-07-18` a `2020-07-19` | `last_train + 3 <= first_test` |
| Início OOS de pesquisa | `2020-07-20` | `2.162` dias até `2026-06-20` (~5,92 anos) |
| Fim da pesquisa | `2026-06-20` | Barreira para hold-out: `2026-06-21` e `2026-06-22` |
| Hold-out final (intocado) | `2026-06-23` a `2026-12-19` | `180` dias de calendário / `178` avaliados (`h=1`) |

---

## 3. Diagnóstico das Features: VIF e Sensibilidade de `rel_volume`

### 3.1 VIF (apenas informativo — nenhuma feature removida)

| Feature | VIF | Observação |
|---|---:|---|
| `dist_sma_21` | `13.510` | Colinearidade esperada com `ret_log_7d` (`r=0.841`), `ret_log_21d` (`r=0.873`) e `dist_sma_50` (`r=0.848`) |
| `dist_sma_50` | `8.893` | `r=0.898` com `ret_log_21d` |
| `ret_log_21d` | `8.419` | |
| `parkinson_7d` | `7.524` | `r=0.914` com `vol_7d` |
| `vol_7d` | `6.468` | |
| `ret_log_7d` | `4.867` | |
| `vol_21d` | `2.905` | |
| `dist_sma_200` | `2.514` | |
| `ret_log_3d` | `2.462` | |
| `ret_log_1d` | `1.530` | |
| `rel_volume` | `1.210` | Quase ortogonal |
| `taker_buy_ratio_7d` | `1.121` | Quase ortogonal |

### 3.2 Sensibilidade de `rel_volume` nas transições de taxa zero (2022–2023)

| Data | Volume (BTC) | `rel_volume` oficial (`ln(vol/mediana20)`) | Alternativa (`vol/SMA20`) |
|---|---:|---:|---:|
| `2022-07-08` (início promo 14:00 UTC) | `403.081,57` | `+1.583` | `4.136` |
| `2022-07-09` | `178.417,84` | `+0.768` | `1.785` |
| `2023-03-22` (volta taxa regular 00:00 UTC) | `224.113,41` | `-0.638` | `0.546` |
| `2023-03-23` | `128.649,61` | `-1.194` | `0.321` |

Estatísticas globais:
- `rel_volume` oficial: `std = 0.469`, `max |x| = 2.994` (`std` no período taxa zero: `0.400`).
- `volume / SMA_20`: `std = 0.496`, `max = 4.765` (`std` no período taxa zero: `0.429`).

A formulação log-mediana atenua claramente o pico extremo de `2022-07-08` frente à razão pela média.

---

## 4. Contexto Informativo (janela completa `2018-01-01`..`2026-12-19`, calendário nativo)

> *Nota:* Estes números são apenas sanidade dos dados baixados (não são resultados da estratégia nem do período OOS).

| Ativo | Obs | Fator | Retorno Total | CAGR | Vol Anual | Sharpe | Sortino | MDD | Calmar |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BTC/USDT (`close`) | 3.274 | 365 | +251,84% | +15,06% | 64,15% | 0,54 | 0,78 | -81,18% | 0,19 |
| S&P 500 (`^GSPC`, s/ div.) | 2.253 | 252 | +170,84% | +11,79% | 19,24% | 0,68 | 0,95 | -33,92% | 0,35 |
| Ibovespa USD (`^BVSP/USDBRL=X`, s/ div.) | 2.227 | 252 | +23,88% | +2,45% | 28,22% | 0,23 | 0,31 | -57,32% | 0,04 |

---

## 5. Resultados dos Testes da Fase 1

Comando: `.venv\Scripts\python.exe -m pytest tests/test_calendar.py tests/test_no_leakage.py -v`

| Teste | Prompt Ref | Resultado |
|---|---|---|
| `test_13_dynamic_timestamp_parser_ms_and_us` | #13 | **PASSED** |
| `test_14_benchmark_alignment_and_native_sortino` | #14 | **PASSED** |
| `test_15_no_silent_synthetic_fallback` | #15 | **PASSED** |
| `test_18_forming_candle_end_date_and_parquet_hash` | #18 | **PASSED** |
| `test_config_hash_excludes_n_trials_prior` | Sec 1.1 | **PASSED** |
| `test_01_feature_causal_invariance` | #1 | **PASSED** |
| `test_04_part1_train_only_clipper_isolation` | #4 (clipper) | **PASSED** |

**Total: 7 passed in 8.86s** (sem warnings em `src`).

---

## 6. Decisões, Desvios e Dúvidas para a Fase 2

- **Desvios:** Nenhum em relação à especificação `prompt_v2.3`.
- **Observação de implementação:** `scikit-learn==1.10.0` foi instalado com sucesso. Na Fase 2, confirmarei na documentação/comportamento da versão `1.10.0` a normalização da perda de `LogisticRegression(l1_ratio=0.0, alpha=...)` antes de implementar `make_logreg()`.
- **Nota sobre `run_phase1.py`:** O primeiro print de `first_oos_research_date` no script auxiliar de diagnóstico somou `+ 730 + 3` em vez de `+ 729 + 3` (off-by-1). Já corrigido em `reports/phase_1_diagnostics.json` para `2020-07-20` (`2.162` dias OOS, exatamente como no prompt). Na Fase 2, `walk_forward.py` aplicará `last_train = first_valid + min_train_days - 1` (730 linhas inclusivas).
- **Pergunta opcional (não bloqueante):** Qual nome prefere para o repositório **privado** do GitHub onde publicaremos o resultado final (ex.: `btc-quant-strategy-v23` ou `ML_Bitcoin2026`)?

---

## Próximo passo

**Pausa humana (Seção 11).** Aguardando sua aprovação explícita para iniciar a **Fase 2: Modelo e walk-forward** (`src/model.py`, `src/walk_forward.py`, comandos `--freeze`/`--holdout` em `main.py`, testes #2, #3, #4 completo, #6a e #17).
