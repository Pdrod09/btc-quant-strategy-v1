# Prompt v2.3: Pipeline Quantitativo BTC/USDT (Walk-Forward Purgado + Ensemble + Kelly Contínuo Corrigido)

Atue como um Engenheiro Quantitativo Sênior e Cientista de Dados especializado em séries temporais financeiras. Sua tarefa é criar um projeto completo em **Python**, limpo, modular e reproduzível, para pesquisar, treinar, validar e realizar o backtest de uma estratégia sistemática *Long-only* para **Bitcoin (`BTC/USDT`)**.

> **Escopo desta rodada:** Fases 1 a 3 (seção 11). A Fase 4 (paper trading com NautilusTrader) está no Apêndice e **não deve ser implementada agora**. O resultado desta rodada é um **pipeline de pesquisa e backtest**, não um robô operando.

## Princípios inegociáveis

1. **Prevenção de vazamento de dados (*data leakage*) e de *overfitting* vem antes de qualquer métrica de retorno.**
2. **"Não há edge" é um resultado válido.** Este projeto é um experimento, não uma busca por um backtest bonito. Se o modelo não superar as baselines simples, o relatório final deve dizer isso claramente. Nunca ajuste hiperparâmetros, features ou regras para melhorar o resultado fora da amostra.
3. **A configuração oficial é fixada *a priori* e congelada.** Todos os valores oficiais estão na tabela da seção 1.1. A análise de sensibilidade (seção 8.2, item 5) é **exclusivamente diagnóstica**: nenhum resultado dela pode alterar a configuração oficial. Se qualquer valor oficial for alterado depois de ver resultados, isso constitui uma **nova rodada de pesquisa**: registre em `trials_log.csv`, e, caso o hold-out já tenha sido executado, declare que ele deixou de ser virgem.
4. **Trabalhe em fases com pausas humanas** (seção 11). Não avance para a fase seguinte sem (a) os testes da fase atual passando **e** (b) aprovação explícita do usuário.
5. **Não invente valores.** Se algum parâmetro necessário não estiver definido neste documento, **pare e pergunte ao usuário** em vez de escolher silenciosamente.

---

## 1. Visão Geral e Premissas

- **Ativo:** `BTC/USDT` (spot, Binance).
- **Horizonte de decisão:** diário (`1d`), com sinal calculado no fechamento de `t` (`00:00 UTC` de `t+1`) e execução no preço de **abertura de `t+1`** (com teste de sensibilidade de atraso/preço de execução — ver seções 6.3 e 8.2, pois `00:00 UTC` concentra ruído de *rollover* e *funding*).
- **Exposição:** apenas comprado (*long-only*), com alocação de `0%` a `100%` em BTC e o restante em caixa (`USDT`).
- **Janela de dados e nota de OOS:** de `start_date` (`2018-01-01`) até **`end_date` fixo** (`2026-12-19`). Com o *burn-in* de `SMA_200` (primeira feature válida em `2018-07-19`), `min_train_days = 730` e barreira `h + 1 + embargo = 3`:
  - **Treino inicial:** inclui o bear de 2018 e o crash COVID de março/2020.
  - **Período OOS de pesquisa:** `2020-07-20` a `2026-06-20` (2.162 dias ≈ 5,92 anos, ~72 janelas mensais), cobrindo o bull de 2021, o período de **taxa zero (`2022-07-08` a `2023-03-21`)** e regimes subsequentes.
  - **Hold-out final:** `2026-06-23` a `2026-12-19` (`holdout_days = 180` linhas, pulando os 2 dias de barreira `2026-06-21` e `2026-06-22`). Como $y^{\text{raw}}_{t,1}$ exige $P^{\text{open}}_{t+2}$, as **últimas `h + 1 = 2` linhas** (`2026-12-18` e `2026-12-19`) ficam sem alvo realizável dentro do Parquet — logo, o hold-out tem **180 dias de calendário / 178 dias avaliados** (documentar explicitamente no relatório).
- **Custos de transação (configuráveis):**
  - Taxa: `0.10%` por lado (taxa regular spot Binance; opcionalmente testar `0.075%` pagando em BNB como sensibilidade).
  - *Slippage*: `0.05%` por lado.
  - Atrito total: `c = 0.0015` (`0.15%`) por lado, cobrado **apenas sobre o volume efetivamente negociado**. Documentar explicitamente a convenção contábil de taxa (lembrando que, na operação real em Binance Spot sem BNB, a taxa de compra é descontada do próprio BTC recebido).
- **Rendimento do caixa (configurável):** `cash_apy` (padrão `0.0` para USDT parado). A **mesma taxa** deve ser usada como taxa livre de risco no Sharpe/Sortino **e** descontada no numerador do Kelly contínuo, usando sempre **capitalização composta** $(1 + \text{cash\_apy})^{d/365} - 1$. Rode o relatório final também com `cash_apy = 0.04` como teste de estresse (seção 8.2).
- **Configuração centralizada:** toda a configuração fica em um único `config.py` (ou `config.yaml`), sem constantes espalhadas no código. Calcule um `config_hash` (SHA-256 do conteúdo serializado de forma determinística) e grave-o em todo log e relatório.
  - **Exclusão obrigatória do `config_hash`:** o campo `n_trials_prior` **não** entra no cálculo do `config_hash` (ele é um metadado de auditoria de pesquisa fornecido pelo usuário antes da Fase 3b e não altera o código nem os resultados do backtest).

### 1.1 Configuração oficial (valores *a priori*, congelados)

Estes são os valores da execução oficial. Nada aqui é para ser otimizado.

| Parâmetro | Valor oficial | Observação |
|---|---|---|
| `start_date` | `"2018-01-01"` | |
| `end_date` | `"2026-12-19"` | Último candle diário fechado na data de elaboração (2026-12-20). Só muda se o usuário mandar. |
| `holdout_days` | `180` | Últimas 180 linhas dentro de `[start_date, end_date]` (178 avaliadas com `h=1`). |
| `min_train_days` | `730` | |
| `test_step_days` | `30` | Retreino mensal. |
| `horizon` (`h`) | `1` | |
| `embargo` | `h` | |
| `fee_per_side` / `slippage_per_side` | `0.0010` / `0.0005` | |
| `cash_apy` | `0.0` | Estresse: `0.04`. |
| `exec_price_mode` | `"open"` | |
| `target_transform` | `"none"` | |
| `clip_method` | `"percentile"` (`p1`/`p99`) | Alternativa: `±5` MADs (`1.4826 * MAD`). |
| `ridge_alpha` | `100.0` | **Fixo, sem busca.** Features padronizadas. |
| `huber` (alternativa) | `epsilon=1.35`, `alpha=1e-4`, `max_iter=1000` | Só como alternativa configurável. |
| `xgb_params` | `max_depth=2`, `min_child_weight=15`, `learning_rate=0.03`, `n_estimators=100`, `subsample=0.75`, `colsample_bytree=0.75`, `random_state=42`, `n_jobs=1`, `tree_method="hist"` | `n_jobs=1` para determinismo. |
| `ensemble_weights` | `0.5` / `0.5` | |
| `mu_shrinkage` (`s`) | `0.5` | Alvo do encolhimento: `shrink_target="train_mean"` (média de `y_raw` no treino). Alternativa de sensibilidade: `"zero"`. |
| `kelly_fraction` (`k`) | `0.25` | |
| `w_max` | `1.0` | |
| `c_zscore` (Opção 1b) | `10 / sqrt(h)` | Para `h=1`, um z-score de `0,05` mapeia para `w = 0,5`. Só comparativa. |
| `allocation_rule` | `"kelly_cont"` (Opção 1) | |
| `ema_span` | `3` | |
| `min_trade_threshold` | `0.05` | |
| `ewma_lambda` | `0.94` | Variância `zero-mean` (RiskMetrics: $r_t^2$). |
| `p0_pct` / `p1_pct` (Modo B) | `50` / `90` | Calculados sobre probabilidades *out-of-fold* / calibração. |
| `sigma_alvo_anual` | `0.40` | |
| `overlap_mode` | `"tranches"` quando `h > 1` | Com *netting* interno antes de cobrar taxas. |
| `bootstrap` | *stationary*, bloco médio `20`, `n_boot = 2000` | |
| `null_shifts` | `500`, deslocamento mínimo `30` dias | |
| `oracle_seeds` | `20` | Teste 6 (seção 9). Parâmetros reduzidos: `n_estimators=30`, `test_step_days=90`. |
| `random_state` | `42` | |
| `use_exog` | `False` | |
| `allow_synthetic` | `False` | Sem *fallback* silencioso. |
| `sensitivity_mode` | `"ofat"` | *One-factor-at-a-time* (seção 8.2, item 5). |
| `sensitivity_horizons` | `[1, 3, 7]` | Testados apenas via `overlap_mode="tranches"`. |
| `n_trials_prior` | `0` | **Fora do `config_hash`.** O usuário informará antes da Fase 3b. Se não informar, use `0` e registre no relatório: "DSR assume nenhuma pesquisa prévia". |

---

## 2. Fonte e Coleta de Dados (`src/data_loader.py`)

1. Baixe OHLCV diário de `BTC/USDT` do repositório público `https://data.binance.vision` ou da API REST pública (`klines`). Salve em **Parquet** (`data/btc_usdt_1d.parquet`) para evitar downloads repetidos.
   - **Mês corrente parcial em `data.binance.vision`:** os `.zip` mensais só existem para meses fechados (`2018-01` a `2026-11`). Para o mês parcial (`2026-12-01` a `2026-12-19`), use os `.zip` diários em `data.binance.vision` ou paginação via API REST (`klines`, limite de 1000 candles por requisição). Lembre-se que os CSVs dentro dos `.zip` da Binance vêm **sem cabeçalho**.
   - **Parser dinâmico de timestamps (`ms` vs. `µs`):** a partir de `2025-01-01`, os arquivos públicos *spot* em `data.binance.vision` passaram a usar **microssegundos (16 dígitos)**, enquanto `2017–2024` usam **milissegundos (13 dígitos)**. Converta dinamicamente por magnitude do inteiro (`ts < 1e14` → `unit="ms"`; `ts >= 1e14` → `unit="us"`), padronizando tudo para `datetime64[ns, UTC]`.
   - **Integridade dos arquivos:** ao usar `data.binance.vision`, valide o SHA-256 de cada `.zip` contra o arquivo `.CHECKSUM` correspondente.
   - **Colunas completas dos `klines`:** preserve também `quote_asset_volume`, `number_of_trades`, `taker_buy_base_asset_volume` e `taker_buy_quote_asset_volume` (para features de agressão/fluxo na seção 3).
   - **Candle em formação (obrigatório):** descarte qualquer barra cujo `close_time` seja posterior ao instante atual (UTC) e qualquer barra com `open_time` posterior a `end_date`. Se `end_date` for posterior ao último candle fechado, **falhe com exceção explícita**.
   - **Congelamento dos dados:** grave `data/btc_usdt_1d.meta.json` com `sha256` do Parquet, `end_date`, número de linhas, primeira e última data e versão do loader. Em re-execuções, **reutilize o Parquet existente** e confira o `sha256`; só rebaixe dados se o usuário alterar `end_date` explicitamente (isso inicia uma nova pesquisa com hold-out novo).
   - **Flag de quebra estrutural de volume:** crie a coluna informativa booleana `is_zero_fee_regime` para o intervalo **`2022-07-08` a `2023-03-21` (inclusive)**. A promoção começou às `14:00 UTC` de 2022-07-08, então o primeiro dia é parcial; o candle de `2023-03-22` já é de taxa regular (a taxa voltou às `00:00 UTC`). Nas transições, o volume de `BTC/USDT` teve picos e quedas artificiais severas (queda da ordem de 90% após o fim da promoção). Essa flag serve apenas para diagnóstico/relatório e validação de features de volume (não entra como feature preditiva).
2. Baixe benchmarks via `yfinance` (`auto_adjust=True`): **S&P 500 (`^GSPC`)**, **Ibovespa (`^BVSP`)** e **`USDBRL=X`**. Registre no log a versão exata do `yfinance` usada.
   - **Compatibilidade com `MultiIndex`:** versões recentes do `yfinance` podem retornar DataFrames com colunas `MultiIndex`; achate/normalise explicitamente para colunas simples antes de manipular.
   - **Política de falha:** se o download de um benchmark falhar, emita `WARNING`, marque o benchmark como indisponível no relatório e **continue**. (A falha do BTC, ao contrário, é sempre fatal.)
   - **Aviso sobre dividendos:** registre no relatório que `^GSPC` e `^BVSP` são **índices de preço (sem dividendos)**, o que subestima o retorno total das bolsas em janelas longas (8+ anos) frente ao BTC. Opcionalmente permita configurar tickers *total return* (ex.: `^SP500TR`) caso disponíveis.
   - **Conversão `^BVSP / USDBRL=X`:** normalize os índices de ambos os ativos explicitamente para UTC (sem misturar séries *timezone-naive* e *aware*), trate feriados não coincidentes entre a B3 e o feed FX (ex.: *forward-fill* apenas de `USDBRL=X` nos pregões da B3, registrando em log quantas datas foram preenchidas).
3. Valide e trate os dados do BTC: duplicatas, ordenação cronológica estrita, timestamps em UTC, dias ausentes e valores não positivos. **Nunca preencha dados do BTC com *forward-fill* silencioso.** Se houver lacuna, registre em log e falhe de forma explícita.
4. **Alinhamento de calendários (obrigatório):** BTC negocia 365 dias por ano; S&P 500 e Ibovespa, cerca de 252.
   - **Métricas sempre no calendário nativo:** calcule CAGR, volatilidade, Sharpe, **Sortino**, MDD e Calmar de cada benchmark tradicional em seu **próprio calendário nativo (~252 pregões/ano)**, com anualização `252` e taxa livre de risco `(1 + cash_apy)**(1/252) - 1`. Não aplique *forward-fill* com retorno zero em fins de semana/feriados para calcular métricas (isso penaliza injustamente o Sortino quando `cash_apy > 0`, pois cada sábado/domingo vira retorno excedente negativo).
   - **Plotagem comparativa:** faça o *forward-fill* dos benchmarks ao calendário diário de 365 dias do BTC **exclusivamente para alinhamento visual nos gráficos**.
5. **Sem fallback silencioso para dados sintéticos:** se o download falhar por falta de rede ou erro de API, **lance exceção explícita**. Dados sintéticos (passeio aleatório com volatilidade realista) só podem ser gerados quando o usuário ativar explicitamente `--allow-synthetic` (ou `allow_synthetic=True` no config), e todos os relatórios/gráficos gerados nesse modo devem exibir o aviso `SYNTHETIC DATA`. **`--allow-synthetic` é estritamente proibido em conjunto com `--holdout`.**

---

## 3. Engenharia de Atributos Estacionários (`src/features.py`)

O conjunto é **fechado em exatamente 12 variáveis estacionárias**. Não adicione, remova ou troque variáveis sem aprovação do usuário. Todas as features no dia `t` usam **apenas informação disponível até o fechamento de `t` (`00:00 UTC` de `t+1`)**.

| # | Feature | Definição |
|---|---|---|
| 1 | `ret_log_1d` | Retorno logarítmico de 1 dia (`ln(close_t / close_{t-1})`) |
| 2 | `ret_log_3d` | Retorno logarítmico de 3 dias |
| 3 | `ret_log_7d` | Retorno logarítmico de 7 dias |
| 4 | `ret_log_21d` | Retorno logarítmico de 21 dias |
| 5 | `vol_7d` | Desvio-padrão móvel de 7 dias (`ddof=1`) dos retornos log diários |
| 6 | `vol_21d` | Desvio-padrão móvel de 21 dias (`ddof=1`) dos retornos log diários |
| 7 | `parkinson_7d` | Estimador de Parkinson (H/L): $\sqrt{\text{mean}_7\left[\frac{1}{4\ln 2}\ln(H/L)^2\right]}$ |
| 8 | `dist_sma_21` | `close / SMA_21 − 1` |
| 9 | `dist_sma_50` | `close / SMA_50 − 1` |
| 10 | `dist_sma_200` | `close / SMA_200 − 1` |
| 11 | `rel_volume` | `ln(volume / mediana_móvel_20d(volume))` (versão robusta aos saltos de 2022–2023) |
| 12 | `taker_buy_ratio_7d` | Média móvel de 7 dias de `taker_buy_base_asset_volume / volume` |

- Reporte a matriz de correlação e o **VIF** das 12 features (monitorar colinearidade entre retornos e distâncias às SMAs). O VIF é apenas informativo: **não remova features com base nele**.
- Inclua uma checagem de sensibilidade de `rel_volume` aos saltos de 2022–2023 (comparando com a versão `volume / SMA_volume_20`), sem trocar a feature oficial.
- **Clipping causal de outliers nas features:** implemente um transformador `TrainOnlyClipper` ajustado **estritamente na janela de treino** (percentis `p1`/`p99`, ou `±5 × 1.4826 × MAD` conforme `clip_method`, com salvaguarda caso `MAD == 0` para não travar em constante) antes do `StandardScaler`, para impedir que choques extremos (ex.: março/2020) distorçam a regressão linear.

**Features exógenas opcionais (módulo separado, desligadas por padrão, `use_exog=False`):**
- *Funding rate* de perpétuos (`BTCUSDT`): API pública `GET /fapi/v1/fundingRate` (histórico amplo disponível; agregar estritamente liquidações ocorridas até o fechamento de `t`).
- *Open interest* de perpétuos (`BTCUSDT`): **não dependa de `GET /futures/data/openInterestHist` para backtest longo**, pois esse endpoint REST retorna **apenas os últimos 30 dias**. Para histórico completo desde o início do contrato, baixe os arquivos diários `metrics` em `data.binance.vision` (verifique os termos de licença/uso dos dados) e valide cobertura de datas.
- `VIX` e `DXY` via `yfinance`: normalize explicitamente timestamps para UTC **considerando o horário real de fechamento de cada mercado** (nunca assuma `00:00 UTC` de um índice *timezone-naive*). Defase para garantir que apenas dados estritamente disponíveis antes do fechamento de `t` entrem na linha `t`.
- Rodar com exógenas conta como uma tentativa adicional: registre todas as execuções em `reports/trials_log.csv` (ver 8.2) e reporte a diferença com e sem exógenas.

**Alvo (*target*), configurável por `horizon` (padrão `h = 1`):**
- **Convenção de índices (documentar na docstring):**
  - Linha `t`: features conhecidas no fechamento de `t`.
  - Entrada: abertura de `t+1` ($P^{\text{open}}_{t+1}$).
  - Saída: abertura de `t+1+h` ($P^{\text{open}}_{t+1+h}$).
- **Retorno logarítmico bruto (obrigatório para TODA avaliação OOS):**
  $$y^{\text{raw}}_{t,h} = \ln\left(\frac{P^{\text{open}}_{t+1+h}}{P^{\text{open}}_{t+1}}\right)$$
- **Alvo de treino (Modo A — regressão):**
  - **Nunca** winsorize o alvo de teste/avaliação.
  - `target_transform = "none" | "winsorize"` (oficial: `"none"`). Se `"winsorize"`, use os percentis 1% e 99% **calculados apenas no treino**. Como a winsorização de séries assimétricas (como BTC) distorce $E[y_t]$ que alimenta o Kelly, registre em log o viés de média induzido (`mean(y_train_proc) - mean(y_raw_train)`).
- **Alvo secundário (Modo B — classificação):** `1` se `y_raw > 0`, senão `0`. **Sem desconto de custos no rótulo** (custos dependem do giro da carteira e são aplicados exclusivamente no backtest).
- **Autocorrelação de alvos multi-dia (`h > 1`):** documente que `y_{t,h}` possui sobreposição (`MA(h-1)`). Quando `h > 1`, aplique (ou permita ativar) ponderação de amostras por unicidade (ex.: peso `1/h` ou amostragem espaçada) e ajuste os erros-padrão das métricas preditivas OOS (Newey-West / blocos).

---

## 4. Modelos (`src/model.py`)

Dois modos selecionáveis por configuração. O **modo A (regressão)** é o padrão e o **modo B (classificação)** serve de comparação. Todos os hiperparâmetros vêm da tabela 1.1; **não faça busca de hiperparâmetros** (nem grid, nem CV interno para escolher `alpha`).

### Modo A: Regressão do retorno logarítmico esperado ($y_{t,h}$)
1. **Âncora linear:** `Pipeline([("clipper", TrainOnlyClipper()), ("scaler", StandardScaler()), ("model", Ridge(alpha=ridge_alpha))])` com `ridge_alpha = 100.0`. Permitir alternativa `HuberRegressor(epsilon=1.35, alpha=1e-4, max_iter=1000)` para robustez a caudas sem distorcer `y` por winsorização. Todos os passos são ajustados **estritamente dentro de cada janela de treino purgada**.
2. **Não-linear regularizado:** `XGBRegressor` com os parâmetros de `xgb_params` (tabela 1.1). Permitir `objective="reg:pseudohubererror"` como alternativa robusta opcional (**nota:** o `huber_slope` padrão `1.0` equivale quase a MSE para retornos diários de ~3%; caso seja ativado, escale `huber_slope` para a ordem de $\sigma$, ~`0.03–0.05`).
3. **Ensemble:** $\hat{\mu}_{\log,h,t} = 0.5 \cdot \hat{\mu}_{\text{ridge}} + 0.5 \cdot \hat{\mu}_{\text{xgb}}$.
4. ***Shrinkage* de previsão (anti-*bang-bang*)**, aplicado antes da regra de Kelly:
   $$\hat{\mu}^{\text{shrunk}}_{\log,h,t} = m_{\text{treino}} + s \cdot \left(\hat{\mu}_{\log,h,t} - m_{\text{treino}}\right)$$
   - $\hat{\mu}_{\log,h,t}$: previsão do ensemble para o retorno log em `h` dias.
   - $m_{\text{treino}}$: média de $y^{\text{raw}}$ na janela de treino purgada (com `shrink_target="zero"`, use $m_{\text{treino}} = 0$).
   - $s$: `mu_shrinkage`, em `(0, 1]`. **Oficial: `0.5`.** Valores `0.25` e `1.0` apenas na sensibilidade.
5. **Variância EWMA escalada ao horizonte:** calcule $\hat{\sigma}^2_{1d,t}$ via variância EWMA **`zero-mean` (padrão RiskMetrics)** dos retornos log diários ($r_t^2$) com `lambda = 0.94`, **usando apenas dados até o fechamento de `t`**. Escale para o horizonte `h`:
   $$\hat{\sigma}^2_{h,t} = h \cdot \hat{\sigma}^2_{1d,t}$$
   (documente explicitamente a aproximação linear da variância em `h`).

### Modo B: Classificação probabilística
- **Âncora linear:** use uma única função `make_logreg()` em `model.py`, definindo `max_iter=1000` para evitar `ConvergenceWarning`. Verifique no ambiente a versão instalada do `scikit-learn` (o projeto fixa a linha `1.10` no `requirements.txt` se disponível):
  - `scikit-learn >= 1.10` (**oficial**): confirme na documentação da versão instalada a **normalização do termo de perda** (soma vs. média). Se for soma, `LogisticRegression(l1_ratio=0.0, alpha=2.0, max_iter=1000)` equivale a `C=0.5`. Se for média, ajuste `alpha` proporcionalmente a `1/(n*C)` ou use a assinatura suportada sem depreciação.
  - Contingência, só se o ambiente impedir a 1.10: em `1.8–1.9`, `LogisticRegression(l1_ratio=0.0, C=0.5, max_iter=1000)`; em `< 1.8`, `LogisticRegression(penalty="l2", C=0.5, max_iter=1000)`.
  - Nenhuma versão pode emitir `DeprecationWarning` nem falhar em runtime.
- **Não-linear:** `XGBClassifier` com os mesmos hiperparâmetros conservadores.
- **Calibração estritamente temporal (proibido CV embaralhado/estratificado):**
  - **Nunca** chame `CalibratedClassifierCV(method="sigmoid")` sem especificar o argumento `cv` temporal, pois o padrão estratificado embaralha passado e futuro dentro da janela de treino.
  - Envolva **sempre o `Pipeline` completo** (`clipper + scaler + model`) dentro do `CalibratedClassifierCV`, evitando vazamento interno nos folds de calibração.
  - Se a janela de treino tiver `< 1.000` observações, pule a calibração e registre em log.
  - Se tiver `>= 1.000` observações, use **obrigatoriamente** uma das duas opções:
    1. `PurgedTimeSeriesSplit(n_splits=3, purge=h+1, embargo=embargo)` passado a `cv=...` (classe a ser implementada em `walk_forward.py`); ou
    2. Um bloco final dedicado de calibração dentro da janela de treino (após `purge + embargo`), acoplando o modelo já treinado via `sklearn.frozen.FrozenEstimator` (substituto oficial de `cv="prefit"` desde o `scikit-learn 1.6`).
- **Percentis `p0` e `p1` sem vazamento/overfit:** calcule `p0` (p50) e `p1` (p90) a partir das probabilidades ***out-of-fold*** (ou do bloco de calibração), nunca das previsões *in-sample* do XGBoost no treino.
- **Ensemble:** $p_{\text{ensemble}} = 0.5 \cdot p_{\text{logreg}} + 0.5 \cdot p_{\text{xgb}}$.

### Métricas de qualidade preditiva OOS (sempre contra `y_raw`, nunca winsorizado)
- **Modo A:** **IC de Spearman**, **MSE/MAE** contra a baseline constante `mu = média do treino`, **R² OOS** (Campbell-Thompson) e acurácia direcional. Para `h > 1`, reporte erros-padrão ajustados para autocorrelação (Newey-West / blocos).
- **Modo B:** **Log-Loss**, **Brier Score** e **AUC**, comparados à baseline constante (taxa-base do treino).
- Reporte cada modelo isolado e o ensemble, mostrando claramente se o XGBoost acrescenta valor à âncora linear.

---

## 5. Validação: Walk-Forward Expansivo com *Purging* e *Embargo* (`src/walk_forward.py`)

**Proibido** `train_test_split` aleatório ou embaralhar dados.

1. **Hold-out final intocado (com barreira de *purging* + *embargo*):**
   - Reserve as **últimas `holdout_days = 180` linhas** dentro de `[start_date, end_date]`.
   - Imponha **exatamente a mesma barreira `h + 1 + embargo` dias** entre o último índice permitido no período de pesquisa e o primeiro índice do hold-out (`last_research + h + 1 + embargo <= first_holdout`), impedindo que os alvos do último bloco de pesquisa invadam o hold-out. Os dias dessa barreira ficam **fora** tanto das métricas de pesquisa quanto das do hold-out.
   - O hold-out **não** entra em nenhuma etapa de pesquisa, ajuste de parâmetros ou sensibilidade, e é executado **uma única vez**.
   - **Como as previsões do hold-out são geradas (modo `continue_wf`, oficial):** o primeiro bloco mensal do hold-out inicia **exatamente em `first_holdout`**. O walk-forward expansivo **continua** através do hold-out com a mesma regra de retreino mensal (`test_step_days = 30`), usando em cada bloco apenas rótulos que satisfaçam `purge + embargo` em relação ao início daquele bloco. A curva de capital do hold-out **reinicia em `100` totalmente em caixa** em `first_holdout`, com a **EMA de alocação iniciando a frio**, separada da curva de pesquisa.
   - **Tratamento das últimas `h + 1` linhas do hold-out:** sem $P^{\text{open}}_{t+1+h}$ no Parquet, elas não possuem `y_raw` realizável (178 dias avaliados para `h=1`). Não dispare `assert` de `NaN` sobre essas linhas terminais: exclua-as do cálculo de métricas preditivas/Sharpe ou faça marcação a mercado explícita do último fechamento disponível, documentando no relatório.
   - **Trava de execução única (obrigatória):** implemente em `main.py` dois comandos separados:
     - `python main.py --freeze`: grava `reports/config_frozen.json` com o `config_hash`, o `sha256` do Parquet e (se houver repositório git) o *commit hash*;
     - `python main.py --holdout`: **recusa-se a rodar** se (a) `--allow-synthetic` estiver ativo, (b) `config_frozen.json` não existir, (c) o `config_hash` atual diferir do congelado, (d) o `sha256` dos dados diferir, ou (e) `reports/holdout_executed.lock` já existir. Ao concluir, cria o arquivo `.lock` e grava o resultado em `reports/holdout_result.json`. Se algo for alterado depois, declare explicitamente que o hold-out deixou de ser virgem.
   - **O hold-out nunca entra no `trials_log.csv` nem no cálculo do DSR.**
   - **Nota obrigatória de poder estatístico:** com `T ≈ 0,5` ano, sob normalidade/assimetria zero, o erro-padrão é $SE(\widehat{SR}) \approx \sqrt{1 / 0{,}5} \approx 1{,}41$ (IC 95% de $\approx \pm 2{,}8$ pontos de Sharpe). Portanto, trate e interprete o hold-out no relatório como **teste de sanidade final (*smoke test*) contra falhas catastróficas**, e **não** como prova isolada de edge ou de overfitting.
2. **Treino inicial mínimo:** `730` dias. **Passo de teste OOS:** `30` dias (re-treino mensal). Ambos configuráveis.
3. **Purging:** remova do treino as últimas `h + 1` observações antes do início do teste (`last_train + h + 1 <= first_test`).
4. **Embargo:** intervalo adicional configurável (padrão `embargo = h`), impondo `last_train + h + 1 + embargo <= first_test`.
5. A cada iteração: ajuste clipper de features, tratamento do alvo, scaler, modelos, parâmetros de `p0`/`p1` (se Modo B) e calibração temporal **apenas** nos dados de treino purgados. Gere previsões para os próximos 30 dias. Expanda em +30 dias e repita.
6. O backtest oficial de pesquisa é construído **exclusivamente** pela concatenação das previsões OOS do período de pesquisa.
7. *(Opcional, só após backtest aprovado e a pedido do usuário)* `train_final_production_model()` treina com todos os dados que possuem rótulo conhecido (descartando as últimas `h + 1` linhas sem alvo completo) e salva em `models/final_ensemble.joblib` junto com metadados (versões de `sklearn`/bibliotecas, lista exata e ordem das features, parâmetros de clipper/config).

---

## 6. Alocação e Backtest (`src/backtest.py`)

### 6.1 Regra de alocação (Kelly contínuo corrigido)

O Kelly binário com `b = 1` (`f* = 2p − 1`, multiplicado por `0.25`) limita a alocação a **25%** mesmo com certeza absoluta. **Não use essa regra como padrão.** Implemente as seguintes opções configuráveis:

**Opção 1 (padrão): Kelly contínuo fracionário corrigido (Modo A)**
Converta a previsão de retorno logarítmico (já com *shrinkage*) no horizonte `h` para retorno aritmético esperado (correção de Itô $+\frac{1}{2}\hat{\sigma}^2_{h,t}$), subtraia a taxa livre de risco no **mesmo horizonte** e divida pela variância escalada ao **mesmo horizonte**:

$$\hat{\mu}_{\text{arith},h,t} = \hat{\mu}^{\text{shrunk}}_{\log,h,t} + \frac{1}{2}\hat{\sigma}^2_{h,t}$$

$$r_{f,h} = (1 + \text{cash\_apy})^{h/365} - 1$$

$$w^*_t = \text{clip}\left(k \cdot \frac{\hat{\mu}_{\text{arith},h,t} - r_{f,h}}{\hat{\sigma}^2_{h,t}},\; 0,\; w_{\max}\right)$$

- $w^*_t$: alocação-alvo em BTC (fração do patrimônio) decidida no fechamento de `t`.
- $\hat{\mu}^{\text{shrunk}}_{\log,h,t}$: retorno log esperado em `h` dias, após *shrinkage* (seção 4).
- $\hat{\mu}_{\text{arith},h,t}$: retorno aritmético esperado em `h` dias.
- $\hat{\sigma}^2_{h,t}$: variância EWMA `zero-mean` escalada a `h` dias ($h \cdot \hat{\sigma}^2_{1d,t}$).
- $r_{f,h}$: retorno livre de risco composto do caixa em `h` dias.
- $k$: fração de Kelly (oficial `0.25`; sensibilidade `0.1` e `0.5`).
- $w_{\max}$: alocação máxima (oficial `1.0`).
- $\text{clip}(x, a, b)$: limita `x` ao intervalo `[a, b]`.

*Nota anti-bang-bang:* como $\hat{\sigma}^2$ é muito pequeno em `h=1`, ruído em $\hat{\mu}$ facilmente satura o peso em `0%` ou `100%`. Por isso `mu_shrinkage` e a suavização EMA fazem parte da configuração oficial. Implemente também a **Opção 1b (comparativa)**, de escala mais suave por z-score:

$$w^*_t = \text{clip}\left(c \cdot \frac{\hat{\mu}_{\text{arith},h,t} - r_{f,h}}{\hat{\sigma}_{h,t}},\; 0,\; w_{\max}\right)$$

- $c$: `c_zscore = 10 / sqrt(h)` (tabela 1.1).
- $\hat{\sigma}_{h,t}$: raiz de $\hat{\sigma}^2_{h,t}$.

**Opção 2: mapeamento linear de probabilidade (Modo B)**
$$w^*_t = \text{clip}\left(\frac{p_t - p_0}{p_1 - p_0},\; 0,\; 1\right)$$
- $p_t$: probabilidade do ensemble de que $y^{\text{raw}} > 0$.
- $p_0$, $p_1$: percentis 50 e 90 das probabilidades *out-of-fold*/calibração **do treino** (nunca do teste), com salvaguarda se `p1 <= p0`.

**Opção 3 (referência): Kelly binário clássico** `f* = max(0, p − (1−p)/b)` com fração `k`, **apenas para demonstrar o teto de 25%**.

**Suavização:** aplique EMA causal (`span = 3`, sensibilidade `3, 5, 7`) à alocação-alvo para conter giro desnecessário.

### 6.2 Verificação de sanidade da alocação (obrigatória)
Antes de reportar qualquer métrica de desempenho, imprima e salve:
- Distribuição da alocação-alvo (média, mediana, p5, p25, p75, p95, máximo) e exposição média realizada.
- Percentual de dias saturados nos extremos (`w_alvo == 0` e `w_alvo == w_max`), para diagnosticar comportamento *bang-bang*.
- Emita **WARNING** explícito se: exposição média `< 10%`, `p95 < 30%`, **ou** se `> 80%` dos dias estiverem travados em `0%` ou `100%` (indicativo de subdimensionamento ou saturação por ruído). **O WARNING não autoriza mudar a configuração oficial:** reporte-o e siga (ver princípio 3).

### 6.3 Execução realista, contabilidade em saldo real e sinais sobrepostos
- **Contabilidade em unidades/saldo reais (`qty_btc`, `cash_usdt`):** **obrigatório** rastrear o saldo real dia a dia para capturar o *drift* de peso causado pela variação de preço do BTC. Antes de checar a trava de rebalanceamento no preço de execução $P_{\text{exec}}$:
  $$\text{equity} = \text{cash\_usdt} + \text{qty\_btc} \cdot P_{\text{exec}}, \qquad w_{\text{atual}} = \frac{\text{qty\_btc} \cdot P_{\text{exec}}}{\text{equity}}$$
  - Só rebalanceie se $|w_{\text{alvo}} - w_{\text{atual}}| \ge \text{min\_trade\_threshold}$ (oficial `0.05`).
- **Timing:** sinal decidido no fechamento de `t`, executado no `open[t+1]`, capturando retorno de `open[t+1]` a `open[t+2]`. Nunca use a alocação de `t` para capturar o retorno de `t`. Inclua `exec_price_mode` (`"open"` oficial; `"close_t+1"` impõe ~24h de atraso ao sinal e `"mid_hl_t+1"` serve apenas como *proxy* não negociável de TWAP/VWAP para teste de estresse ao ruído de `00:00 UTC`).
- **Custos e trava algébrica contra caixa negativo:** `c = 0.0015` por lado sobre o volume financeiro negociado. Ao comprar BTC (especialmente quando `w_alvo = 1.0`), imponha explicitamente:
  $$\text{notional\_compra} \le \frac{\text{cash\_usdt}}{1 + c}$$
  para que o desconto da taxa nunca gere `cash_usdt < 0`.
- **Sinais sobrepostos quando `h > 1` (`overlap_mode` configurável):**
  - `"tranches"` (padrão quando `h > 1`): divida o capital em `h` subcarteiras (*tranches* escalonadas de `1/h`), cada uma reavaliando seu alvo apenas a cada `h` dias, evitando giro diário incompatível com o horizonte `h`. Faça ***netting* interno** das ordens das tranches antes de cobrar taxas de execução no mercado.
  - `"daily_override"` (opcional para diagnóstico): o sinal diário mais recente substitui o alvo todos os dias.
- **Caixa:** rende com capitalização composta diária `(1 + cash_apy)**(1/365) - 1` sobre o `cash_usdt` real.

---

## 7. Baselines Obrigatórias (`src/baselines.py`)

O ensemble de ML só se justifica se vencer regras simples, **com os mesmos custos, calendário cripto (365), contabilidade em saldo real e trava de rebalanceamento**:

1. **Buy & Hold BTC** (benchmark principal).
2. **Trend-following:** comprado (100%) se `close > SMA_200`, senão caixa.
3. **Vol targeting puro (sem ML):** $w = \text{clip}(\sigma_{\text{alvo,anual}} / \hat{\sigma}_{\text{anual}}, 0, 1)$, utilizando a **mesma** $\hat{\sigma}_{1d}$ EWMA `zero-mean` da seção 4 e anualização $\hat{\sigma}_{\text{anual}} = \hat{\sigma}_{1d} \cdot \sqrt{365}$ (`sigma_alvo_anual = 0.40`).
4. **Trend + vol targeting:** combinação de 2 e 3.
5. **Modelo linear sozinho** (Ridge/Huber ou Logística), para medir o que o XGBoost e o ensemble acrescentam.
6. **Distribuição nula via *circular block shift* (`null_shifts = 500`, mínimo aceitável 200):** aplique deslocamentos circulares aleatórios no tempo (deslocamento mínimo `30` dias) à própria série de pesos-alvo `w_t` da estratégia, **reexecutando o backtest completo** (com a mesma contabilidade, trava e custos) para cada deslocamento. Isso preserva **exatamente** a distribuição marginal, suavidade e exposição média dos pesos-alvo.
7. **Exposição constante equivalente:** alocação fixa em BTC igual à exposição média realizada da estratégia (rebalanceada pela trava), para separar *market timing* de captura passiva da deriva (*drift*) positiva do BTC.

Além disso, inclua S&P 500 (`^GSPC`) e Ibovespa em USD (`^BVSP / USDBRL=X`) como contexto (quando disponíveis), com métricas calculadas no **calendário nativo (252)**.

---

## 8. Métricas, Inferência Estatística e Gráficos (`src/evaluate.py`)

### 8.0 Convenção de unidades do Sharpe (obrigatória)

- **Relatórios, tabelas e `trials_log.csv`** exibem o Sharpe **anualizado**: $SR_{\text{anual}} = SR_d \cdot \sqrt{365}$ (cripto/estratégia) ou $\sqrt{252}$ (índices de bolsa).
- **Toda a inferência estatística (erro-padrão, IC, PSR, DSR) é calculada com o Sharpe *diário*** $SR_d$ (média do retorno excedente diário dividida pelo desvio-padrão diário), junto com assimetria e curtose **dos retornos diários**. **Nunca** misture Sharpe anualizado com momentos diários nas fórmulas abaixo (isso inflaria o erro-padrão várias vezes sem gerar erro aparente).
- Converta explicitamente nas fronteiras (`sr_diario = sharpe_anual / sqrt(365)`) e cubra a conversão com teste (item 16).

### 8.1 Tabela de métricas (para cada estratégia e benchmark)
- Retorno total (%) e CAGR (%).
- Volatilidade anualizada (%), com o fator de anualização nativo correto (`365` para cripto/estratégia; `252` para índices de bolsa).
- **Sharpe** e **Sortino** (taxa livre de risco = `cash_apy`, composta e escalada para o calendário nativo do ativo). **Fórmula explícita do Sortino:**
  $$\text{Sortino} = \frac{\text{mean}(r_{\text{exc}})}{\sqrt{\text{mean}(\min(r_{\text{exc}}, 0)^2)}} \cdot \sqrt{A}$$
  onde $A \in \{365, 252\}$ e a média no denominador divide pelo total de observações `n` (não apenas pelos dias negativos).
- **Maximum Drawdown**, duração máxima de drawdown e **Calmar**.
- Número de trades, *turnover* anualizado, custo total pago (% do capital inicial) e exposição média.
- Métricas preditivas OOS da seção 4.

### 8.2 Incerteza e controle de *overfitting* de pesquisa (obrigatório)
1. **Erro-padrão do Sharpe com correção de não-normalidade (Mertens/Lo):**
   $$\text{SE}(\widehat{SR}_{\text{anual}}) \approx \sqrt{\frac{1 - \hat{\gamma}_3\, SR_d + \frac{\hat{\gamma}_4 - 1}{4}\, SR_d^2}{T_{\text{anos}}}}$$
   - $SR_d$: Sharpe **diário** (não anualizado) dos retornos excedentes.
   - $\hat{\gamma}_3$: assimetria dos retornos excedentes diários.
   - $\hat{\gamma}_4$: curtose total (normal = 3) dos mesmos retornos.
   - $T_{\text{anos}}$: número de observações diárias ÷ 365.
   - Resultado: erro-padrão do Sharpe **anualizado**. Verificação: com $SR_d = 0$, $\text{SE} = 1/\sqrt{T_{\text{anos}}}$.
   Reporte o Sharpe com IC de 95% (sinalize explicitamente caso o radicando fique não positivo por amostra extrema).
2. **Bootstrap de blocos *pareado*:** *stationary bootstrap* com bloco médio de `20` dias, `n_boot = 2000` reamostragens (implementar com `numpy`), **reamostrando exatamente os mesmos índices de blocos simultaneamente** para a estratégia e o Buy & Hold (e estratégia vs. melhor baseline), preservando a correlação contemporânea para estimar o IC 95% do diferencial de Sharpe e de drawdown.
3. **Deflated Sharpe Ratio (DSR) completo (Bailey & López de Prado):**
   $$\text{DSR} = \Phi\left(\frac{(SR_d - SR_{0})\sqrt{n - 1}}{\sqrt{1 - \hat{\gamma}_3\, SR_d + \frac{\hat{\gamma}_4 - 1}{4}\, SR_d^2}}\right)$$
   $$SR_{0} = \sqrt{\text{Var}[SR_d]}\;\left[(1 - \gamma_E)\,\Phi^{-1}\!\left(1 - \frac{1}{N}\right) + \gamma_E\,\Phi^{-1}\!\left(1 - \frac{1}{N e}\right)\right]$$
   - $\Phi$, $\Phi^{-1}$: CDF e quantil da normal padrão.
   - $SR_d$: Sharpe diário da estratégia oficial no período de pesquisa OOS.
   - $n$: número de observações diárias dessa série.
   - $\hat{\gamma}_3$, $\hat{\gamma}_4$: assimetria e curtose total dos retornos diários da estratégia.
   - **Deduplicação e segregação de `reports/trials_log.csv`:** colunas `timestamp`, `config_hash`, `descricao`, `sharpe_oos_anual`, `sr_diario`, `cagr`, `mdd`, `turnover`, `origem` (`"research"` | `"sensitivity"` | `"stress_test"`).
     - **Deduplique por `config_hash`** antes de calcular `N` e `Var[SR_d]` (re-execuções de *debug* da mesma configuração não inflam `N`).
     - **Apenas linhas com `origem in {"research", "sensitivity"}`** entram no cálculo de `N` e `Var[SR_d]`. Testes de estresse da estratégia congelada (`origem="stress_test"`: `exec_price_mode`, multiplicadores de custo `×0.5`/`×2`, taxa BNB `0.075%`, `cash_apy = 4%`) são registrados no log para auditoria, mas **excluídos** de `N` e `Var[SR_d]`.
   - $N$ = `n_trials_total = n_unique_trials + n_trials_prior` (exige `N >= 2`; caso contrário, emita `logging.warning` e devolva apenas o PSR contra zero).
   - $\text{Var}[SR_d]$: variância empírica entre os Sharpes **diários** das tentativas elegíveis.
   - $\gamma_E \approx 0{,}5772$ (constante de Euler–Mascheroni); $e \approx 2{,}718$.
4. **Teste contra distribuição nula (*circular block shift*, baseline #6) e exposição constante equivalente (baseline #7):** reporte o percentil do Sharpe da estratégia na distribuição nula e o diferencial contra exposição constante.
5. **Análise de sensibilidade e estresse (somente pesquisa, nunca no hold-out; exclusivamente diagnóstica):**
   - **Modo OFAT (*one-factor-at-a-time*, oficial):** varia um parâmetro por vez mantendo os demais na tabela 1.1.
   - **Sensibilidade de modelo/alocação (`origem="sensitivity"`):** fração de Kelly `k` (`0.1`, `0.5`), `mu_shrinkage` (`0.25`, `1.0`; alvo `zero`), trava de rebalanceamento (`0%`, `2%`, `10%`), EMA (`5`, `7`), horizonte `h` (`3`, `7` via `overlap_mode="tranches"`).
   - **Testes de estresse de execução (`origem="stress_test"`):** `exec_price_mode` (`close_t+1`, `mid_hl_t+1`), custos (`×0.5`, `×2`; taxa BNB `0.075%`) e `cash_apy` (`0.04`).
   - Apresente em tabela ou mapa de calor; resultados que só aparecem em um ponto isolado sinalizam *overfitting*.
6. **Desempenho por regime/ano:** retorno, Sharpe, MDD e exposição média por ano calendário, destacando separadamente o intervalo de taxa zero da Binance (`2022-07-08` a `2023-03-21`).

### 8.3 Gráficos (PNG em `reports/`)
- Curva de capital comparativa (base 100, USD, escala logarítmica): estratégia, baselines, Buy & Hold BTC, S&P 500 e Ibovespa USD (alinhamento *ffill* apenas para plotagem).
- Drawdown ao longo do tempo (estratégia vs. Buy & Hold BTC vs. melhor baseline).
- Evolução da alocação em BTC (destacando trades executados e *drift*).
- Histograma da alocação-alvo e distribuição nula do Sharpe (*circular block shift*) com a estratégia marcada.
- Curva de capital do **hold-out**, separada (com anotação visual de baixo poder estatístico devido a `T ≈ 0,5` ano).

---

## 9. Testes Automatizados (`tests/`)

Use `pytest`, com `filterwarnings = error` no `pytest.ini` **escopado ao pacote `src`** (ou com exceções explícitas apenas para warnings internos conhecidos de terceiros como `yfinance`/`matplotlib`/`statsmodels`). **Todos os testes que geram arquivos ou logs devem usar `tmp_path` e nunca gravar em `reports/trials_log.csv`.**

### `tests/test_no_leakage.py`
1. **Invariância causal das features:** altere preços e volumes de `t+1` até o fim da série e verifique que as features calculadas até `t` permanecem idênticas (`np.allclose(..., equal_nan=True)`). Cobre apenas as features (não o alvo).
2. **Separação estrita no walk-forward:** em todas as janelas, `max(train_idx) < min(test_idx)`, sem sobreposição.
3. **Purging e embargo (folds E fronteira do hold-out):** em todas as janelas, `last_train + h + 1 + embargo <= first_test`; **e**, entre pesquisa e hold-out, `last_research + h + 1 + embargo <= first_holdout`.
4. **Isolamento de clipper, scaler, winsorização e calibração:** verifique que `scaler.mean_` e limites de clipper/winsorização são iguais aos do treino da janela (`np.allclose`) e diferentes dos do dataset completo e do teste; no Modo B, confirme via asserção que `CalibratedClassifierCV` envolve o `Pipeline` completo e usa `PurgedTimeSeriesSplit` ou `FrozenEstimator` temporal (nunca CV estratificado padrão).
5. **Shift de execução:** caso sintético em que um sinal "perfeito" em `t` não captura o retorno de `t`, afetando apenas o retorno a partir de `t+1`.
6. **Teste de "oráculo" com alvo embaralhado** (`oracle_seeds = 20` sementes; parâmetros fixos para custo computacional: `n_estimators = 30`, `test_step_days = 90`):
   - **6a (preditivo, Fase 2):** com `y_t` permutado, o **IC de Spearman médio** (Modo A) ou o **AUC médio** (Modo B) entre as sementes deve ser compatível com acaso: IC médio dentro de `±3` erros-padrão de `0` (erro-padrão = desvio-padrão entre sementes ÷ √20) e `|IC médio| < 0,03`; AUC médio em `[0,47; 0,53]`.
   - **6b (econômico, Fase 3):** o **Sharpe excedente líquido da estratégia contra a baseline de exposição constante equivalente** (ou contra `cash_apy` se a exposição média for zero) não deve ser significativamente positivo: `média − 3 × erro-padrão ≤ 0` entre as sementes. *(Não exigir Sharpe absoluto ≤ 0, pois uma estratégia long-only com deriva positiva no BTC tem Sharpe positivo mesmo sob permutação do alvo.)*
17. **Trava do hold-out:** (a) `--holdout` sem `config_frozen.json` levanta erro; (b) com `config_hash` ou `sha256` de dados diferentes do congelado, ou com `--allow-synthetic`, levanta erro; (c) após uma execução bem-sucedida, uma segunda levanta erro por causa do `.lock`.

### `tests/test_allocation.py`
7. A alocação nunca sai de `[0, w_max]`.
8. Com a regra padrão e entradas `mu_hat` realistas, a alocação atinge valores acima de `50%` em algum cenário (evita teto de 25% do Kelly binário).
9. **Consistência dimensional do Kelly contínuo:** verificar que, **com `cash_apy = 0`**, escalar `h` com `mu_log` e `sigma2` proporcionalmente mantém a alocação exata (com `cash_apy > 0`, a equivalência é aproximada devido aos juros compostos); que a correção `+ 0.5 * sigma2_h` é aplicada; que o *shrinkage* `m + s·(mu − m)` é aplicado antes do Kelly (com `s = 1` não altera `mu`); e que elevar `cash_apy` acima do retorno esperado leva a alocação a `0%`.
10. **Drift real de carteira:** com saldo em `qty_btc` e `cash_usdt`, uma grande variação de preço altera `w_atual` e aciona rebalanceamento pela trava de 5% mesmo com `w_alvo` constante.
11. A trava de 5% bloqueia rebalanceamentos menores que o limite; custos são cobrados apenas sobre o volume efetivamente negociado; e comprar com `w_alvo = 1.0` nunca gera `cash_usdt < 0`.
12. `overlap_mode="tranches"` com `h > 1` não gira 100% da carteira todos os dias e aplica *netting* interno antes de cobrar taxas.

### `tests/test_calendar.py` (dados e calendário — **offline com mocks**)
13. O parser dinâmico de timestamps trata corretamente entradas em `ms` (13 dígitos, pré-2025) e em `µs` (16 dígitos, 2025+) sem corrupção de datas.
14. O alinhamento de benchmarks não introduz datas futuras nem `NaN` silenciosos; métricas nativas usam fator `252` (índices de bolsa) vs. `365` (BTC/estratégia); e fins de semana não penalizam o Sortino dos benchmarks tradicionais quando `cash_apy > 0`.
15. Sem rede (mocked) e com `allow_synthetic=False`, `data_loader.py` falha com exceção explícita em vez de gerar dados sintéticos.
18. **Candle em formação e congelamento:** com um candle de `close_time` futuro no conjunto de entrada, o loader o descarta; nenhuma linha tem data posterior a `end_date`; `end_date` posterior ao último candle fechado levanta erro; e o `sha256` do Parquet bate com o `meta.json`.

### `tests/test_inference.py`
16. **Unidades e fórmulas de inferência:**
    - Conversão anual ↔ diária ida e volta (`sr_diario ↔ sharpe_anual`) é exata.
    - Com `SR_d = 0` (qualquer $\hat\gamma_3$, $\hat\gamma_4$), `SE_anual == 1/sqrt(T_anos)`.
    - Com `SR_d ≠ 0`, $\hat\gamma_3 = 0$ e $\hat\gamma_4 = 3$, `SE_anual` coincide com `sqrt((1 + 0,5·SR_d²)/T_anos)` (fórmula de Lo para retornos normais).
    - Um exemplo numérico calculado à mão confere com a implementação.
    - Proteção contra mistura de unidades: as funções de SE/PSR/DSR recebem `sr_diario` e **levantam erro se `|sr_diario| > 0,5`** (um Sharpe diário acima de 0,5 equivale a ~9,6 anualizado e indica que um valor anualizado foi passado por engano); o teste verifica esse erro.
    - O DSR é decrescente em `N` e em `Var[SR_d]`; com `N < 2`, a função emite **`logging.warning`** (não `warnings.warn`) e devolve apenas o PSR.

---

## 10. Estrutura de Diretórios

```text
btc-quant-strategy/
├── config.py
├── pytest.ini                  # filterwarnings escopado ao pacote src
├── data/                       # btc_usdt_1d.parquet + btc_usdt_1d.meta.json
├── models/
├── reports/                    # trials_log.csv, config_frozen.json, holdout_*.json/.lock, summary.md, PNGs
├── tests/
│   ├── test_no_leakage.py
│   ├── test_allocation.py
│   ├── test_calendar.py
│   └── test_inference.py
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── features.py
│   ├── model.py
│   ├── walk_forward.py
│   ├── backtest.py
│   ├── baselines.py
│   └── evaluate.py
├── main.py                     # modos: pesquisa (padrão), --freeze, --holdout, --allow-synthetic
├── requirements.txt
└── README.md
```

`requirements.txt` (fixe versões exatas com `==`): `pandas`, `numpy`, `scipy`, `statsmodels` (Newey-West para `h > 1`), `scikit-learn` (linha `1.10`, se disponível), `xgboost`, `joblib`, `pyarrow`, `requests`, `yfinance`, `matplotlib`, `pytest`. Registre no `README.md` a versão exata de cada pacote usada.

---

## 11. Fases de Execução e Pausas Humanas

Execute **uma fase por vez**. Ao final de cada fase: (1) rode os testes correspondentes; (2) grave `reports/phase_N_report.md` com o que foi feito, resultados dos testes, decisões tomadas, desvios do prompt e dúvidas; (3) **PARE e aguarde a aprovação explícita do usuário** antes de iniciar a fase seguinte.

**Fase 1: Dados e features.**
`data_loader.py`, `features.py`, `config.py`, `pytest.ini`, testes 1, 4 (parte do clipper), 13, 14, 15 e 18. Entregável: dataset limpo em Parquet com `meta.json`, parser `ms`/`µs` validado, candle em formação descartado, flag `is_zero_fee_regime` criada, 12 features verificadas e matriz de correlação/VIF.

**Fase 2: Modelo e walk-forward.**
`model.py`, `walk_forward.py`, testes 2, 3, 4 (completo), **6a** e 17. Entregável: previsões OOS **do período de pesquisa** concatenadas, barreira `purge + embargo` validada, métricas preditivas OOS (`y_raw`) comparadas à baseline constante, e comandos `--freeze`/`--holdout` implementados com a trava. **O hold-out não é executado nesta fase.**

**Fase 3: Backtest, baselines, inferência e hold-out.** Em ordem:
1. **3a. Pesquisa:** `backtest.py`, `baselines.py`, `evaluate.py`; testes 5, 7–12, **6b** e 16; verificação de sanidade da alocação (6.2); análise de sensibilidade OFAT e testes de estresse (somente diagnósticos); `trials_log.csv` populado (deduplicado por `config_hash` e segregado por `origem`); SE de Mertens/Lo, bootstrap pareado, DSR e distribuição nula; relatório de pesquisa completo (seção 8). **PARE aqui e aguarde o usuário** (que informará `n_trials_prior` — fora do `config_hash` — e autorizará o congelamento).
2. **3b. Congelar:** `python main.py --freeze`.
3. **3c. Hold-out:** `python main.py --holdout` (uma única vez). Gere o gráfico do hold-out e o `reports/summary.md` final.

---

## 12. Critérios de Aceitação e Relatório Final

1. `pytest tests/` passa integralmente (com `filterwarnings` escopado ao `src`).
2. `main.py` roda de ponta a ponta, sem erros, sem `DeprecationWarning` de APIs depreciadas no nosso código e sem `NaN` silenciosos (`assert` explícitos nos pontos críticos, exceto as `h + 1` linhas terminais sem alvo realizável). Se não houver rede e `--allow-synthetic` for usado, marque tudo com `SYNTHETIC DATA` e nunca apresente resultados sintéticos como resultados de mercado.
3. O hold-out foi executado **exatamente uma vez** (`.lock` presente), com configuração congelada, e **não** consta em `trials_log.csv`.
4. O relatório final (`reports/summary.md` e impresso no terminal) deve responder, **com números e intervalos de confiança**:
   - A estratégia superou o Buy & Hold de BTC em Sharpe e em drawdown, e a diferença é estatisticamente distinguível de zero (**SE de Mertens/Lo**, **bootstrap de blocos pareado**, **DSR completo** com `n_trials_total` e `Var[SR_d]` apenas sobre `research`/`sensitivity`)?
   - A estratégia superou as baselines simples (trend-following, vol targeting, trend + vol, exposição constante equivalente, linear sozinho) e a distribuição nula (*circular block shift*)? O XGBoost acrescentou algo além da âncora linear?
   - Qual foi a exposição média, o giro, a distribuição da alocação e a fração de dias saturados em `0%`/`100%` (seção 6.2)?
   - Como foi o desempenho no **hold-out** (180 dias de calendário / 178 avaliados) em relação ao período de pesquisa (registrando explicitamente a limitação de poder estatístico de `T ≈ 0,5` ano, `SE ≈ 1,41`)?
   - Os resultados dependem de um único ano, do período de taxa zero (`2022-07-08` a `2023-03-21`), do horário de execução (`00:00 UTC`) ou de um ponto isolado de parâmetros (seção 8.2, itens 5 e 6)?
   - Quais são os principais riscos: amostra curta, mudança de regime, custos reais maiores, limitações de `^GSPC`/`^BVSP` sem dividendos, *train/serve skew* e *overfitting* de pesquisa?
5. **Conclusão honesta:** se não houver evidência estatística de edge, a conclusão deve ser **"sem evidência de edge"**, com recomendação explícita de não operar a estratégia com capital real.

---

## Apêndice: Fase 4 (FORA DO ESCOPO desta rodada — não implementar)

Só deve ser considerada, **a pedido explícito do usuário**, se a Fase 3 mostrar edge estatisticamente defensável. Adiciona `src/nautilus_adapter.py` para *paper trading* com **NautilusTrader** na Binance Spot Testnet:
1. Classe herdando de `Strategy`, compatível com a linha major pinada do `nautilus_trader` (confirmar a versão estável vigente; migrações de major trazem *breaking changes* em callbacks, eventos e cache).
2. Assinatura de barras diárias (`BarType`) de `BTCUSDT.BINANCE`.
3. ***Warm-up* obrigatório no startup:** carregar ao menos `200+` barras diárias fechadas antes de habilitar envio de ordens.
4. Em `on_bar`: validar integridade da barra, atualizar o buffer, **reutilizar exatamente a função de `src/features.py`** (elimina *train/serve skew*), carregar `models/final_ensemble.joblib` validando metadados de versão/features e calcular a alocação-alvo pela mesma regra do backtest.
5. **Filtros de exchange Binance Spot:** aplicar `LOT_SIZE` (`stepSize`, `minQty`, `maxQty`) e `NOTIONAL`/`MIN_NOTIONAL` antes de submeter qualquer `MarketOrder`; registrar em log e ignorar ordens abaixo do mínimo negociável.
6. **Conciliação real de saldos pós-ordem** a partir dos saldos efetivos da conta/exchange (a taxa spot sem BNB é descontada do próprio BTC comprado).
7. ***Kill switch* e tolerância a resets da Testnet:** parada segura em caso de falha de feed, lacuna de barras, divergência de saldo, erros repetidos de ordem ou drawdown operacional limite; prever **resets periódicos da Testnet** sem aviso prévio, evitando depender de estado local não reconciliável com a exchange.
8. Testes obrigatórios: paridade de features contra o pipeline de treino (`erro máximo <= 1e-9`) e testes unitários de arredondamento `LOT_SIZE`/`MIN_NOTIONAL`.