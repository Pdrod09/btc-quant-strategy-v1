# btc-quant-strategy-v1

Pipeline quantitativo reprodutível em Python para pesquisa, validação (walk-forward purgado com embargo) e backtest de uma estratégia sistemática *Long-only* em **BTC/USDT** (`1d`), seguindo integralmente a especificação `prompt_v2_3_pipeline_quantitativo_btc_usdt.md` (Fases 1 a 3).

> **Resultado da pesquisa:** **Sem evidência de edge.** A estratégia oficial (Modo A, `h=1`, Kelly contínuo) não superou as baselines simples (Buy & Hold, Trend `SMA_200`, Vol Targeting, Trend + Vol, Exposição Constante Equivalente) nem a distribuição nula (*circular block shift*, percentil `12,4%`, `DSR = 0.533`). **Não operar com capital real.** Veja o relatório completo em [reports/summary.md](reports/summary.md).

---

## Estrutura do Repositório

```text
btc-quant-strategy-v1/
├── config.py                     # Configuração congelada (Seção 1.1) + config_hash SHA-256
├── pytest.ini                    # filterwarnings = error escopado a src
├── main.py                       # CLI: pesquisa padrão, --freeze, --holdout, --allow-synthetic
├── requirements.txt              # Versões exatas pinadas (==)
├── data/
│   ├── btc_usdt_1d.parquet       # 3.275 candles diários reais (2018-01-01..2026-12-19)
│   ├── btc_usdt_1d.meta.json     # SHA-256 e metadados congelados
│   ├── benchmarks_1d.parquet     # ^GSPC e ^BVSP/USDBRL=X (yfinance)
│   └── benchmarks_1d.meta.json
├── src/
│   ├── data_loader.py            # Binance Vision (.CHECKSUM) + REST, parser ms/µs, calendário nativo
│   ├── features.py               # 12 features estacionárias fechadas, TrainOnlyClipper, alvos
│   ├── model.py                  # Modo A (Ridge/XGB + shrinkage) e Modo B (LogReg/XGB + calibração temporal)
│   ├── walk_forward.py           # Walk-forward expansivo com purging + embargo + PurgedTimeSeriesSplit
│   ├── backtest.py               # Kelly contínuo Itô-corrigido, saldo real, trava 5%, tranches
│   ├── baselines.py              # 7 baselines obrigatórias + circular block shift null (500 shifts)
│   └── evaluate.py               # Mertens/Lo SE, bootstrap pareado, DSR, regimes e gráficos PNG
├── tests/
│   ├── test_no_leakage.py        # Testes #1, #2, #3, #4, #5, #6a, #6b, #17
│   ├── test_allocation.py        # Testes #7–#12
│   ├── test_calendar.py          # Testes #13, #14, #15, #18
│   └── test_inference.py         # Teste #16
└── reports/                      # Relatórios por fase, summary.md, trials_log.csv, locks e PNGs
```

---

## Como Executar

```bash
# 1. Criar ambiente virtual e instalar dependências exatas
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Rodar suíte completa de testes (23 testes, zero warnings em src)
.venv\Scripts\python.exe -m pytest tests/ -v

# 3. Rodar walk-forward OOS de pesquisa (hold-out intocado)
.venv\Scripts\python.exe main.py
```

> **Nota sobre o hold-out:** O hold-out (`2026-06-23` a `2026-12-19`) já foi congelado (`reports/config_frozen.json`) e executado **uma única vez** (`reports/holdout_executed.lock`, `reports/holdout_result.json`). A trava impede re-execuções sobre o mesmo hold-out.

---

## Versões Exatas dos Pacotes (`Python 3.12.9`)

| Pacote | Versão |
|---|---|
| `pandas` | `3.0.6` |
| `numpy` | `2.3.5` |
| `scipy` | `1.18.0` |
| `statsmodels` | `0.15.0` |
| `scikit-learn` | `1.10.0` |
| `xgboost` | `3.4.1` |
| `joblib` | `1.6.0` |
| `pyarrow` | `26.0.0` |
| `requests` | `2.34.2` |
| `yfinance` | `1.9.0` |
| `matplotlib` | `3.11.1` |
| `pytest` | `9.1.1` |
