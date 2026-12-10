# External Integrations

## 1) Integration Inventory

| System | Type | Purpose | Authentication | Criticality | Evidence |
|---|---|---|---|---|---|
| NOAA Climate Prediction Center ONI | Public HTTP data source, stored locally as text | Provides climate anomaly values for the real-data bundle | No credentials in project | Medium for real-data mode | `data/download.py`, `data/loader.py` |
| FAO Food Price Index | Public HTTP data source, stored locally as CSV | Provides cereals index used to derive year-over-year price shock signal | No credentials in project | Medium for real-data mode | `data/download.py`, `data/loader.py` |
| Yahoo Finance via optional `yfinance` package | External data library | Downloads Chicago wheat futures `ZW=F` as a local CSV | No credentials configured in source | Medium for real-data mode | `data/download.py` |
| Gymnasium / Stable-Baselines3 | Python libraries | Environment contract and PPO training/inference | Not applicable | Core runtime | `requirements.txt`, `train.py` |
| TensorBoard | Local training log reader/UI | Reads training logs when enabled | Local files; no service configuration found | Optional | `train.py`, `configs/ppo_default.yaml` |

The project does not connect to a database, authenticated application API, message queue, cache service, or live broker/exchange.

## 2) Data Stores

| Store | Role | Access | Risk | Evidence |
|---|---|---|---|---|
| `data/raw/*.csv` and `data/raw/oni.txt` | Raw external market/macro inputs | `data/loader.py` reads them; `data/download.py` may populate them | Files are excluded from Git, so exact input provenance must be managed separately | `.gitignore`, `README.md`, `data/loader.py` |
| `experiments/` | Models, checkpoints, config snapshots, evaluation data, TensorBoard logs | `train.py` and Stable-Baselines3 callbacks | Model and VecNormalize state must match; outputs are ignored by Git | `train.py`, `.gitignore` |
| `analysis/results/` | Metrics CSV and generated plots | `analysis/compare.py` | Current metrics CSV does not record run provenance | `analysis/compare.py`, `analysis/results/metrics.csv` |

## 3) Secrets and Credentials

- No API keys, passwords, environment-variable credentials, or secrets-manager integration were found.
- NOAA and FAO sources are public. The optional `yfinance` path uses the library without configured credentials.
- No credential rotation process applies to the inspected code. Data-file versioning/provenance is not documented.

## 4) Reliability and Failure Behavior

- `download_file` uses `urllib.request.urlopen` with a 30-second timeout, logs exceptions, and returns `False`; it does not retry.
- `download_wheat_futures` reports missing `yfinance` and returns `False`; otherwise errors are logged and return `False`.
- `data/download.py` leaves existing local files in place rather than refreshing them.
- `load_market_data` falls back to synthetic data for `source=None` or a non-existent path. An existing bundle directory missing any required bundle file raises `FileNotFoundError`.
- NOAA/FAO values are aligned to wheat dates using the latest available value and publication lags.

## 5) Observability

- Python logging reports data source selection, missing placeholder macro series, download results, and training progress.
- TensorBoard logging can be enabled in YAML.
- No distributed tracing, external monitoring, alerting, or integration-level metrics were found.

## 6) Evidence

- `data/download.py`
- `data/loader.py`
- `README.md`
- `configs/ppo_default.yaml`
- `train.py`
- `.gitignore`
- `analysis/compare.py`
