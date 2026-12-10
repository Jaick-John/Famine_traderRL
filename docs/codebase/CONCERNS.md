# Codebase Concerns

## 1) Top Risks

| Severity | Concern | Evidence | Impact | Suggested action |
|---|---|---|---|---|
| Medium | Baseline agents do not receive matched episode windows in the comparison run; reset randomness advances between agents. Shock shading in the comparison plot uses only the first agent's shock flags. | `analysis/compare.py: evaluate_agent`, `run_episode`, plot call | Agent differences may reflect different sampled market windows, and chart shock bands may not correspond to every plotted trajectory. | Evaluate all agents on a shared set of reset/start windows; preserve per-agent shock flags or plot only matched data. |
| Medium | Training reward includes shock penalties and relief bonuses, but the reported portfolio metrics are computed only from portfolio values. | `envs/famine_market.py: _execute_trade`; `analysis/metrics.py` | Results show financial performance but do not evaluate the complete reward objective or actual humanitarian impact. | Report reward components and separate financial and food-security outcome measures. |
| Medium | Raw local real-data files are Git-ignored, and the aggregate metrics CSV does not identify a checkpoint, configuration, seed, split, or episode count. | `.gitignore`, `analysis/results/metrics.csv`, `analysis/compare.py` | A result table alone is insufficient to reproduce the experiment or establish exactly which inputs/model produced it. | Archive data provenance and write run metadata alongside metrics. |
| Medium | In the real-data bundle, supply and conflict are constant placeholders; the FAO price-index increase is used as a shock proxy, not a direct observation of famine or food availability. | `data/loader.py: _load_real_bundle` | Describing every state variable as measured real-world data would overstate what the system observes. | Label each input as measured, derived, or synthetic/placeholder in reports and plots. |
| Low | Observation feature `position_ratio` duplicates `inventory_norm`. | `envs/famine_market.py: OBS_FEATURES`, `_get_obs` | Redundant state dimension adds no information. | Remove/replace only as a deliberate experiment and retrain for fair comparisons. |
| Low | `MarketConfig.conflict_amplify_shock` is declared but unused; synthetic shock probability depends on supply, while conflict is generated separately. | `data/synthetic.py: MarketConfig`, `_simulate_shocks`, `_simulate_conflict` | The model does not simulate the documented causal relationship between conflict and shock onset. | Either implement/test the intended dependency or describe conflict as an independent feature. |

## 2) Technical Debt and Model Limitations

| Item | Location | Risk / limitation |
|---|---|---|
| Optional downloader dependency | `data/download.py`, `requirements.txt` | `yfinance` is imported dynamically but is not installed from the main requirements file, so wheat download may be unavailable in a clean environment. |
| Missing experiment provenance in comparison output | `analysis/compare.py` | Model/config/normalization paths and split/seed/episode count are not saved with `metrics.csv`. |
| Approximate synthetic market | `data/synthetic.py` | It is a hand-specified stochastic simulation; it is not evidence that the generated process captures real famine/commodity dynamics. |
| No forced terminal liquidation | `envs/famine_market.py` | Open inventory is valued at the final observed price; the environment does not simulate liquidation fees or a terminal sale. |
| Different row cadence by data route | `data/loader.py`, `envs/famine_market.py` | The wheat/FAO/ONI bundle uses wheat trading dates, while generic monthly CSV routes are forward-filled to calendar-daily rows. A step is one row, so “day” and holding-cost cadence depend on input route. |
| Incomplete end-to-end testing | `tests/`, `train.py`, `analysis/compare.py` | Unit and loader/environment integration are covered, but PPO training, restored model/normalizer inference, statistical robustness, and agent window matching are not asserted by tests. |

## 3) Security and Operational Scope

No web service, authentication, user accounts, secrets, database, broker connection, or live order execution was identified. The downloader makes HTTP requests to public data sources, with a timeout but no retry policy. This is a local research/backtesting codebase, not an operational trading or food-distribution system. The model's reward bonus for selling during shocks is only a simulation incentive; there is no real logistics or beneficiary measurement.

No security configuration or coverage policy was detected in the repository scan. Reassess security if this is exposed as a network service, handles credentials, or is connected to external execution systems.

## 4) Performance and Scaling

- PPO uses four vectorized environments by default and stores experiment outputs locally; larger training runs may be limited by CPU/storage, but no benchmark is configured.
- The synthetic generator creates daily pandas series and simulates prices in Python loops; this is appropriate for the current prototype scale but has no throughput benchmark.
- No performance or load-testing suite was found.

## 5) Fragile / High-Churn Areas

| Area | Why fragile | Churn evidence | Safe approach |
|---|---|---|---|
| `README.md`, `configs/ppo_default.yaml`, results and training snapshots | They describe defaults and results used to explain/reproduce experiments. | Recent-history scan: README changed twice; config and result artifacts changed once. | Record the exact config/data/model/seed/split whenever reporting a result. |
| `data/loader.py` and `envs/famine_market.py` | Data transformations, look-ahead lag, feature order, and reward/accounting jointly define the experiment. | Core modules are present in the main implementation commit; tests exercise formats and environment behavior. | Update targeted tests and document any changes to observation indices, reward, or data availability. |

## 6) `[ASK USER]` Questions

1. [ASK USER] Is the intended use limited to research/backtesting, or is a real-world operational or food-relief use planned? The code implements a simulated trading task and does not execute trades or deliver food.

The sibling `famine-trader - Copy` folder was located, and all 22 Python source files were verified byte-for-byte identical to the open repository. The intended production/social outcome beyond the simulated selling bonus is not specified in the code or README.

## 7) Evidence

- `.codebase-scan.txt` (repository inventory, CI/security/performance signals, and recent Git churn)
- `analysis/compare.py`
- `analysis/metrics.py`
- `analysis/results/metrics.csv`
- `data/loader.py`
- `data/synthetic.py`
- `envs/famine_market.py`
- `tests/`
- `requirements.txt`
- `.gitignore`
