# Technology Stack

## 1) Runtime Summary

| Area | Value | Evidence |
|---|---|---|
| Primary language | Python | Application and test modules use `.py` files |
| Runtime version | [TODO] Application metadata does not declare a supported range; GitHub Actions selects Python 3.12 | `.github/workflows/ci.yml` |
| Package manager | pip | `README.md`, `.github/workflows/ci.yml` |
| Build system | No separate build/package system is configured | No `pyproject.toml`, `setup.py`, or `Makefile` in the project root |

## 2) Main Dependencies

`requirements.txt` lists dependencies without versions. `requirements-lock.txt` records pinned versions for the checked-in dependency snapshot.

| Dependency | Pinned version in lock | Role | Evidence |
|---|---:|---|---|
| Gymnasium | 1.4.0 | Environment API and Box action/observation spaces | `envs/famine_market.py`, `requirements-lock.txt` |
| Stable-Baselines3 | 2.9.2 | PPO algorithm, vectorized environments, callbacks, model persistence | `train.py`, `requirements-lock.txt` |
| NumPy | 2.5.4 | Random generation, arrays, clipping, and metrics | `data/synthetic.py`, `envs/famine_market.py`, `analysis/metrics.py` |
| pandas | 3.1.0 | Market time series, parsing, alignment, and splits | `data/loader.py`, `requirements-lock.txt` |
| PyYAML | 6.0.3 | Read YAML settings for training and environment creation | `train.py`, `envs/config_utils.py` |
| Matplotlib | 3.11.2 | Evaluation and demo charts | `analysis/plots.py`, `demo/demo_run.py` |
| pytest | 9.1.1 | Test runner | `tests/`, `.github/workflows/ci.yml` |
| TensorBoard | Listed; version is recorded in the lock file | Optional training logs | `configs/ppo_default.yaml`, `train.py` |
| SciPy, statsmodels | Listed; versions are recorded in the lock file | Declared scientific dependencies; direct use in the main workflow was not identified | `requirements.txt` |

The project also imports PyTorch through Stable-Baselines3 and imports `yfinance` optionally in the data downloader. `yfinance` is not listed in `requirements.txt`; without it, automatic wheat-futures download is skipped.

## 3) Development and CI

| Tool | Purpose | Evidence |
|---|---|---|
| pytest | Unit and local integration tests | `tests/`, `.github/workflows/ci.yml` |
| GitHub Actions | Installs requirements and runs pytest on pull requests and pushes to `main` | `.github/workflows/ci.yml` |
| TensorBoard | Optional PPO training visualization | `configs/ppo_default.yaml`, `train.py` |

No linter, formatter, coverage threshold, container definition, or deployment pipeline was found.

## 4) Key Commands

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
python check_setup.py
python train.py --config configs/ppo_default.yaml
python analysis/compare.py
python demo/demo_run.py --agent rule_based
python -m pytest -q
```

For PPO comparison or demo runs, provide the corresponding saved model path; the scripts also accept an optional `VecNormalize` statistics file.

## 5) Environment and Configuration

- Main settings: `configs/ppo_default.yaml`.
- Training run settings are copied to `experiments/<run>/config_snapshot.yaml`.
- Raw inputs are expected under `data/raw/`; `.gitignore` excludes raw and processed data except for `.gitkeep` placeholders.
- No required environment variables or credentials were found in source/configuration.
- Real-data download uses public NOAA and FAO URLs; wheat download optionally uses `yfinance`.
- `requirements-lock.txt` is a pinned dependency snapshot, while `requirements.txt` is the install manifest used by CI.

## 6) Evidence

- `requirements.txt`
- `requirements-lock.txt`
- `.github/workflows/ci.yml`
- `configs/ppo_default.yaml`
- `train.py`
- `data/download.py`
