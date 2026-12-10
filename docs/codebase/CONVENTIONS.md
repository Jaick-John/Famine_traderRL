# Coding Conventions

## 1) Naming Rules

| Item | Rule | Example | Evidence |
|---|---|---|---|
| Files/modules | Lowercase snake_case | `famine_market.py`, `test_real_bundle.py` | `envs/`, `tests/` |
| Functions and variables | Lowercase snake_case | `load_market_data`, `portfolio_value` | `data/loader.py`, `analysis/metrics.py` |
| Classes | PascalCase | `FamineMarketEnv`, `SyntheticMarket` | `envs/famine_market.py`, `data/synthetic.py` |
| Constants | Uppercase snake_case | `OBS_DIM`, `SPLIT_BOUNDS` | `envs/famine_market.py`, `data/loader.py` |
| Internal helpers/state | Often prefixed with underscore | `_execute_trade`, `_np_rng` | `envs/famine_market.py` |

## 2) Formatting, Linting, and Types

- Code generally follows standard Python formatting, but no formatter or linter configuration is present.
- No static type-checker configuration or type-coverage requirement was found. Type hints are used in some production modules, not uniformly.
- CI validates by running pytest only.

## 3) Imports and Modules

- Imports are generally grouped as standard library, third-party packages, then project modules.
- Internal imports are package-qualified (for example `from data.loader import load_market_data`).
- Package directories include `__init__.py`; no central export/barrel policy is documented.
- Scripts that may be invoked from nested directories add the repository root to `sys.path` (`analysis/compare.py`, `demo/demo_run.py`).

## 4) Errors and Logging

- Invalid data split names raise `ValueError`; invalid/short inputs can raise parser `ValueError`s or `FileNotFoundError` (`data/loader.py`).
- A non-existent configured data path logs a warning and falls back to synthetic data. An existing bundle directory missing required files raises `FileNotFoundError`.
- Downloader failures are logged and represented by a `False` return value; no retry/backoff is implemented (`data/download.py`).
- Training and downloading use Python's standard `logging` module. Tests primarily use pytest assertions.
- No secret redaction policy is defined; the inspected workflow does not use credentials.

## 5) Testing Conventions

- Tests are under `tests/`, use `test_*.py`, and use pytest fixtures/assertions.
- Temporary directories/files are used to simulate real CSV/TXT formats; tests do not need network access.
- Gymnasium's `check_env` is used for environment API compatibility.
- No coverage threshold or standard mocking framework was found.

## 6) Evidence

- `agents/random_agent.py`
- `data/loader.py`
- `data/download.py`
- `envs/famine_market.py`
- `tests/test_env.py`
- `tests/test_loader.py`
- `tests/test_real_bundle.py`
- `.github/workflows/ci.yml`
