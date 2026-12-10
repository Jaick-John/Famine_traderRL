# Testing Patterns

## 1) Test Stack and Commands

- Test runner: pytest (the checked-in lock snapshot pins pytest 9.1.1).
- Assertions: Python `assert` and pytest exception/approximation helpers.
- Environment compatibility: Gymnasium `check_env`.
- CI: GitHub Actions selects Python 3.12, installs `requirements.txt`, then runs `pytest`.

```powershell
python -m pytest
python -m pytest tests/test_env.py
python -m pytest tests/test_loader.py tests/test_real_bundle.py
```

Coverage: [TODO] no coverage command/report or threshold is configured, so current coverage is not measured.

## 2) Test Layout and Scope

| File | Main coverage |
|---|---|
| `tests/test_env.py` | Synthetic data properties, fallback behavior, environment observation/action/reward shape, episode length, reset, trading, and Gymnasium checker |
| `tests/test_loader.py` | Single-file FAO and generic CSV parsing, required columns, price selection, and forward filling |
| `tests/test_real_bundle.py` | Wheat/FAO/ONI parsing, publication lag, chronological split, invalid split rejection, and environment run on loaded data |
| `tests/test_smoke.py` | Basic Gymnasium, NumPy, pandas, and Stable-Baselines3 imports |

The test suite includes unit-like data/environment checks and local integration checks from raw-formatted data through the environment. It does not run a complete long PPO training-and-evaluation experiment.

## 3) Isolation and Determinism

- Loader integration tests write temporary fake files in expected external formats; no network request is needed.
- Tests use seeded NumPy data to make synthetic fixtures repeatable.
- Environment fixtures close created environments after use.
- CI runs on Ubuntu/Python 3.12; local validation in this workspace used `.venv\Scripts\python.exe`.

## 4) Validation Result for This Mapping

Command run:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Result: 30 passed, 1 warning in 12.77 seconds. The warning is from Gymnasium: the `warn` parameter supplied to `check_env` is now ignored. No tests failed.

## 5) Gaps

- No coverage report or minimum coverage threshold exists.
- The suite does not assert PPO learning quality, evaluate statistical significance, check matched market windows across agents, or verify a saved model plus normalization state end to end.
- The training pipeline is not smoke-tested by CI; `check_setup.py` runs a small CartPole PPO smoke check only when invoked manually.

## 6) Evidence

- `tests/test_env.py`
- `tests/test_loader.py`
- `tests/test_real_bundle.py`
- `tests/test_smoke.py`
- `.github/workflows/ci.yml`
- `check_setup.py`
