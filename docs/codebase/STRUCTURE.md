# Codebase Structure

## 1) Top-Level Map

| Path | Purpose | Evidence |
|---|---|---|
| `agents/` | Random, buy-and-hold, and hand-written rule-based policies | `agents/random_agent.py`, `agents/buy_hold.py`, `agents/rule_based.py` |
| `analysis/` | Runs policy comparisons, calculates portfolio metrics, draws charts, and stores sample outputs | `analysis/compare.py`, `analysis/metrics.py`, `analysis/plots.py`, `analysis/results/` |
| `configs/` | PPO, policy, environment, training, and logging defaults | `configs/ppo_default.yaml` |
| `data/` | Synthetic market generation, local data parsing/splitting, and public-data downloader | `data/synthetic.py`, `data/loader.py`, `data/download.py` |
| `data/raw/` | Local market inputs; ignored by Git other than `.gitkeep` | `.gitignore`, `README.md` |
| `data/processed/` | Reserved local processed-data directory; ignored by Git other than `.gitkeep` | `.gitignore` |
| `envs/` | Gymnasium market environment and YAML-driven environment factory | `envs/famine_market.py`, `envs/config_utils.py` |
| `experiments/` | Model archives, normalization state, snapshots, checkpoints, evaluation and TensorBoard outputs | `train.py`, `.gitignore` |
| `tests/` | Synthetic/real loader, environment, and import tests | `tests/test_*.py` |
| `demo/` | Runs one selected policy and saves portfolio/price plots | `demo/demo_run.py` |
| `docs/codebase/` | Seven codebase-reference documents created for this mapping | `docs/codebase/*.md` |
| `.github/` | CI workflow and code-owner configuration | `.github/workflows/ci.yml`, `.github/CODEOWNERS` |

The root contains the README, dependency manifests, `check_setup.py`, and `train.py`. The project has no application server or single package launcher.

## 2) Entry Points

| Command | Purpose |
|---|---|
| `python train.py [--config ...] [--timesteps ...] [--seed ...] [--name ...]` | Train PPO and save a timestamped experiment under `experiments/` |
| `python analysis/compare.py [--model ...] [--vecnorm ...] [--episodes ...] [--split ...]` | Compare baselines and optionally PPO; save metrics and plots |
| `python demo/demo_run.py --agent ...` | Run one policy episode, print its steps, and save plots |
| `python data/download.py --output data/raw` | Download NOAA/FAO files and optionally wheat futures |
| `python check_setup.py` | Train a small PPO model on Gymnasium CartPole as a dependency smoke check |
| `python -m pytest` | Run automated tests |

## 3) Source-File Responsibilities

- `data/synthetic.py`: creates seeded synthetic commodity prices and macro series.
- `data/loader.py`: returns data in the column schema used by the environment; supports synthetic data, common single-CSV formats, and the wheat/FAO/ONI bundle.
- `data/download.py`: downloads source files; it does not train a model.
- `envs/famine_market.py`: defines the state, action, accounting, reward, episode termination, and human-readable rendering.
- `envs/config_utils.py`: constructs an environment from the environment subsection of a YAML file, with caller overrides.
- `agents/*.py`: implements reference policies with a `predict` method.
- `train.py`: creates vectorized train/validation environments, builds PPO, registers evaluation/checkpoint callbacks, trains, and persists artifacts.
- `analysis/compare.py`: runs baseline and optional PPO episodes, aggregates metrics, and saves output.
- `analysis/metrics.py`: calculates portfolio-return and risk measures.
- `analysis/plots.py`: creates portfolio, price, shock, and metric plots.
- `demo/demo_run.py`: presents a single policy episode and saves visualizations.
- `tests/`: verifies data generation/loading, environment behavior, real-data alignment, and imports.

## 4) Organization and Naming

Code is grouped by responsibility (data, environment, policy, training, analysis) rather than by user-facing feature. Python files and functions use lowercase snake_case; class names use PascalCase. Imports use package-qualified paths such as `from data.loader import load_market_data`.

## 5) Evidence

- `README.md`
- `train.py`
- `data/`
- `envs/`
- `agents/`
- `analysis/`
- `tests/`
- `demo/demo_run.py`
- `.gitignore`
