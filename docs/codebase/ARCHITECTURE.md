# Architecture

## 1) Architectural Style

This is a small, single-process Python research/backtesting application organized into data, environment, agent, training, and analysis modules. The main boundary is the Gymnasium interface: each agent consumes an observation and returns a continuous action; the environment applies the action and returns the next observation, reward, completion flags, and portfolio information.

The architecture is constrained by a standardized market-data DataFrame, the environment's one-dimensional continuous action space, and the use of separate train/validation/test data for real-data workflows. There is no web service, database, queue, or live order-execution integration.

## 2) End-to-End Flow

```text
local CSV/TXT files OR seeded synthetic generator
    -> data.loader standardizes columns and (for real data) applies chronological split
    -> FamineMarketEnv reset/step simulates portfolio decisions
    -> train.py collects PPO experience on training data
    -> EvalCallback monitors validation episodes; checkpoint callbacks save artifacts
    -> analysis.compare evaluates baselines and optional PPO on test data
    -> metrics.csv and comparison charts
```

1. `train.py` reads `configs/ppo_default.yaml`, chooses seed/name/timestep overrides, creates a timestamped output folder, and snapshots the YAML.
2. Its environment factory passes market source, data split, episode length, portfolio settings, and reward settings into `FamineMarketEnv`.
3. `data.loader` chooses the data route. `source: null` generates synthetic data. A real-data directory requires wheat futures, FAO cereal-index, and NOAA ONI files. Single CSV files use FAO, World Bank-style, or generic date/price parsing.
4. `FamineMarketEnv` resets cash and inventory, selects a random episode start, exposes 15 float features, executes each action, advances one data row, and calculates shaped reward.
5. PPO samples from four parallel train environments by default. `VecNormalize` normalizes observations and rewards during training. Evaluation uses the validation split, observation normalization synchronized from training, and unnormalized rewards.
6. `EvalCallback` saves the best model on validation performance. `CheckpointCallback` saves periodic models and normalization states. The end-of-run model and train normalization statistics are saved as `model_final.zip` and `vecnormalize.pkl`.
7. `analysis.compare` evaluates random, buy-and-hold, and rule-based agents, plus a PPO archive if one is supplied. It writes an averaged comparison table and PNG charts.

## 3) Data Paths

### Synthetic input

`SyntheticMarket` uses seeded NumPy random generators. Wheat/other commodity prices follow a mean-reverting log-price process with random volatility and a shock-related price increment. Supply mean-reverts; weather is seasonal plus noise; shock onsets become more likely at low supply and are assigned a random severity and geometric duration. Conflict is generated as a separate persistent binary series. Weather and shock severity adjust supply.

The default `MarketConfig` declares several commodities and a correlation matrix, but the environment reads only `wheat_price`. `data_split` is not applied when `source` is `None`; separate synthetic training/evaluation series are obtained through different seeds, not through chronological slicing.

### Real input

The configured bundle is read by `_load_real_bundle`:

- `wheat_zw.csv`: closing prices form the main date index; invalid/non-positive rows are removed and prices are rescaled so the first value is 200.
- `fao_ffpi.csv`: the FAO cereals index is used to calculate year-over-year change. A change greater than 15% sets `shock_active`; severity rises linearly from 0 at 15% to 1 at 45%. A seven-day publication lag is applied before values are available.
- `oni.txt`: NOAA ONI anomalies become `weather_index`, aligned as-of their calculated publication date with a seven-day lag.
- `supply_index` and `conflict_index` are currently constants (0.5 and 0.0) in this bundle, not measured series.

The bundle is split by row/date order: the first 60% is training, the next 15% validation, and the final 25% test. Generic and FAO/World Bank single-file paths fill missing macro variables using synthetic generated signals; they are not equivalent to the real bundle.

## 4) Environment Contract and Portfolio Mechanics

### Observation (15 float32 values)

The feature order is defined by `OBS_FEATURES` in `envs/famine_market.py`:

1. Price divided by episode-start price.
2. One-row log return.
3. Five-row log return.
4. Price/five-row moving average.
5. Price/twenty-row moving average.
6. Supply index.
7. Shock-active indicator.
8. Shock severity.
9. Weather index.
10. Conflict indicator.
11. Inventory divided by maximum inventory.
12. Cash divided by initial cash.
13. Portfolio value divided by initial cash.
14. Days since last active shock, clipped to 60 and normalized.
15. Position ratio; currently identical to normalized inventory.

The returned observation is clipped to [-10, 10]. In the real bundle, supply and conflict observations are constants; in synthetic generation, conflict is stochastic but currently does not cause shocks.

### Action

The action space is a one-element float32 Box in [-1, 1].

- Positive action buys `action * max_inventory` units, capped by remaining capacity and affordable cash.
- Negative action sells `abs(action) * current_inventory` units. Thus -1 sells all, while -0.5 sells half.
- Zero holds.

Buying pays the trade fee; selling receives proceeds after the trade fee. Inventory is a float, so partial units can be held. There is a per-step holding cost. Bankruptcy does not terminate an episode, and no forced liquidation occurs at the horizon.

### Reward

In code, reward is:

```text
clip(
  change in mark-to-market portfolio value
  - shock_severity * shock_penalty * inventory_fraction
  + shock_severity * relief_bonus * sold_units_fraction,
  -500, 500
)
```

Portfolio-value changes already reflect trade fees and holding costs through cash accounting. The extra shock penalty discourages inventory during severe shocks; the relief bonus rewards selling during shocks. These are reward-shaping incentives, not measured food delivery or social-welfare outcomes.

## 5) PPO and Outputs

The default algorithm is Stable-Baselines3 PPO with an MLP actor/critic, each using two 256-unit hidden layers and tanh activation. The default configuration sets learning rate 0.0003, 2048 steps per environment per rollout, batch size 64, 10 update epochs, gamma 0.99, GAE lambda 0.95, clip range 0.2, entropy coefficient 0.02, and 500,000 total timesteps. The YAML is the source of defaults; command-line options can override config path, total timesteps, seed, and experiment name.

An experiment directory can contain a config snapshot, TensorBoard data, best model, periodic checkpoints and normalization files, evaluation logs, final model, and final observation/reward normalization statistics. Those files must stay paired for inference because PPO was trained on normalized observations.

## 6) Reused Patterns

| Pattern | Location | Role |
|---|---|---|
| Gymnasium environment interface | `envs/famine_market.py` | Common reset/step contract for PPO and custom policies |
| Environment factory | `train.py`, `envs/config_utils.py` | Centralizes configuration-to-environment construction |
| Prediction strategy interface | `agents/*.py`, PPO wrappers in comparison/demo scripts | Allows policies to be run through a common `predict` call |
| Callback-based training hooks | `train.py` | Synchronizes normalization, evaluates, and checkpoints |
| Data adapter/normalizer | `data/loader.py` | Maps several input formats to the environment's expected schema |

## 7) Known Architectural Risks

- Baseline policies are evaluated sequentially on the same environment object, whose reset RNG advances. Their episodes therefore do not use matched market windows. The comparison chart also overlays shock flags from the first agent's episode on all agents' trajectories.
- PPO reward includes humanitarian/shock shaping terms, while reported portfolio metrics use portfolio values alone. The table therefore evaluates financial outcomes, not the full training objective.
- Synthetic data ignores `data_split`; it uses seed-dependent generated paths instead. Real-data chronological split claims do not apply to synthetic runs.
- The default real-data bundle's supply and conflict fields are placeholders, and the synthetic `conflict_amplify_shock` setting is not used by shock generation.
- The fifteenth observation feature duplicates the eleventh.

## 8) Sibling Copy Check

A sibling folder named `famine-trader - Copy` exists one directory above this repository. A SHA-256 comparison of the 22 Python files found the same relative Python file set and no differing file contents. This comparison does not establish that local datasets, binary experiment artifacts, or every non-Python file are identical.

## 9) Evidence

- `train.py`
- `configs/ppo_default.yaml`
- `envs/famine_market.py`
- `envs/config_utils.py`
- `data/loader.py`
- `data/synthetic.py`
- `analysis/compare.py`
- `analysis/metrics.py`
- `agents/`
- `../famine-trader - Copy/` (sibling source comparison)
