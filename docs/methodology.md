# Methodology

## 1. Problem formulation

The prototype studies short-horizon serverless autoscaling. For each function `f` and time step `t`, the task is to predict invocations at `t + 1`. The prediction is then converted into a provisioned capacity estimate using a simple safety factor and capacity unit.

The central hypothesis is that a function's future demand is shaped not only by its own recent invocation history, but also by upstream functions that call it. A graph-aware predictor should therefore be able to anticipate some demand shifts earlier than a local-only reactive policy.

## 2. Synthetic workload construction

The data generator creates:

- A directed acyclic function invocation graph.
- Per-function baseline invocation rates.
- Daily and weekly seasonality.
- Random demand spikes.
- Upstream-to-downstream demand propagation.
- Provider-like metadata: AWS, Azure, or GCP.
- Function attributes such as memory size and criticality.

The data is synthetic so that the full repository remains reproducible, lightweight, and independent of private cloud logs.

## 3. Baseline method

The baseline is `ReactiveMovingAverageScaler`. It predicts next-step demand using only recent local invocation lags:

- `inv_lag_1`
- `inv_lag_2`
- `inv_lag_3`

This method represents a simple reactive scaling rule that observes each function independently.

## 4. Improved method

The improved method is `GraphAwarePredictiveScaler`. It adds features derived from the function dependency graph:

- Weighted upstream invocations.
- Weighted fan-in.
- Fan-out.
- Local lag features.
- Cyclical time features.
- Function metadata.

The graph features are a lightweight approximation of graph message passing. The model uses `RandomForestRegressor` from scikit-learn to keep the project easy to install and fast to run.

## 5. Evaluation design

The dataset is split temporally rather than randomly. Earlier time steps are used for training, and later time steps are used for testing. This avoids leakage from future workload behavior.

The evaluation reports two groups of metrics.

### Forecasting metrics

- MAE
- RMSE
- SMAPE
- R²

### Autoscaling-oriented metrics

- Underprovisioning rate: share of cases where provisioned capacity is below actual demand.
- Mean shortage: average unserved demand proxy.
- Mean excess capacity: average overprovisioning proxy.
- Cold-start proxy: estimated shortage normalized by capacity unit.
- Mean capacity units: estimated average provisioned capacity units.

These metrics are not intended to represent exact commercial cloud billing. They provide a controlled way to compare scaling behavior under the same assumptions.

## 6. Reproducibility

The main experiment fixes the random seed and saves generated data, metrics, and plots to `outputs/`. The expected command is:

```bash
python experiments/run_experiment.py
```
