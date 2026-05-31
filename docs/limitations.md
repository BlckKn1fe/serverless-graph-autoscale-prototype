# Limitations

This repository is intentionally scoped as a focused research prototype.

## Synthetic data

The workload generator is designed to create realistic patterns such as seasonality, spikes, and dependency propagation, but it is not a replacement for production serverless traces. Results should be interpreted as controlled experimental evidence rather than deployment evidence.

## Simplified autoscaling model

The capacity model uses a fixed safety factor and capacity unit. Real platforms include more complex constraints such as concurrency limits, warm pools, queueing behavior, regional capacity, function package size, initialization time, and provider-specific scaling rules.

## Lightweight graph modeling

The improved method uses graph-derived features and a scikit-learn regressor. This keeps the repository lightweight and easy to run, but it does not implement a full neural GNN. A full GNN could be tested in a future version if heavier dependencies are acceptable.

## No real cloud integration

The project does not call AWS, Azure, GCP, Kubernetes, Knative, or Terraform APIs. It focuses on the research logic: workload generation, graph-aware prediction, baseline comparison, and evaluation.

## Limited policy optimization

The prototype predicts demand and converts predictions into a simple scaling estimate. It does not yet optimize a full reinforcement-learning policy over latency, cost, and reliability tradeoffs.

# Future work

1. Validate the method using public serverless traces or anonymized internal traces.
2. Add uncertainty intervals and risk-sensitive provisioning.
3. Model multi-cloud placement constraints and migration costs.
4. Add reinforcement-learning control after the predictive layer.
5. Compare against additional baselines such as exponential smoothing, ARIMA-style models, and quantile regressors.
