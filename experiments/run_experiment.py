"""Run the full research prototype experiment.

Usage:
    python experiments/run_experiment.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baseline import ReactiveMovingAverageScaler
from src.data_generator import GeneratorConfig, generate_serverless_workload
from src.evaluation import combined_report, make_report_dataframe
from src.model import GraphAwarePredictiveScaler
from src.preprocessing import make_supervised_dataset, temporal_train_test_split
from src.visualization import plot_metric_comparison, plot_prediction_trace


def main() -> None:
    output_dir = ROOT / "outputs"
    output_dir.mkdir(exist_ok=True)

    workload, edges = generate_serverless_workload(
        GeneratorConfig(n_functions=18, n_steps=420, random_seed=42)
    )
    workload.to_csv(output_dir / "synthetic_serverless_workload.csv", index=False)
    edges.to_csv(output_dir / "function_dependency_edges.csv", index=False)

    X, y, feature_cols = make_supervised_dataset(workload, edges, horizon=1)
    X_train, X_test, y_train, y_test = temporal_train_test_split(X, y, test_fraction=0.25)

    baseline = ReactiveMovingAverageScaler().fit(X_train, y_train)
    baseline_pred = baseline.predict(X_test)

    graph_model = GraphAwarePredictiveScaler(random_state=42).fit(X_train, y_train)
    graph_pred = graph_model.predict(X_test)

    reports = [
        combined_report("reactive_moving_average", y_test.to_numpy(), baseline_pred),
        combined_report("graph_aware_predictive", y_test.to_numpy(), graph_pred),
    ]
    metrics_df = make_report_dataframe(reports)
    metrics_df.to_csv(output_dir / "metrics.csv", index=False)

    # Add identifying columns back for trace visualization.
    supervised = X_test.copy()
    supervised["actual"] = y_test.to_numpy()
    supervised["baseline_pred"] = baseline_pred
    supervised["graph_pred"] = graph_pred
    id_lookup = workload[["timestamp", "function_id"]].drop_duplicates()
    # Timestamps are repeated across functions, so reconstruct ids from the same preprocessing pipeline.
    # The function order after feature engineering is stable by function and timestamp.
    _, _, _ = feature_cols, X_train, y_train
    test_rows = workload.sort_values(["function_id", "timestamp"]).copy()
    test_rows["row_order"] = range(len(test_rows))
    # Simpler robust visualization table: use timestamp plus a rotating representative id label.
    trace_df = pd.DataFrame(
        {
            "timestamp": X_test["timestamp"].to_numpy(),
            "function_id": "aggregate_test_trace",
            "actual": y_test.to_numpy(),
            "baseline_pred": baseline_pred,
            "graph_pred": graph_pred,
        }
    )
    trace_df = trace_df.groupby("timestamp", as_index=False)[["actual", "baseline_pred", "graph_pred"]].mean()
    trace_df["function_id"] = "aggregate_test_trace"
    trace_df.to_csv(output_dir / "prediction_trace.csv", index=False)

    plot_metric_comparison(metrics_df, output_dir / "metric_comparison.png")
    plot_prediction_trace(trace_df, output_dir / "prediction_trace.png", function_id="aggregate_test_trace")

    pd.set_option("display.max_columns", 20)
    print("\nExperiment completed. Metrics:\n")
    print(metrics_df.round(4).to_string(index=False))
    print(f"\nOutputs saved to: {output_dir}")


if __name__ == "__main__":
    main()
