"""Visualization helpers for experiment outputs."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_metric_comparison(metrics_df: pd.DataFrame, output_path: str | Path) -> None:
    """Save a bar chart comparing key metrics for the two methods."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    key_metrics = ["mae", "rmse", "underprovision_rate", "mean_excess_capacity"]
    plot_df = metrics_df.set_index("method")[key_metrics]
    ax = plot_df.plot(kind="bar", figsize=(10, 5), rot=0)
    ax.set_title("Reactive baseline vs graph-aware predictive autoscaling")
    ax.set_ylabel("Metric value")
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def plot_prediction_trace(trace_df: pd.DataFrame, output_path: str | Path, function_id: str | None = None) -> None:
    """Save a time-series comparison for one representative function."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    data = trace_df.copy()
    if function_id is None:
        function_id = data["function_id"].iloc[0]
    data = data[data["function_id"] == function_id].sort_values("timestamp").tail(90)
    ax = data.plot(x="timestamp", y=["actual", "baseline_pred", "graph_pred"], figsize=(10, 5))
    ax.set_title(f"Next-step invocation forecast for {function_id}")
    ax.set_xlabel("Time step")
    ax.set_ylabel("Invocations")
    ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()
