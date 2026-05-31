"""Feature engineering utilities for serverless autoscaling experiments."""

from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add cyclical hour and week features."""
    out = df.copy()
    out["hour"] = out["timestamp"] % 24
    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24)
    out["week_sin"] = np.sin(2 * np.pi * out["timestamp"] / 168)
    out["week_cos"] = np.cos(2 * np.pi * out["timestamp"] / 168)
    return out


def add_lag_features(df: pd.DataFrame, lags: tuple[int, ...] = (1, 2, 3, 6, 12)) -> pd.DataFrame:
    """Add function-level lag features for invocations and latency."""
    out = df.sort_values(["function_id", "timestamp"]).copy()
    for lag in lags:
        out[f"inv_lag_{lag}"] = out.groupby("function_id")["invocations"].shift(lag)
        out[f"latency_lag_{lag}"] = out.groupby("function_id")["latency_ms"].shift(lag)
    return out


def add_graph_features(df: pd.DataFrame, edges: pd.DataFrame) -> pd.DataFrame:
    """Add dependency-aware neighborhood demand features.

    For each target function at each timestamp, this computes weighted upstream
    demand and a simple fan-in/fan-out structural descriptor. These features are a
    lightweight proxy for a graph neural network message-passing layer.
    """
    out = df.copy()
    if edges.empty:
        out["upstream_invocations"] = 0.0
        out["weighted_fanin"] = 0.0
        out["fanout"] = 0.0
        return out

    inv = out[["timestamp", "function_id", "invocations"]].rename(
        columns={"function_id": "source", "invocations": "source_invocations"}
    )
    upstream = edges.merge(inv, on="source", how="left")
    upstream["weighted_source_invocations"] = upstream["weight"] * upstream["source_invocations"]
    agg = (
        upstream.groupby(["timestamp", "target"], as_index=False)["weighted_source_invocations"]
        .sum()
        .rename(columns={"target": "function_id", "weighted_source_invocations": "upstream_invocations"})
    )
    out = out.merge(agg, on=["timestamp", "function_id"], how="left")
    out["upstream_invocations"] = out["upstream_invocations"].fillna(0.0)

    fanin = edges.groupby("target")["weight"].sum().rename("weighted_fanin")
    fanout = edges.groupby("source")["target"].count().rename("fanout")
    out = out.merge(fanin, left_on="function_id", right_index=True, how="left")
    out = out.merge(fanout, left_on="function_id", right_index=True, how="left")
    out[["weighted_fanin", "fanout"]] = out[["weighted_fanin", "fanout"]].fillna(0.0)
    return out


def make_supervised_dataset(
    workload: pd.DataFrame,
    edges: pd.DataFrame,
    horizon: int = 1,
) -> Tuple[pd.DataFrame, pd.Series, list[str]]:
    """Create a supervised table for next-step invocation prediction."""
    df = add_time_features(workload)
    df = add_lag_features(df)
    df = add_graph_features(df, edges)
    df = df.sort_values(["function_id", "timestamp"])
    df["target_invocations"] = df.groupby("function_id")["invocations"].shift(-horizon)
    df = pd.get_dummies(df, columns=["provider", "criticality"], drop_first=False)
    df = df.dropna().reset_index(drop=True)

    exclude = {"target_invocations", "function_id"}
    feature_cols = [c for c in df.columns if c not in exclude and pd.api.types.is_numeric_dtype(df[c])]
    return df[feature_cols], df["target_invocations"], feature_cols


def temporal_train_test_split(
    X: pd.DataFrame, y: pd.Series, test_fraction: float = 0.25
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split by timestamp to avoid leakage from future workload periods."""
    cutoff = X["timestamp"].quantile(1 - test_fraction)
    train_mask = X["timestamp"] <= cutoff
    return X[train_mask], X[~train_mask], y[train_mask], y[~train_mask]
