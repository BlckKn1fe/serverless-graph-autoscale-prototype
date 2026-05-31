"""Synthetic workload generator for serverless function dependency graphs.

The generator creates a small directed invocation graph and time-series demand
for each function. A downstream function can inherit demand from upstream callers,
which makes dependency-aware prediction useful without requiring a heavy GNN
framework.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class GeneratorConfig:
    """Configuration for the synthetic serverless workload."""

    n_functions: int = 18
    n_steps: int = 420
    random_seed: int = 42
    edge_probability: float = 0.16
    spike_probability: float = 0.035


def _make_dag_adjacency(config: GeneratorConfig, rng: np.random.Generator) -> np.ndarray:
    """Create a directed acyclic invocation graph.

    Edges point from caller i to callee j. The upper-triangular construction keeps
    propagation interpretable and prevents circular demand amplification.
    """
    n = config.n_functions
    adjacency = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < config.edge_probability:
                adjacency[i, j] = rng.uniform(0.05, 0.35)

    # Ensure the graph is not empty and has several dependency chains.
    for i in range(0, n - 1, 3):
        adjacency[i, i + 1] = max(adjacency[i, i + 1], rng.uniform(0.15, 0.32))
    return adjacency


def generate_serverless_workload(config: GeneratorConfig = GeneratorConfig()) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Generate invocation demand and a function dependency graph.

    Returns:
        workload_df: Long table with timestamp, function_id, invocations, latency,
            memory_mb, cold_start_rate, and provider-like metadata.
        edges_df: Directed weighted edges between functions.
    """
    rng = np.random.default_rng(config.random_seed)
    n, t_steps = config.n_functions, config.n_steps
    adjacency = _make_dag_adjacency(config, rng)

    base_rate = rng.uniform(25, 180, size=n)
    memory = rng.choice([128, 256, 512, 1024], size=n, p=[0.25, 0.35, 0.25, 0.15])
    providers = rng.choice(["aws", "azure", "gcp"], size=n, p=[0.45, 0.3, 0.25])
    criticality = rng.choice(["low", "medium", "high"], size=n, p=[0.35, 0.45, 0.20])

    demand = np.zeros((t_steps, n), dtype=float)
    spike_state = np.zeros(n, dtype=float)

    for step in range(t_steps):
        hour = step % 24
        daily = 1.0 + 0.25 * np.sin(2 * np.pi * hour / 24.0)
        weekly = 1.0 + 0.10 * np.sin(2 * np.pi * step / 168.0)
        noise = rng.normal(0, 8, size=n)

        # Sudden events imitate promotion bursts, downstream fan-out, or API storms.
        new_spikes = rng.random(n) < config.spike_probability
        spike_state = spike_state * rng.uniform(0.70, 0.90, size=n) + new_spikes * rng.uniform(90, 260, size=n)

        direct = np.maximum(0, base_rate * daily * weekly + noise + spike_state)
        propagated = direct.copy()
        # Dependency propagation approximates function-level invocation coupling.
        for _ in range(2):
            propagated = direct + propagated @ adjacency
        demand[step] = np.maximum(0, propagated)

    rows = []
    for step in range(t_steps):
        for fid in range(n):
            inv = demand[step, fid]
            cold_start_rate = np.clip(0.02 + 0.0009 * max(0, inv - base_rate[fid]) + rng.normal(0, 0.01), 0, 0.60)
            latency = 35 + 0.025 * inv + 75 * cold_start_rate + rng.normal(0, 6)
            rows.append(
                {
                    "timestamp": step,
                    "function_id": f"fn_{fid:02d}",
                    "invocations": float(inv),
                    "latency_ms": float(max(5, latency)),
                    "memory_mb": int(memory[fid]),
                    "provider": providers[fid],
                    "criticality": criticality[fid],
                    "cold_start_rate": float(cold_start_rate),
                }
            )

    edge_rows = []
    for i in range(n):
        for j in range(n):
            if adjacency[i, j] > 0:
                edge_rows.append({"source": f"fn_{i:02d}", "target": f"fn_{j:02d}", "weight": float(adjacency[i, j])})

    return pd.DataFrame(rows), pd.DataFrame(edge_rows)


def save_generated_data(output_dir: str | Path = "data", config: GeneratorConfig = GeneratorConfig()) -> None:
    """Generate and save workload and graph CSV files."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    workload, edges = generate_serverless_workload(config)
    workload.to_csv(out / "serverless_workload.csv", index=False)
    edges.to_csv(out / "function_edges.csv", index=False)


if __name__ == "__main__":
    save_generated_data()
