"""Basic smoke tests for the research prototype."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baseline import ReactiveMovingAverageScaler
from src.data_generator import GeneratorConfig, generate_serverless_workload
from src.model import GraphAwarePredictiveScaler
from src.preprocessing import make_supervised_dataset, temporal_train_test_split


def test_data_generation_nonempty():
    workload, edges = generate_serverless_workload(GeneratorConfig(n_functions=8, n_steps=80, random_seed=7))
    assert not workload.empty
    assert {"timestamp", "function_id", "invocations", "latency_ms"}.issubset(workload.columns)
    assert {"source", "target", "weight"}.issubset(edges.columns)


def test_models_predict_expected_length():
    workload, edges = generate_serverless_workload(GeneratorConfig(n_functions=8, n_steps=100, random_seed=9))
    X, y, _ = make_supervised_dataset(workload, edges)
    X_train, X_test, y_train, _ = temporal_train_test_split(X, y)

    baseline = ReactiveMovingAverageScaler().fit(X_train, y_train)
    improved = GraphAwarePredictiveScaler(random_state=9).fit(X_train, y_train)

    assert len(baseline.predict(X_test)) == len(X_test)
    assert len(improved.predict(X_test)) == len(X_test)
