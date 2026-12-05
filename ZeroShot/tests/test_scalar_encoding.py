import numpy as np
from sklearn.preprocessing import RobustScaler

from models.dataset.plan_graph_batching.postgres_plan_batching import encode


def test_numeric_encoding_is_identical_without_per_value_sklearn_validation(monkeypatch):
    scaler = RobustScaler().fit(np.array([-1e12, -2, 0, 0.01, 3, 1e10]).reshape(-1, 1))
    values = [-1e15, -1, 0, 0.125, 1, 98234782.123, 1e20]
    expected = [scaler.transform(np.array([[v]])).item() for v in values]
    stats = {'x': {'type': 'numeric', 'scaler': scaler}}
    def no_per_value_transform(*args, **kwargs):
        raise AssertionError('Per-value sklearn validation is too expensive for full-data training')
    monkeypatch.setattr(scaler, 'transform', no_per_value_transform)
    actual = [encode('x', {'x': v}, stats) for v in values]
    np.testing.assert_array_equal(actual, expected)


def test_constant_feature_scaling_and_missing_actual_cardinality():
    scaler = RobustScaler().fit(np.array([3., 3., 3.]).reshape(-1, 1))
    stats = {'act_card': {'type': 'numeric', 'scaler': scaler}}
    assert encode('act_card', {}, stats) == scaler.transform([[0]]).item()
