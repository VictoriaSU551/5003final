import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest


def baseline():
    path = Path(__file__).resolve().parents[1] / 'scaled_optimizer_baseline.py'
    assert path.exists(), 'Scaled optimizer baseline is not implemented'
    spec = importlib.util.spec_from_file_location('scaled_optimizer_baseline', path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def test_fit_uses_only_selected_training_labels():
    b = baseline()
    x = np.arange(1., 11.)
    y = 2 + 3 * x
    train = np.array([0, 2, 4, 6, 8])
    first = b.fit_ols(x[train], y[train], intercept=True)
    y[[1, 3, 5, 7, 9]] = 1e20
    second = b.fit_ols(x[train], y[train], intercept=True)
    assert first == second
    assert first['slope'] == pytest.approx(3)
    assert first['intercept_seconds'] == pytest.approx(2)


def test_no_intercept_sensitivity_and_fixed_floor():
    b = baseline()
    model = b.fit_ols(np.array([1., 2., 3.]), np.array([2., 4., 6.]), intercept=False)
    assert model['slope'] == pytest.approx(2)
    assert model['intercept_seconds'] == 0
    raw, prediction, clipped = b.predict({'slope': 1., 'intercept_seconds': -2.}, np.array([0., 2., 4.]))
    np.testing.assert_array_equal(raw, [-2., 0., 2.])
    np.testing.assert_array_equal(prediction, [1e-6, 1e-6, 2.])
    assert clipped.tolist() == [True, True, False]


def test_split_matches_existing_upstream_shuffle():
    b = baseline()
    np.random.seed(2)
    reference = list(range(100))
    np.random.shuffle(reference)
    training, validation = b.split_indices(100, 2)
    assert training.tolist() == reference[:85]
    assert validation.tolist() == reference[85:]
    assert not set(training) & set(validation)


def test_main_and_figure6_source_test_identity_is_disjoint():
    b = baseline()
    jobs = b.make_jobs()
    assert len(jobs) == 63
    for job in jobs:
        assert len(job['train_paths']) == 38
        assert not set(job['train_paths']) & set(job['test_paths'])
        assert all(Path(path).parent.name not in {job['held_out'], 'imdb_full'} for path in job['train_paths'])
        if job['scope'] == 'figure6':
            assert job['test_paths'] == ['data/runs/parsed_plans/imdb_full/job_full_c8220.json']
            assert Path(job['train_paths'][0]).name == 'complex_workload_200k_s1_c8220.json'
        else:
            assert len(job['test_paths']) == (14 if job['held_out'] == 'imdb' else 2)
            assert Path(job['train_paths'][0]).name == 'index_workload_100k_s2_c8220.json'


def test_extraction_uses_root_estimated_cost_and_millisecond_conversion(tmp_path):
    b = baseline()
    path = tmp_path / 'input.json'
    path.write_text(json.dumps({'parsed_plans': [{'plan_runtime': 1200,
        'plan_parameters': {'est_cost': 10}, 'children': [{'plan_parameters': {'est_cost': 999}}]}]}))
    value = b.extract(path)
    assert value['cost'].tolist() == [10]
    assert value['seconds'].tolist() == [1.2]
    assert len(value['plan_sha256'][0]) == 64


def test_verifier_rejects_altered_saved_predictions(tmp_path):
    b = baseline()
    sample = {'cost': np.array([1., 2.]), 'seconds': np.array([1., 4.]),
              'plan_sha256': np.array(['a' * 64, 'b' * 64])}
    model = {'slope': 2., 'intercept_seconds': 0.}
    path = tmp_path / 'predictions.csv'
    b.write_predictions(path, sample, model)
    metrics = b.verify_prediction_file(path, sample, model)
    assert metrics['median_q_error'] == 1.5
    content = path.read_text().replace('2.0,2.0,2.0', '2.0,3.0,2.0')
    if content == path.read_text():
        lines = path.read_text().splitlines()
        fields = lines[1].split(',')
        fields[5] = '999'
        lines[1] = ','.join(fields)
        content = '\n'.join(lines) + '\n'
    path.write_text(content)
    with pytest.raises((AssertionError, ValueError)):
        b.verify_prediction_file(path, sample, model)
