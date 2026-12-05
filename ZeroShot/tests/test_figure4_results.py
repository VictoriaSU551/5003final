import importlib.util
import json
from pathlib import Path

import pytest


def module():
    path = Path(__file__).resolve().parents[1] / 'figure4_results.py'
    assert path.exists(), 'Figure 4 independent reader is missing'
    spec = importlib.util.spec_from_file_location('figure4_results', path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def test_entire_database_requires_both_cards_three_seeds_and_baseline():
    m = module()
    gnn = {f'{db}_{mode}_s{s}' for db in ('airline', 'imdb') for mode in ('deepdb', 'exact') for s in range(3)}
    baseline = {f'main_{db}_s{s}' for db in ('airline', 'imdb') for s in range(3)}
    assert m.complete_databases(['airline', 'imdb'], gnn, baseline) == ['airline', 'imdb']
    gnn.remove('imdb_exact_s2')
    assert m.complete_databases(['airline', 'imdb'], gnn, baseline) == ['airline']
    baseline.remove('main_airline_s0')
    assert m.complete_databases(['airline', 'imdb'], gnn, baseline) == []


def test_source_contract_rejects_heldout_or_different_order():
    m = module()
    paths = [f'data/db{i}/standard.json' for i in range(19)]
    gnn = dict(held_out_database='imdb', train_paths=paths, seed=1)
    baseline = dict(held_out='imdb', train_paths=paths, seed=1)
    hashes = {p: 'x' for p in paths}
    m.check_source_contract(gnn, baseline, hashes, hashes)
    with pytest.raises(ValueError, match='source'):
        m.check_source_contract(gnn, dict(baseline, train_paths=paths[::-1]), hashes, hashes)
    with pytest.raises(ValueError, match='source'):
        m.check_source_contract(dict(gnn, held_out_database='db0'), dict(baseline, held_out='db0'), hashes, hashes)


def test_baseline_replays_cost_coefficient_clip_and_plan_identity():
    m = module()
    model = dict(slope=2., intercept_seconds=-1.)
    expected = [dict(cost=1., seconds=1., plan_sha256='a'*64), dict(cost=0., seconds=2., plan_sha256='b'*64)]
    rows = [dict(sample_index='0', optimizer_cost='1', runtime_seconds='1', raw_predicted_seconds='1',
                 predicted_seconds='1', was_clipped='0', q_error='1', plan_sha256='a'*64),
            dict(sample_index='1', optimizer_cost='0', runtime_seconds='2', raw_predicted_seconds='-1',
                 predicted_seconds='0.000001', was_clipped='1', q_error='2000000', plan_sha256='b'*64)]
    value = m.audit_baseline_rows(rows, expected, model, 1e-6)
    assert value['clipped_predictions'] == 1
    assert value['median_q_error'] == 1000000.5
    rows[0]['optimizer_cost'] = '2'
    with pytest.raises(ValueError, match='identity'):
        m.audit_baseline_rows(rows, expected, model, 1e-6)
    rows[0]['optimizer_cost'] = '1'
    rows[0]['plan_sha256'] = 'b'*64
    with pytest.raises(ValueError, match='identity'):
        m.audit_baseline_rows(rows, expected, model, 1e-6)


def test_baseline_duplicate_ids_fail():
    m = module()
    with pytest.raises(ValueError, match='coverage'):
        m.audit_baseline_rows([{'sample_index':'0'}, {'sample_index':'0'}], [{}, {}], {}, 1e-6)


def test_seed_metrics_never_pool_databases():
    m = module()
    rows = [dict(database=db, method='gnn_deepdb', seed=s, queries=5000, median_q_error=v,
                 p95_q_error=v, max_q_error=v, clipped_predictions=0)
            for db, values in [('airline', [1., 2., 3.]), ('imdb', [10., 20., 30.])]
            for s, v in enumerate(values)]
    result = m.aggregate(rows)
    assert [r['median_q_error_mean'] for r in result] == [2., 20.]
    with pytest.raises(ValueError, match='seeds'):
        m.aggregate(rows[:-1])


def test_verify_uses_saved_databases_when_new_models_arrive(tmp_path, monkeypatch):
    m = module()
    data = dict(included_databases=['airline'], pending_databases=['imdb'], per_seed=[{}], full_paper_reproduction=False)
    path = tmp_path/'analysis.json'
    path.write_text(json.dumps(data))
    (tmp_path/'verification.json').write_text(json.dumps(dict(evidence_sha256={}, output_sha256={'analysis.json':m.sha256(path)})))
    calls = []
    def collect(*, databases=None):
        calls.append(databases)
        return data, None
    monkeypatch.setattr(m, 'collect', collect)
    assert m.verify(tmp_path)['status'] == 'PASS'
    assert calls == [['airline']]
    path.write_text('{}')
    with pytest.raises(ValueError, match='Changed'):
        m.verify(tmp_path)
