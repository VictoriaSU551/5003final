"""Safety contracts for the full queue; these fixtures never train a model."""
import csv
import importlib.util
import json
import sys
from pathlib import Path

import pytest


def module():
    path = Path(__file__).resolve().parents[1] / 'full_reproduction.py'
    assert path.is_file(), 'Full reproduction runner is not implemented'
    spec = importlib.util.spec_from_file_location('full_reproduction', path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


@pytest.fixture
def project(tmp_path):
    f = module()
    (tmp_path / 'models').mkdir()
    (tmp_path / 'models' / 'example.py').write_text('x = 1\n')
    (tmp_path / 'train.py').write_text("raise RuntimeError('fixture training failure')\n")
    (tmp_path / 'full_reproduction.py').write_text('# fixture runner\n')
    (tmp_path / 'full_reproduction_safety.py').write_text('# fixture safety helper\n')
    config_dir = tmp_path / 'setup' / 'tuned_hyperparameters'
    config_dir.mkdir(parents=True)
    for config in f.CONFIGS.values():
        (config_dir / config).write_text('{}')
    for db in f.DATABASES:
        folder = tmp_path / 'data' / 'runs' / 'deepdb_augmented' / db
        folder.mkdir(parents=True)
        for workload in f.TEST_WORKLOADS if db == 'imdb' else f.TRAIN_WORKLOADS:
            (folder / workload).write_text(json.dumps({'parsed_plans': [
                {'plan_runtime': 1000, 'plan_parameters': {'act_card': 1, 'op_name': 'Scan'}}]}))
    return f, tmp_path


def test_plan_has_180_disjoint_unsampled_jobs(project):
    f, root = project
    manifest = f.ensure_manifest(root, threads=2)
    assert len(manifest['jobs']) == 180
    for job in manifest['jobs']:
        assert len(job['train_databases']) == 19
        assert job['held_out_database'] not in job['train_databases']
        assert len(job['train_paths']) == 38
        assert not set(job['train_paths']) & set(job['test_paths'])
        assert len(job['test_paths']) == (14 if job['held_out_database'] == 'imdb' else 2)
        assert all(path.startswith('data/runs/deepdb_augmented/') for path in job['train_paths'])
    assert {job['seed'] for job in manifest['jobs']} == {0, 1, 2}
    assert manifest['protocol']['target_epochs'] == 200
    assert manifest['protocol']['limit_queries'] is None


@pytest.mark.parametrize('kind', ['source', 'input', 'config', 'runtime'])
def test_binding_rejects_changed_prerequisites(project, kind):
    f, root = project
    manifest = f.ensure_manifest(root, threads=2)
    targets = {'source': root / 'models/example.py',
               'input': root / manifest['jobs'][0]['train_paths'][0],
               'config': root / 'setup/tuned_hyperparameters' / f.CONFIGS['postgres']}
    if kind == 'runtime':
        with pytest.raises(ValueError, match='binding|changed'):
            f.ensure_manifest(root, threads=3)
    else:
        with targets[kind].open('a') as stream:
            stream.write(' ')
        with pytest.raises(ValueError, match='binding|changed'):
            f.ensure_manifest(root, threads=2)


def test_stop_after_never_changes_200_epoch_budget(project):
    f, root = project
    manifest = f.ensure_manifest(root, threads=2)
    command = f.training_command(root, manifest, manifest['jobs'][0], stop_after_epochs=1)
    assert command[command.index('--max_no_epochs') + 1] == '200'
    assert command[command.index('--stop_after_epochs') + 1] == '1'
    assert '--limit_queries' not in command


def test_loader_configuration_is_bound_and_reaches_training_command(project):
    f, root = project
    manifest = f.ensure_manifest(root, threads=1, num_workers=2, plan_cache='mmap')
    runtime = manifest['runtime']
    assert runtime['plan_cache_scheme'] == 'source_pickle_mmap_v1'
    assert runtime['persistent_workers'] is False
    assert runtime['worker_dgl_threads'] == runtime['worker_torch_threads'] == 1
    command = f.training_command(root, manifest, manifest['jobs'][0])
    assert command[command.index('--num_workers') + 1] == '2'
    assert command[command.index('--prefetch_factor') + 1] == '1'
    assert Path(command[command.index('--plan_cache_dir') + 1]) == f.output_root(root) / 'plan_cache'
    for altered in ({'num_workers': 1, 'plan_cache': 'mmap'},
                    {'num_workers': 2, 'plan_cache': 'none'},
                    {'num_workers': 2, 'plan_cache': 'mmap', 'prefetch_factor': 2}):
        with pytest.raises(ValueError, match='binding changed'):
            f.ensure_manifest(root, threads=1, **altered)


def test_subprocess_failure_never_marks_job_complete_and_can_retry(project):
    f, root = project
    manifest = f.ensure_manifest(root, threads=2)
    job = manifest['jobs'][0]
    for attempt in (1, 2):
        with pytest.raises(Exception, match='exit|training failure|returned non-zero'):
            f.run_job(root, manifest, job)
        state = json.loads((f.job_directory(root, job) / 'state.json').read_text())
        assert state['status'] == 'FAILED'
        assert state['attempt'] == attempt
        assert not (f.job_directory(root, job) / 'verification.json').exists()


def test_feature_statistics_equal_upstream_numeric_values(tmp_path):
    f = module()
    from models.preprocessing.feature_statistics import gather_feature_statistics
    paths = []
    for i, values in enumerate(([1, 2, 2], [10, 20])):
        path = tmp_path / f'{i}.json'
        path.write_text(json.dumps({'plans': [{'act_card': v, 'op_name': 'Scan' if v < 10 else 'Join'}
                                            for v in values]}))
        paths.append(path)
    expected = tmp_path / 'upstream.json'
    actual = tmp_path / 'streaming.json'
    gather_feature_statistics([str(p) for p in paths], str(expected))
    f.gather_statistics(paths, actual)
    a, b = json.loads(expected.read_text()), json.loads(actual.read_text())
    assert a['act_card'] == b['act_card']
    assert set(a['op_name']['value_dict']) == set(b['op_name']['value_dict'])
    assert b['op_name']['value_dict'] == {'Join': 0, 'Scan': 1}


def test_incomplete_checkpoint_cannot_be_verified(project):
    f, root = project
    manifest = f.ensure_manifest(root, threads=2)
    with pytest.raises((ValueError, FileNotFoundError), match='checkpoint|model.pt'):
        f.verify_job(root, manifest, manifest['jobs'][0])


def test_existing_unbound_checkpoint_refused(project):
    f, root = project
    manifest = f.ensure_manifest(root, threads=2)
    job = manifest['jobs'][0]
    run = f.job_directory(root, job)
    run.mkdir(parents=True)
    (run / 'model.pt').write_bytes(b'untrusted')
    with pytest.raises(ValueError, match='binding|unbound'):
        f.run_job(root, manifest, job)


def test_receipt_does_not_hide_corrupt_artifact(tmp_path):
    f = module()
    run = tmp_path / 'run'
    run.mkdir()
    artifact = run / 'model.pt'
    artifact.write_bytes(b'original')
    receipt = {'artifacts': {'model.pt': f.sha256(artifact)}}
    f.check_artifacts(run, receipt)
    artifact.write_bytes(b'changed')
    with pytest.raises(ValueError, match='artifact|changed'):
        f.check_artifacts(run, receipt)


def test_statistics_exclude_held_out_values(project):
    f, root = project
    held_out = root / 'data/runs/deepdb_augmented/imdb' / f.TRAIN_WORKLOADS[0]
    held_out.write_text(json.dumps({'parsed_plans': [{'act_card': 999, 'op_name': 'TestOnly'}]}))
    manifest = f.ensure_manifest(root, threads=2)
    job = manifest['jobs'][0]
    stats = json.loads(f.prepare_statistics(root, manifest, job).read_text())
    assert stats['act_card']['max'] == 1
    assert stats['op_name']['value_dict'] == {'Scan': 0}


def test_checkpoint_pause_resumes_without_false_completion(project):
    f, root = project
    # Replace only the expensive external training process with a fixture which
    # reads and writes real checkpoint, CSV and normalizer files and consumes the
    # same budget arguments. Queue logic, binding, statistics and disk I/O remain real.
    (root / 'train.py').write_text('''
import argparse, csv, pathlib, torch, joblib
p = argparse.ArgumentParser()
p.add_argument('--target')
p.add_argument('--max_no_epochs', type=int)
p.add_argument('--stop_after_epochs', type=int)
a, _ = p.parse_known_args()
assert a.max_no_epochs == 200 and a.stop_after_epochs == 1
run = pathlib.Path(a.target)
previous = torch.load(run / 'model.pt', weights_only=False) if (run / 'model.pt').exists() else None
epoch = previous['epoch'] + 1 if previous else 0
torch.save({'model': {}, 'optimizer': {}, 'epoch': epoch, 'epochs_wo_improvement': 0,
            'finished': False, 'val_median_q_error_50_best_model': {}}, run / 'model.pt')
with (run / 'model.csv').open('w', newline='') as stream:
    writer = csv.DictWriter(stream, fieldnames=['epoch'])
    writer.writeheader()
    writer.writerows({'epoch': n} for n in range(epoch + 1))
joblib.dump(None, run / 'model_label_norm.pkl')
''')
    manifest = f.ensure_manifest(root, threads=2, num_workers=2, plan_cache='mmap')
    job = manifest['jobs'][0]
    for expected in (1, 2):
        state = f.run_job(root, manifest, job, stop_after_epochs=1)
        assert state['status'] == 'PARTIAL'
        assert state['checkpoint']['epochs_completed'] == expected
        assert not state['checkpoint']['finished']
        assert not (f.job_directory(root, job) / 'verification.json').exists()
    assert not list(f.job_directory(root, job).glob('test_model_*.csv'))


def test_checkpoint_cannot_claim_finished_at_short_budget(tmp_path):
    f = module()
    import joblib
    import torch
    torch.save({'model': {}, 'optimizer': {}, 'epoch': 0, 'epochs_wo_improvement': 0,
                'finished': True, 'val_median_q_error_50_best_model': {}}, tmp_path / 'model.pt')
    (tmp_path / 'model.csv').write_text('epoch\n0\n')
    joblib.dump(None, tmp_path / 'model_label_norm.pkl')
    with pytest.raises(ValueError, match='bound budget'):
        f.checkpoint_status(tmp_path)


def test_queue_lock_prevents_second_writer(tmp_path):
    f = module()
    with f.queue_lock(tmp_path):
        with pytest.raises(RuntimeError, match='queue is running'):
            with f.queue_lock(tmp_path):
                pytest.fail('A second queue acquired the lock')


def test_run_rechecks_files_after_manifest_was_loaded(project):
    f, root = project
    manifest = f.ensure_manifest(root, threads=2)
    (root / 'models/example.py').write_text('x = 2\n')
    with pytest.raises(ValueError, match='binding changed'):
        f.run_job(root, manifest, manifest['jobs'][0])


def test_reload_uses_same_worker_lock_as_training(project):
    f, root = project
    manifest = f.ensure_manifest(root, threads=2)
    job = manifest['jobs'][0]
    for target in (None, f.job_directory(root, job) / 'reload.1'):
        command = f.training_command(root, manifest, job, target=target, skip_train=bool(target))
        assert command[command.index('--job_lock_dir') + 1] == str(f.job_directory(root, job))


def test_live_worker_rejected_before_controller_state_changes(project):
    from full_reproduction_safety import training_job_lock
    f, root = project
    manifest = f.ensure_manifest(root, threads=2)
    job = manifest['jobs'][0]
    run = f.job_directory(root, job)
    with training_job_lock(run):
        with pytest.raises(RuntimeError, match='training worker'):
            f.run_job(root, manifest, job)
    assert not (run / 'state.json').exists()
    assert not (run / 'binding.json').exists()


def test_cuda_binding_records_actual_device_and_custom_dgl_binary(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import torch
    import dgl._ffi.base as dgl_base
    f = module()
    binary = tmp_path / 'dgl.dll'
    binary.write_bytes(b'first custom build')
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'get_device_properties',
                        lambda device: SimpleNamespace(name='Test GPU', major=8, minor=6, total_memory=8 * 1024**3))
    monkeypatch.setattr(torch.version, 'cuda', '12.4')
    monkeypatch.setattr(dgl_base, '_LIB', SimpleNamespace(_name=str(binary)))
    binding = f.runtime_binding(4, 'cuda:0')
    assert binding['cuda']['device_name'] == 'Test GPU'
    assert binding['cuda']['compute_capability'] == [8, 6]
    assert binding['cuda']['torch_cuda_runtime'] == '12.4'
    assert binding['cuda']['matmul_allow_tf32'] is False
    assert binding['cuda']['cudnn_allow_tf32'] is False
    assert binding['torch_num_interop_threads'] == 1
    old_digest = binding['cuda']['dgl_core_binary']['sha256']
    binary.write_bytes(b'different build, same package version')
    assert f.runtime_binding(4, 'cuda:0')['cuda']['dgl_core_binary']['sha256'] != old_digest


def test_cuda_binding_rejects_unavailable_accelerator(monkeypatch):
    import torch
    f = module()
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    with pytest.raises(RuntimeError, match='CUDA'):
        f.runtime_binding(4, 'cuda:0')


def test_receiver_optimization_is_part_of_runtime_binding(monkeypatch):
    f = module()
    monkeypatch.setenv('ZEROSHOT_RECEIVER_CACHE', '0')
    off = f.runtime_binding(1, 'cpu')
    monkeypatch.setenv('ZEROSHOT_RECEIVER_CACHE', '1')
    on = f.runtime_binding(1, 'cpu')
    assert off['receiver_cache'] is False
    assert on['receiver_cache'] is True
    monkeypatch.setenv('ZEROSHOT_RECEIVER_CACHE', 'invalid')
    with pytest.raises(ValueError, match='ZEROSHOT_RECEIVER_CACHE'):
        f.runtime_binding(1, 'cpu')
