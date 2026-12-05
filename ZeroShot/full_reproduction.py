"""Bound, resumable leave-one-database-out queue for the official ZeroShot data.

This covers the corrected-implementation main zero-shot experiment, not every
baseline/ablation in the paper. Seeds 0/1/2 are our repeatability protocol, not author
seeds. ``plan`` and ``status`` never train; only ``run`` launches training.
All generated files live in output/full_reproduction. Raw inputs are read-only.
"""
import argparse
import ast
from array import array
from collections import Counter
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

from full_reproduction_safety import assert_job_unlocked, load_training_checkpoint

ROOT = Path(__file__).resolve().parent
DATABASES = ['airline', 'ssb', 'tpc_h', 'walmart', 'financial', 'basketball', 'accidents',
             'movielens', 'baseball', 'hepatitis', 'tournament', 'credit', 'employee',
             'consumer', 'geneea', 'genome', 'carcinogenesis', 'seznam', 'fhnk', 'imdb']
TRAIN_WORKLOADS = ['index_workload_100k_s2_c8220.json', 'workload_100k_s1_c8220.json']
MAIN_TEST_WORKLOADS = TRAIN_WORKLOADS + ['synthetic_c8220.json', 'scale_c8220.json', 'job-light_c8220.json']
UPDATE_TEST_WORKLOADS = [f'{workload}_repl_{replica}_c8220.json'
                         for workload in ('synthetic', 'scale', 'job-light') for replica in (1, 2, 3)]
TEST_WORKLOADS = MAIN_TEST_WORKLOADS + UPDATE_TEST_WORKLOADS
CONFIGS = {'postgres': 'tune_est_best_config.json', 'deepdb': 'tune_deepdb_best_config.json',
           'exact': 'tune_best_config.json'}
# Union of the three official featurizations. Other JSON fields (SQL text,
# runtimes, query IDs) are not consumed as model features.
FEATURES = {'act_card', 'est_card', 'dd_est_card', 'est_width', 'workers_planned', 'op_name',
            'act_children_card', 'est_children_card', 'dd_est_children_card', 'operator',
            'literal_feature', 'avg_width', 'correlation', 'data_type', 'n_distinct',
            'null_frac', 'aggregation', 'reltuples', 'relpages'}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(temporary, path)


def output_root(root):
    return Path(root) / 'output' / 'full_reproduction'


def job_directory(root, job):
    return output_root(root) / 'jobs' / job['id']


def now():
    return datetime.now(timezone.utc).isoformat()


def source_hashes(root):
    paths = [root / 'train.py', root / 'full_reproduction.py', root / 'full_reproduction_safety.py']
    for directory in ('models', 'cross_db_benchmark'):
        paths.extend((root / directory).rglob('*.py'))
    return {p.relative_to(root).as_posix(): sha256(p) for p in sorted(paths)}


def runtime_binding(threads, device, num_workers=0, plan_cache='none', prefetch_factor=1):
    if num_workers not in (0, 1, 2) or prefetch_factor < 1 or plan_cache not in ('none', 'mmap'):
        raise ValueError('Invalid loader runtime configuration')
    receiver_cache = os.environ.get('ZEROSHOT_RECEIVER_CACHE', '0')
    if receiver_cache not in ('0', '1'):
        raise ValueError('ZEROSHOT_RECEIVER_CACHE must be 0 or 1')
    versions = {}
    for package in ('torch', 'dgl', 'numpy', 'scipy', 'scikit-learn', 'optuna', 'joblib', 'pandas'):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    binding = {'python': platform.python_version(), 'python_executable': sys.executable,
               'packages': versions, 'threads': threads, 'device': device, 'num_workers': num_workers,
               'torch_num_interop_threads': 1, 'receiver_cache': receiver_cache == '1',
               'plan_cache': plan_cache, 'plan_cache_scheme': 'source_pickle_mmap_v1' if plan_cache == 'mmap' else None,
               'prefetch_factor': prefetch_factor, 'persistent_workers': False,
               'worker_torch_threads': 1, 'worker_dgl_threads': 1, 'worker_interop_threads': 1}
    if str(device).startswith('cuda'):
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA requested but torch.cuda.is_available() is False')
        # These are the explicit worker settings in train.py, also used by the
        # acceleration benchmark; never bind ambient TF32 defaults as that policy.
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        properties = torch.cuda.get_device_properties(torch.device(device))
        from dgl._ffi.base import _LIB
        binary = Path(_LIB._name).resolve()
        binding['cuda'] = {
            'device_name': properties.name,
            'compute_capability': [properties.major, properties.minor],
            'total_memory_bytes': properties.total_memory,
            'torch_cuda_runtime': torch.version.cuda,
            'matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32,
            'cudnn_allow_tf32': torch.backends.cudnn.allow_tf32,
            'dgl_core_binary': {'path': str(binary), 'sha256': sha256(binary)}}
    return binding


def ensure_manifest(root=ROOT, threads=4, device='cpu', num_workers=0, plan_cache='none', prefetch_factor=1):
    root = Path(root).resolve()
    if threads < 1:
        raise ValueError('threads must be positive')
    workloads = {}
    for database in DATABASES:
        for name in TEST_WORKLOADS if database == 'imdb' else TRAIN_WORKLOADS:
            path = root / 'data/runs/deepdb_augmented' / database / name
            workloads[path.relative_to(root).as_posix()] = sha256(path)
    # Verify extracted files against the download receipt when one is present.
    receipt_path = root / 'data/manifest.json'
    if receipt_path.exists():
        expected = read_json(receipt_path)['deepdb_augmented']['files']
        for path, digest in workloads.items():
            if expected.get(path.removeprefix('data/runs/')) != digest:
                raise ValueError(f'Official input receipt mismatch: {path}')
    protocol = {'target_epochs': 200, 'early_stopping_patience': 20,
                'implementation_track': 'corrected_zero_indegree_message_passing',
                'implementation_note': 'The zero-indegree batch-message bug fix changes original author-code semantics. '
                                       'Old smoke checkpoints cannot be resumed here; original-implementation '
                                       'comparison and other paper experiments remain separate requirements.',
                'early_stopping_semantics': 'upstream: epochs_without_improvement > patience',
                'max_epoch_tuples': 100000, 'validation_fraction': 0.15,
                'limit_queries': None, 'seeds': [0, 1, 2],
                'seed_provenance': 'local repeatability protocol; not the paper authors exact seeds',
                'statistics_scope': '19 source databases, including their validation split; no held-out data',
                'categorical_encoding': 'deterministic sorted category IDs',
                'imdb_update_tests': 'Figure 7 zero-shot data updates: repl_1/2/3 are 2x/4x/8x data; not random seeds',
                'scope': 'corrected-implementation main zero-shot leave-one-database-out experiment; '
                         'not complete paper reproduction'}
    jobs = []
    # IMDB is first to give a useful, directly comparable first formal result.
    for held_out in ['imdb'] + [db for db in DATABASES if db != 'imdb']:
        train_databases = [db for db in DATABASES if db != held_out]
        train_paths = [f'data/runs/deepdb_augmented/{db}/{name}'
                       for db in train_databases for name in TRAIN_WORKLOADS]
        test_paths = [f'data/runs/deepdb_augmented/{held_out}/{name}'
                      for name in TEST_WORKLOADS if held_out == 'imdb' or name in TRAIN_WORKLOADS]
        if set(train_paths) & set(test_paths):
            raise ValueError('Train/test overlap')
        for mode, config in CONFIGS.items():
            for seed in protocol['seeds']:
                jobs.append({'id': f'{held_out}_{mode}_s{seed}', 'held_out_database': held_out,
                             'train_databases': train_databases, 'train_paths': train_paths,
                             'test_paths': test_paths, 'mode': mode, 'seed': seed,
                             'test_scopes': {path: ('figure7_zero_shot_updates' if Path(path).name in UPDATE_TEST_WORKLOADS
                                                   else 'main_zero_shot') for path in test_paths},
                             'config': f'setup/tuned_hyperparameters/{config}'})
    manifest = {'schema_version': 1, 'protocol': protocol, 'jobs': jobs,
                'inputs': workloads, 'source_hashes': source_hashes(root),
                'configs': {f'setup/tuned_hyperparameters/{name}': sha256(root / 'setup/tuned_hyperparameters' / name)
                            for name in CONFIGS.values()},
                'runtime': runtime_binding(threads, device, num_workers, plan_cache, prefetch_factor)}
    manifest['binding_sha256'] = digest_json(manifest)
    target = output_root(root) / 'manifest.json'
    if target.exists():
        if read_json(target) != manifest:
            raise ValueError('Manifest binding changed (source/input/config/runtime); refusing checkpoint reuse. '
                             'Preserve the existing output/full_reproduction evidence before a new protocol.')
    else:
        write_json(target, manifest)
    return manifest


def gather_statistics(paths, target):
    """Same RobustScaler inputs as upstream, with one parsed file resident at a time.

    Numeric values use compact float32 arrays. Only keys consumed by the official
    featurizations are retained. Sorted categorical IDs remove set-order drift.
    """
    import numpy as np
    from sklearn.preprocessing import RobustScaler
    numeric, categorical = {}, {}

    def add(key, value):
        if value is None:
            return
        if isinstance(value, (int, float)):
            if key in categorical:
                raise ValueError(f'Mixed categorical/numeric feature {key}')
            numeric.setdefault(key, array('f')).append(value)
        else:
            if key in numeric:
                raise ValueError(f'Mixed categorical/numeric feature {key}')
            categorical.setdefault(key, set()).add(value)

    def visit(value):
        if isinstance(value, dict):
            for key, child in value.items():
                if not isinstance(child, (list, tuple, dict)):
                    if key in FEATURES:
                        add(key, child)
                elif isinstance(child, (list, tuple)) and child and isinstance(child[0], (int, float, str)):
                    if key in FEATURES:
                        for element in child:
                            add(key, element)
                else:
                    visit(child)
        elif isinstance(value, (list, tuple)):
            for child in value:
                visit(child)

    for path in paths:
        print(f'Feature statistics: {path}', flush=True)
        with Path(path).open(encoding='utf-8') as stream:
            value = json.load(stream)
        visit(value)
        del value
    statistics = {}
    for key, values in numeric.items():
        values = np.frombuffer(values, dtype=np.float32).reshape(-1, 1)
        scaler = RobustScaler().fit(values)
        statistics[key] = {'max': float(values.max()), 'scale': scaler.scale_.item(),
                           'center': scaler.center_.item(), 'type': 'numeric'}
    for key, values in categorical.items():
        values = sorted(values, key=lambda x: (type(x).__name__, str(x)))
        statistics[key] = {'value_dict': {v: i for i, v in enumerate(values)},
                           'no_vals': len(values), 'type': 'categorical'}
    write_json(target, statistics)


def statistics_file(root, job):
    return output_root(root) / 'statistics' / job['held_out_database'] / 'statistics.json'


def prepare_statistics(root, manifest, job):
    target = statistics_file(root, job)
    receipt_path = target.with_name('binding.json')
    binding = {'manifest_sha256': manifest['binding_sha256'], 'train_paths': job['train_paths']}
    if receipt_path.exists():
        receipt = read_json(receipt_path)
        if receipt['binding'] != binding or sha256(target) != receipt['sha256']:
            raise ValueError('Feature statistics binding changed')
    else:
        gather_statistics([root / p for p in job['train_paths']], target)
        write_json(receipt_path, {'binding': binding, 'sha256': sha256(target)})
    return target


def training_command(root, manifest, job, target=None, stop_after_epochs=None, skip_train=False):
    runtime = manifest['runtime']
    command = [sys.executable, '-u', str(root / 'train.py'), '--train_model',
               '--workload_runs', *[str(root / p) for p in job['train_paths']],
               '--test_workload_runs', *[str(root / p) for p in job['test_paths']],
               '--statistics_file', str(statistics_file(root, job)),
               '--target', str(target or job_directory(root, job)), '--filename_model', 'model',
               '--job_lock_dir', str(job_directory(root, job)),
               '--hyperparameter_path', str(root / job['config']), '--max_no_epochs', '200',
               '--max_epoch_tuples', '100000', '--num_workers', str(runtime['num_workers']), '--database', 'postgres',
               '--prefetch_factor', str(runtime['prefetch_factor']),
               '--device', runtime['device'], '--seed', str(job['seed'])]
    if runtime['plan_cache'] == 'mmap':
        command += ['--plan_cache_dir', str(Path(root) / 'output/full_reproduction/plan_cache')]
    if stop_after_epochs is not None:
        if stop_after_epochs < 1:
            raise ValueError('stop_after_epochs must be positive')
        command += ['--stop_after_epochs', str(stop_after_epochs)]
    if skip_train:
        command += ['--skip_train']
    return command


def checkpoint_status(run):
    """Fail closed instead of permitting upstream's broad load-error fallback."""
    import joblib
    run = Path(run)
    checkpoint = run / 'model.pt'
    if not checkpoint.exists():
        if any((run / p).exists() for p in ('model.csv', 'model_label_norm.pkl')):
            raise ValueError('Incomplete checkpoint files; checkpoint model.pt missing')
        return None
    try:
        saved = load_training_checkpoint(checkpoint, map_location='cpu')
        for key in ('model', 'optimizer', 'epoch', 'epochs_wo_improvement', 'finished',
                    'val_median_q_error_50_best_model'):
            if key not in saved:
                raise ValueError(f'Missing checkpoint key {key}')
        with (run / 'model.csv').open(newline='', encoding='utf-8') as stream:
            rows = list(csv.DictReader(stream))
        completed = int(saved['epoch']) + 1
        if completed < 1 or completed > 200 or [int(r['epoch']) for r in rows] != list(range(completed)):
            raise ValueError('Checkpoint epoch/CSV mismatch')
        joblib.load(run / 'model_label_norm.pkl')
        finished = bool(saved['finished'])
        if finished and completed < 200 and saved['epochs_wo_improvement'] <= 20:
            raise ValueError('Checkpoint finished before the bound budget without early stopping')
        return {'epochs_completed': completed, 'finished': finished,
                'epochs_without_improvement': int(saved['epochs_wo_improvement'])}
    except Exception as exc:
        raise ValueError(f'Invalid checkpoint; refusing silent restart: {exc}') from exc


def check_artifacts(run, receipt):
    for relative, digest in receipt['artifacts'].items():
        path = Path(run) / relative
        if not path.is_file() or sha256(path) != digest:
            raise ValueError(f'Verified artifact missing or changed: {relative}')


def prediction_records(path):
    # Full 100k-query list cells exceed csv's default field-size limit.
    csv.field_size_limit(100_000_000)
    with Path(path).open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 1:
        raise ValueError(f'Expected exactly one evaluation row: {path}')
    row = rows[0]
    columns = [ast.literal_eval(row[key]) for key in ('val_sample_idxs', 'val_labels', 'val_preds')]
    if len({len(values) for values in columns}) != 1:
        raise ValueError('Unequal prediction column lengths')
    return row, sorted(zip(*columns))


def verify_job(root, manifest, job, reload_dir=None):
    import numpy as np
    run = job_directory(root, job)
    status = checkpoint_status(run)
    if not status or not status['finished']:
        raise ValueError('No completed checkpoint; cannot verify an unfinished job')
    results = {}
    for relative in job['test_paths']:
        name = Path(relative).stem
        path = run / f'test_model_{name}.csv'
        row, records = prediction_records(path)
        with (root / relative).open(encoding='utf-8') as stream:
            source = json.load(stream)
        labels_expected = np.array([p['plan_runtime'] / 1000 for p in source['parsed_plans']])
        del source
        if not records or [r[0] for r in records] != list(range(len(labels_expected))):
            raise ValueError(f'Missing/duplicate full-workload predictions: {name}')
        values = np.asarray(records)
        labels, predictions = values[:, 1], values[:, 2]
        if not np.isfinite(values).all() or not (labels > 0).all() or not (predictions > 0).all():
            raise ValueError(f'Invalid runtime predictions: {name}')
        np.testing.assert_allclose(labels, labels_expected, rtol=1e-5)
        errors = np.maximum(labels / predictions, predictions / labels)
        quantiles = np.percentile(errors, [50, 95, 100])
        for q, value in zip((50, 95, 100), quantiles):
            np.testing.assert_allclose(float(row[f'val_median_q_error_{q}']), value, rtol=1e-5)
        if reload_dir is not None:
            _, reloaded = prediction_records(Path(reload_dir) / path.name)
            np.testing.assert_allclose(values, np.asarray(reloaded), rtol=1e-5, atol=1e-6)
        results[name] = {'scope': job['test_scopes'][relative],
                         'queries': len(records), 'median_q_error': float(quantiles[0]),
                         'p95_q_error': float(quantiles[1]), 'max_q_error': float(quantiles[2])}
    return {'checkpoint': status, 'test_results': results}


def run_process(root, manifest, job, command, log):
    threads = str(manifest['runtime']['threads'])
    environment = dict(os.environ, OMP_NUM_THREADS=threads, MKL_NUM_THREADS=threads,
                       DGLBACKEND='pytorch', DGLDEFAULTDIR=str(output_root(root) / 'dgl'),
                       PYTHONHASHSEED=str(job['seed']), PYTHONUTF8='1', PYTHONDONTWRITEBYTECODE='1')
    with log.open('w', encoding='utf-8') as stream:
        subprocess.run(command, cwd=root, env=environment, stdout=stream,
                       stderr=subprocess.STDOUT, check=True)


def run_job(root, manifest, job, stop_after_epochs=None):
    root = Path(root)
    runtime_arguments = {key: manifest['runtime'][key]
                         for key in ('threads', 'device', 'num_workers', 'plan_cache', 'prefetch_factor')}
    current_manifest = ensure_manifest(root, **runtime_arguments)
    if current_manifest != manifest:
        raise ValueError('In-memory manifest binding changed')
    run = job_directory(root, job)
    assert_job_unlocked(run)
    run.mkdir(parents=True, exist_ok=True)
    binding = {'manifest_sha256': manifest['binding_sha256'], 'job': job}
    binding_path = run / 'binding.json'
    if binding_path.exists():
        if read_json(binding_path) != binding:
            raise ValueError('Job binding changed')
    else:
        if any(run.glob('model*')) or any(run.glob('test_model*')):
            raise ValueError('Refusing unbound checkpoint or evaluations')
        write_json(binding_path, binding)
    receipt_path = run / 'verification.json'
    if receipt_path.exists():
        receipt = read_json(receipt_path)
        if receipt['manifest_sha256'] != manifest['binding_sha256']:
            raise ValueError('Verification binding changed')
        if sha256(statistics_file(root, job)) != receipt['statistics_sha256']:
            raise ValueError('Verified feature statistics changed')
        check_artifacts(run, receipt)
        return receipt
    state_path = run / 'state.json'
    old = read_json(state_path) if state_path.exists() else {}
    attempt = int(old.get('attempt', 0)) + 1
    state = {'job_id': job['id'], 'status': 'RUNNING', 'attempt': attempt,
             'started_at': now(), 'pid': os.getpid()}
    write_json(state_path, state)
    try:
        before = checkpoint_status(run)
        if before and not before['finished'] and any(run.glob('test_model_*.csv')):
            raise ValueError('Unfinished checkpoint has test outputs; refusing upstream premature skip')
        prepare_statistics(root, manifest, job)
        command = training_command(root, manifest, job, stop_after_epochs=stop_after_epochs)
        write_json(run / f'command.{attempt}.json', command)
        run_process(root, manifest, job, command, run / f'train.{attempt}.log')
        ensure_manifest(root, **runtime_arguments)
        current = checkpoint_status(run)
        if current and not current['finished']:
            if stop_after_epochs is None:
                raise ValueError('Training exited without completing its bound budget')
            state.update(status='PARTIAL', checkpoint=current, updated_at=now())
            write_json(state_path, state)
            return state
        result = verify_job(root, manifest, job)
        # An independent process must actually reload the checkpoint and predict
        # all held-out queries. Each attempt has its own evidence directory.
        reload_dir = run / f'reload.{attempt}'
        reload_dir.mkdir()
        for name in ('model.pt', 'model.csv', 'model_label_norm.pkl'):
            shutil.copy2(run / name, reload_dir / name)
        reload_command = training_command(root, manifest, job, target=reload_dir, skip_train=True)
        write_json(run / f'reload_command.{attempt}.json', reload_command)
        reload_log = run / f'reload.{attempt}.log'
        run_process(root, manifest, job, reload_command, reload_log)
        if 'Successfully loaded checkpoint' not in reload_log.read_text(encoding='utf-8'):
            raise ValueError('Independent process did not reload the checkpoint')
        result = verify_job(root, manifest, job, reload_dir=reload_dir)
        ensure_manifest(root, **runtime_arguments)
        artifacts = [run / name for name in ('binding.json', 'model.pt', 'model.csv', 'model_label_norm.pkl')]
        artifacts += list(run.glob('test_model_*.csv')) + list(reload_dir.glob('*'))
        artifacts += [reload_log, run / f'command.{attempt}.json', run / f'reload_command.{attempt}.json']
        receipt = {'status': 'VERIFIED', 'job_id': job['id'], 'verified_at': now(),
                   'manifest_sha256': manifest['binding_sha256'], **result,
                   'checkpoint_reload_matches': True, 'metrics_independently_verified': True,
                   'statistics_sha256': sha256(statistics_file(root, job)),
                   'artifacts': {p.relative_to(run).as_posix(): sha256(p) for p in artifacts}}
        write_json(receipt_path, receipt)
        state.update(status='VERIFIED', checkpoint=result['checkpoint'], updated_at=now())
        write_json(state_path, state)
        return receipt
    except BaseException as exc:
        state.update(status='INTERRUPTED' if isinstance(exc, KeyboardInterrupt) else 'FAILED',
                     error=f'{type(exc).__name__}: {exc}', updated_at=now())
        write_json(state_path, state)
        raise


@contextmanager
def queue_lock(root):
    path = output_root(root) / 'queue.lock'
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as stream:
        stream.seek(0, os.SEEK_END)
        if stream.tell() == 0:
            stream.write(b'0')
            stream.flush()
        stream.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError('Another full reproduction queue is running') from exc
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == 'nt':
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream, fcntl.LOCK_UN)


def status_report(root, manifest):
    jobs = []
    for job in manifest['jobs']:
        path = job_directory(root, job) / 'state.json'
        state = read_json(path) if path.exists() else {'status': 'PENDING'}
        jobs.append({'id': job['id'], **state})
    counts = dict(Counter(job['status'] for job in jobs))
    return {'status': 'ALL_CORRECTED_MAIN_JOBS_VERIFIED' if counts.get('VERIFIED') == 180 else 'INCOMPLETE',
            'total_jobs': 180, 'counts': counts, 'jobs': jobs,
            'note': 'Status reads queue records; verify recomputes metrics and checks artifacts.'}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['plan', 'run', 'status', 'verify'])
    parser.add_argument('--job', action='append', help='Exact job ID; may be repeated, e.g. imdb_postgres_s0')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--num-workers', type=int, choices=(0, 1, 2), default=0)
    parser.add_argument('--plan-cache', choices=('none', 'mmap'), default='none')
    parser.add_argument('--prefetch-factor', type=int, default=1)
    parser.add_argument('--max-jobs', type=int, help='Limit selected jobs attempted in this invocation')
    parser.add_argument('--stop-after-epochs', type=int,
                        help='Pause after N additional completed epochs; target remains 200')
    args = parser.parse_args(argv)
    if args.max_jobs is not None and args.max_jobs < 1:
        parser.error('--max-jobs must be positive')
    if args.stop_after_epochs is not None and args.stop_after_epochs < 1:
        parser.error('--stop-after-epochs must be positive')
    if args.prefetch_factor < 1:
        parser.error('--prefetch-factor must be positive')
    if args.action == 'status':
        manifest = read_json(output_root(ROOT) / 'manifest.json')
        print(json.dumps(status_report(ROOT, manifest), indent=2))
        return 0
    with queue_lock(ROOT):
        manifest = ensure_manifest(ROOT, threads=args.threads, device=args.device, num_workers=args.num_workers,
                                   plan_cache=args.plan_cache, prefetch_factor=args.prefetch_factor)
        selected = manifest['jobs']
        if args.job:
            unknown = set(args.job) - {j['id'] for j in selected}
            if unknown:
                parser.error(f'Unknown job IDs: {sorted(unknown)}')
            selected = [job for job in selected if job['id'] in args.job]
        if args.max_jobs and args.action != 'run':
            selected = selected[:args.max_jobs]
        if args.action == 'plan':
            print(json.dumps({'manifest': str(output_root(ROOT) / 'manifest.json'),
                              'jobs': len(manifest['jobs']), 'binding_sha256': manifest['binding_sha256'],
                              'selected_jobs': [j['id'] for j in selected], 'training_started': False}, indent=2))
        elif args.action == 'run':
            attempted = 0
            for job in selected:
                print(f'Running {job["id"]}', flush=True)
                already_verified = (job_directory(ROOT, job) / 'verification.json').exists()
                result = run_job(ROOT, manifest, job, stop_after_epochs=args.stop_after_epochs)
                print(json.dumps(result, indent=2), flush=True)
                attempted += not already_verified
                if result['status'] == 'PARTIAL':
                    break
                if args.max_jobs and attempted >= args.max_jobs:
                    break
        else:
            failures = []
            for job in selected:
                try:
                    run = job_directory(ROOT, job)
                    receipt = read_json(run / 'verification.json')
                    if receipt['manifest_sha256'] != manifest['binding_sha256']:
                        raise ValueError('Verification binding changed')
                    if sha256(statistics_file(ROOT, job)) != receipt['statistics_sha256']:
                        raise ValueError('Feature statistics changed')
                    check_artifacts(run, receipt)
                    verify_job(ROOT, manifest, job)
                except Exception as exc:
                    failures.append({'job': job['id'], 'error': str(exc)})
            report = {'verified': len(selected) - len(failures), 'selected': len(selected), 'failures': failures}
            write_json(output_root(ROOT) / 'verification_report.json', report)
            print(json.dumps(report, indent=2))
            return 1 if failures else 0
    return 0


if __name__ == '__main__':
    sys.exit(main())
