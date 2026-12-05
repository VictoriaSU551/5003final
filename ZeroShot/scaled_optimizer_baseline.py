"""Source-trained Scaled Optimizer reconstruction; independent of GNN code."""
import argparse
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

for _name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '2'
import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
BASE = ROOT / 'output/full_reproduction/scaled_optimizer'
DATABASES = ['airline', 'ssb', 'tpc_h', 'walmart', 'financial', 'basketball', 'accidents',
             'movielens', 'baseball', 'hepatitis', 'tournament', 'credit', 'employee',
             'consumer', 'geneea', 'genome', 'carcinogenesis', 'seznam', 'fhnk', 'imdb']
MAIN_WL = ['index_workload_100k_s2_c8220.json', 'workload_100k_s1_c8220.json']
FIG6_WL = ['complex_workload_200k_s1_c8220.json', 'workload_100k_s1_c8220.json']
IMDB_WL = MAIN_WL + ['synthetic_c8220.json', 'scale_c8220.json', 'job-light_c8220.json'] + [
    f'{name}_repl_{replica}_c8220.json' for name in ('synthetic', 'scale', 'job-light') for replica in (1, 2, 3)]
FLOOR = 1e-6
VARIANTS = {'ols_intercept': True, 'ols_origin_sensitivity': False}
PROTOCOL = {
    'name': 'scaled_optimizer_source_only_local_reconstruction_v1',
    'paper_evidence': 'Formal PVLDB PDF page 8: simple linear model trained on the same other 19 databases as zero-shot',
    'author_exact_settings': False,
    'main': 'OLS runtime_seconds = intercept + slope * ROOT PostgreSQL estimated total cost',
    'sensitivity': 'OLS through origin, reported separately; no outcome-based selection',
    'positive_prediction_floor_seconds': FLOOR,
    'fit_scope': 'Only the source 85 percent training partition; source validation and held-out labels excluded',
    'split': 'np.random.RandomState(seed).shuffle global source indices; int(0.85*N)',
    'seeds': [0, 1, 2], 'seed_provenance': 'Local repeatability IDs, not known author seed IDs',
    'main_workload_order': MAIN_WL, 'figure6_workload_order': FIG6_WL,
    'main_recipe_caveat': 'Official standard+index training recipe; Figure 4 prose focuses on standard workloads',
    'unknown_author_details': ['intercept', 'OLS objective', 'nonpositive prediction policy', 'exact split and seeds'],
    'threads': 2, 'selection': 'No validation/test tuning; both predeclared variants retained',
    'scope': 'Scaled Optimizer curves on public parsed valid workloads only; original SSB/TPC-H and full paper remain incomplete'}


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(temporary, path)


def make_jobs():
    jobs = []
    for held_out in DATABASES:
        sources = [db for db in DATABASES if db != held_out]
        train = [f'data/runs/deepdb_augmented/{db}/{name}' for db in sources for name in MAIN_WL]
        tests = [f'data/runs/deepdb_augmented/{held_out}/{name}'
                 for name in (IMDB_WL if held_out == 'imdb' else MAIN_WL)]
        for seed in (0, 1, 2):
            jobs.append(dict(id=f'main_{held_out}_s{seed}', scope='main', held_out=held_out,
                             seed=seed, train_paths=train, test_paths=tests))
    for seed in (0, 1, 2):
        jobs.append(dict(id=f'figure6_imdb_full_s{seed}', scope='figure6', held_out='imdb_full', seed=seed,
                         train_paths=[f'data/runs/parsed_plans/{db}/{name}' for db in DATABASES if db != 'imdb'
                                      for name in FIG6_WL],
                         test_paths=['data/runs/parsed_plans/imdb_full/job_full_c8220.json']))
    return jobs


def split_indices(count, seed):
    indices = np.arange(count, dtype=np.int64)
    np.random.RandomState(seed).shuffle(indices)
    cut = int(0.85 * count)
    if not 0 < cut < count:
        raise ValueError('Source split needs nonempty training and validation')
    return indices[:cut], indices[cut:]


def extract(path):
    plans = read_json(path)['parsed_plans']
    x = np.asarray([float(plan['plan_parameters']['est_cost']) for plan in plans], dtype=np.float64)
    y = np.asarray([float(plan['plan_runtime']) / 1000 for plan in plans], dtype=np.float64)
    if not len(x) or not np.isfinite(x).all() or not np.isfinite(y).all() or (x < 0).any() or (y <= 0).any():
        raise ValueError(f'Invalid root cost/runtime: {path}')
    fingerprints = np.asarray([hashlib.sha256(json.dumps(plan, sort_keys=True,
                                separators=(',', ':'), allow_nan=False).encode()).hexdigest() for plan in plans])
    return dict(cost=x, seconds=y, plan_sha256=fingerprints)


def fit_ols(x, y, intercept=True):
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if x.shape != y.shape or not len(x) or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Invalid calibration training data')
    if intercept:
        centered = x - x.mean()
        denominator = centered @ centered
        slope = float(centered @ (y - y.mean()) / denominator) if denominator > 0 else 0.0
        offset = float(y.mean() - slope * x.mean())
    else:
        denominator = x @ x
        if denominator <= 0:
            raise ValueError('Through-origin regression requires nonzero cost')
        slope, offset = float(x @ y / denominator), 0.0
    return dict(slope=slope, intercept_seconds=offset, fit_intercept=intercept)


def predict(model, cost):
    raw = model['slope'] * np.asarray(cost) + model['intercept_seconds']
    if not np.isfinite(raw).all():
        raise ValueError('Nonfinite scaled optimizer predictions')
    return raw, np.maximum(raw, FLOOR), raw < FLOOR


def metrics(y, prediction, clipped):
    q = np.maximum(y / prediction, prediction / y)
    values = np.percentile(q, [50, 95, 100])
    return dict(queries=len(y), median_q_error=float(values[0]), p95_q_error=float(values[1]),
                max_q_error=float(values[2]), clipped_predictions=int(np.sum(clipped)))


def write_predictions(path, sample, model):
    raw, prediction, clipped = predict(model, sample['cost'])
    with Path(path).open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['sample_index', 'plan_sha256', 'optimizer_cost', 'runtime_seconds',
                         'raw_predicted_seconds', 'predicted_seconds', 'was_clipped', 'q_error'])
        for i, (x, y, r, p, c, identity) in enumerate(zip(sample['cost'], sample['seconds'], raw,
                                                        prediction, clipped, sample['plan_sha256'])):
            writer.writerow([i, identity, float(x), float(y), float(r), float(p), int(c), max(float(y/p), float(p/y))])


def verify_prediction_file(path, sample, model):
    with Path(path).open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    assert [int(row['sample_index']) for row in rows] == list(range(len(sample['cost'])))
    assert [row['plan_sha256'] for row in rows] == sample['plan_sha256'].tolist()
    values = np.asarray([[float(row[k]) for k in ('optimizer_cost', 'runtime_seconds',
                          'raw_predicted_seconds', 'predicted_seconds', 'was_clipped', 'q_error')] for row in rows])
    assert np.isfinite(values).all() and (values[:, 1] > 0).all() and (values[:, 3] > 0).all()
    np.testing.assert_array_equal(values[:, 0], sample['cost'])
    np.testing.assert_array_equal(values[:, 1], sample['seconds'])
    # Scalar recomputation from JSON-reloaded coefficients, independent of predict().
    recomputed = np.array([model['intercept_seconds'] + model['slope'] * float(x) for x in sample['cost']])
    np.testing.assert_allclose(values[:, 2], recomputed, rtol=1e-13, atol=1e-13)
    np.testing.assert_array_equal(values[:, 3], [max(float(x), FLOOR) for x in recomputed])
    np.testing.assert_array_equal(values[:, 4], recomputed < FLOOR)
    q = np.array([max(float(y/p), float(p/y)) for y, p in zip(values[:, 1], values[:, 3])])
    np.testing.assert_allclose(values[:, 5], q, rtol=1e-13)
    return dict(queries=len(rows), median_q_error=float(np.quantile(q, .5)),
                p95_q_error=float(np.quantile(q, .95)), max_q_error=float(max(q)),
                clipped_predictions=int(sum(values[:, 4])))


def prepare_manifest():
    BASE.mkdir(parents=True, exist_ok=True)
    prereg = BASE / 'preregistration.json'
    if prereg.exists():
        if read_json(prereg)['protocol'] != PROTOCOL:
            raise ValueError('Preregistered protocol changed')
    else:
        write_json(prereg, dict(registered_at=datetime.now(timezone.utc).isoformat(), protocol=PROTOCOL))
    jobs = make_jobs()
    paths = sorted({p for job in jobs for p in job['train_paths'] + job['test_paths']})
    official = read_json(ROOT / 'data/manifest.json')
    inputs = {}
    for relative in paths:
        package = Path(relative).parts[2]
        digest = sha256(ROOT / relative)
        if official[package]['files'].get(relative.removeprefix('data/runs/')) != digest:
            raise ValueError(f'Official input receipt mismatch: {relative}')
        inputs[relative] = digest
    manifest = dict(protocol=PROTOCOL, jobs=jobs, inputs=inputs, source_sha256=sha256(__file__),
                    python=platform.python_version(), numpy=np.__version__, threads=2)
    path = BASE / 'manifest.json'
    if path.exists() and read_json(path) != manifest:
        raise ValueError('Baseline source/input/protocol binding changed; refusing reuse')
    if not path.exists():
        write_json(path, manifest)
    return manifest


def cached_inputs(manifest):
    result = {}
    for relative, digest in manifest['inputs'].items():
        cache = BASE / 'cache' / Path(relative).relative_to('data/runs').with_suffix('.npz')
        metadata = cache.with_suffix('.json')
        if metadata.exists():
            receipt = read_json(metadata)
            if receipt['input_sha256'] != digest or receipt['source_sha256'] != manifest['source_sha256'] or sha256(cache) != receipt['cache_sha256']:
                raise ValueError(f'Cache binding changed: {relative}')
        else:
            value = extract(ROOT / relative)
            cache.parent.mkdir(parents=True, exist_ok=True)
            with cache.with_suffix('.tmp').open('wb') as stream:
                np.savez_compressed(stream, **value)
            os.replace(cache.with_suffix('.tmp'), cache)
            write_json(metadata, dict(input_sha256=digest, source_sha256=manifest['source_sha256'],
                                       cache_sha256=sha256(cache), queries=len(value['cost'])))
            print(f'Extracted {relative}: {len(value["cost"])}', flush=True)
        with np.load(cache, allow_pickle=False) as content:
            result[relative] = {key: content[key].copy() for key in content.files}
    return result


def source_arrays(job, data):
    if set(job['train_paths']) & set(job['test_paths']) or any(Path(p).parent.name == job['held_out'] for p in job['train_paths']):
        raise ValueError('Held-out source overlap')
    x, y, ranges, offset = [], [], [], 0
    for path in job['train_paths']:
        value = data[path]
        count = len(value['cost'])
        x.append(value['cost']); y.append(value['seconds'])
        ranges.append(dict(path=path, start=offset, stop=offset + count, queries=count))
        offset += count
    return np.concatenate(x), np.concatenate(y), ranges


def run_one(job, manifest, data):
    run = BASE / 'jobs' / job['id']
    run.mkdir(parents=True, exist_ok=True)
    config = dict(job=job, manifest_sha256=sha256(BASE / 'manifest.json'))
    if (run / 'config.json').exists() and read_json(run / 'config.json') != config:
        raise ValueError('Job binding changed')
    if (run / 'verification.json').exists():
        print(f'Reusing verified {job["id"]}', flush=True)
        return
    write_json(run / 'config.json', config)
    x, y, ranges = source_arrays(job, data)
    train, validation = split_indices(len(x), job['seed'])
    expected = 190000 if job['scope'] == 'main' else 189098
    if len(x) != expected:
        raise ValueError(f'Observed source population changed: {len(x)} != {expected}')
    np.savez_compressed(run / 'split.npz', train=train, validation=validation)
    summary = dict(status='FITTED_NOT_VERIFIED', source_queries=len(x), training_queries=len(train),
                   validation_queries=len(validation), source_ranges=ranges, variants={})
    for variant, intercept in VARIANTS.items():
        model = fit_ols(x[train], y[train], intercept=intercept)
        write_json(run / f'{variant}.json', model)
        _, prediction, clipped = predict(model, x[validation])
        entry = dict(validation=metrics(y[validation], prediction, clipped), tests={})
        for relative in job['test_paths']:
            name = Path(relative).stem
            sample = data[relative]
            write_predictions(run / f'{variant}_{name}.csv', sample, model)
            _, prediction, clipped = predict(model, sample['cost'])
            entry['tests'][name] = metrics(sample['seconds'], prediction, clipped)
        summary['variants'][variant] = entry
    summary['artifact_hashes'] = {p.name: sha256(p) for p in sorted(run.iterdir())
                                  if p.suffix in ('.json', '.csv', '.npz') and p.name not in ('summary.json', 'verification.json')}
    write_json(run / 'summary.json', summary)
    print(f'Fitted {job["id"]}: {len(train)} training / {len(validation)} validation', flush=True)


def verify_one(job, manifest, data):
    run = BASE / 'jobs' / job['id']
    config = read_json(run / 'config.json')
    assert config == dict(job=job, manifest_sha256=sha256(BASE / 'manifest.json'))
    summary = read_json(run / 'summary.json')
    for name, digest in summary['artifact_hashes'].items():
        assert sha256(run / name) == digest, f'Changed artifact: {run / name}'
    x, y, ranges = source_arrays(job, data)
    train, validation = split_indices(len(x), job['seed'])
    with np.load(run / 'split.npz', allow_pickle=False) as split:
        np.testing.assert_array_equal(split['train'], train)
        np.testing.assert_array_equal(split['validation'], validation)
    assert summary['source_queries'] == len(x) and summary['training_queries'] == len(train)
    assert summary['validation_queries'] == len(validation) and summary['source_ranges'] == ranges
    results = {}
    for variant, intercept in VARIANTS.items():
        model = read_json(run / f'{variant}.json')
        # Independent scaled-design least-squares solution (SVD), rather than the fitting formula.
        scale = float(np.std(x[train])) if intercept else float(np.max(np.abs(x[train])))
        center = float(np.mean(x[train])) if intercept else 0.0
        z = (x[train] - center) / scale
        design = np.column_stack([z, np.ones(len(z))]) if intercept else z[:, None]
        solution = np.linalg.lstsq(design, y[train], rcond=None)[0]
        slope = solution[0] / scale
        offset = solution[1] - slope * center if intercept else 0.0
        np.testing.assert_allclose([model['slope'], model['intercept_seconds']], [slope, offset], rtol=1e-9, atol=1e-10)
        _, p, clipped = predict(model, x[validation])
        assert metrics(y[validation], p, clipped) == summary['variants'][variant]['validation']
        results[variant] = {}
        for relative in job['test_paths']:
            name = Path(relative).stem
            value = verify_prediction_file(run / f'{variant}_{name}.csv', data[relative], model)
            assert value == summary['variants'][variant]['tests'][name]
            results[variant][name] = value
    receipt = dict(status='PASS', job_id=job['id'], verified_at=datetime.now(timezone.utc).isoformat(),
                   independent_process_model_reload=True, coefficient_svd_check=True,
                   train_only_labels=True, split_identity_checked=True, full_test_coverage=True,
                   predictions_and_qerrors_recomputed=True, manifest_sha256=sha256(BASE / 'manifest.json'),
                   summary_sha256=sha256(run / 'summary.json'), results=results)
    write_json(run / 'verification.json', receipt)
    print(f'Verified {job["id"]}', flush=True)
    return receipt


def aggregate(manifest):
    groups = {}
    verified = []
    for job in manifest['jobs']:
        path = BASE / 'jobs' / job['id'] / 'verification.json'
        if not path.exists():
            continue
        receipt = read_json(path)
        assert receipt['status'] == 'PASS' and receipt['manifest_sha256'] == sha256(BASE / 'manifest.json')
        assert sha256(path.parent / 'summary.json') == receipt['summary_sha256']
        verified.append(job['id'])
        for variant, tests in receipt['results'].items():
            for workload, value in tests.items():
                key = (job['scope'], job['held_out'], variant, workload)
                groups.setdefault(key, []).append(dict(seed=job['seed'], **value))
    rows = []
    for (scope, held_out, variant, workload), values in sorted(groups.items()):
        row = dict(scope=scope, held_out=held_out, variant=variant, workload=workload, seeds=len(values),
                   queries_per_seed=[v['queries'] for v in values], clipped_per_seed=[v['clipped_predictions'] for v in values])
        for metric in ('median_q_error', 'p95_q_error', 'max_q_error'):
            array = [v[metric] for v in values]
            row[metric + '_mean'] = float(np.mean(array))
            row[metric + '_sample_sd'] = float(np.std(array, ddof=1)) if len(array) > 1 else None
        rows.append(row)
    result = dict(status='ALL_63_BASELINE_JOBS_VERIFIED' if len(verified) == 63 else 'INCOMPLETE',
                  scope=PROTOCOL['scope'], verified_jobs=len(verified), expected_jobs=63,
                  variants=VARIANTS, aggregation='Each seed/workload independently evaluated; means and sample SD across seeds only',
                  rows=rows, manifest_sha256=sha256(BASE / 'manifest.json'))
    write_json(BASE / 'summary.json', result)
    if rows:
        with (BASE / 'summary.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['run', 'verify', 'plan'])
    parser.add_argument('--scope', choices=['main', 'figure6', 'all'], default='all')
    parser.add_argument('--held-out', nargs='+', default=None)
    parser.add_argument('--seeds', nargs='+', type=int, choices=[0, 1, 2], default=[0, 1, 2])
    args = parser.parse_args(argv)
    with threadpool_limits(limits=2):
        manifest = prepare_manifest()
        selected = [j for j in manifest['jobs'] if (args.scope == 'all' or j['scope'] == args.scope)
                    and (not args.held_out or j['held_out'] in args.held_out) and j['seed'] in args.seeds]
        if not selected:
            parser.error('No jobs match the selection')
        if args.action == 'plan':
            print(json.dumps({'selected_jobs': [j['id'] for j in selected], 'protocol': PROTOCOL}, indent=2))
            return 0
        data = cached_inputs(manifest)
        if args.action == 'run':
            for job in selected:
                run_one(job, manifest, data)
            command = [sys.executable, str(Path(__file__).resolve()), 'verify', '--scope', args.scope,
                       '--seeds', *map(str, args.seeds)]
            if args.held_out:
                command += ['--held-out', *args.held_out]
            with (BASE / 'verification_process.log').open('a', encoding='utf-8') as stream:
                subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)
        else:
            for job in selected:
                verify_one(job, manifest, data)
            result = aggregate(manifest)
            print(json.dumps({'status': result['status'], 'verified_jobs': result['verified_jobs']}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
