"""Read-only Figure 10 reaggregation; never imports Torch or retrains a model."""
import argparse
import ast
from collections import defaultdict
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / 'output/full_reproduction/figure10_results_v2'
MODES = ('postgres', 'deepdb', 'exact')
SEEDS = (0, 1, 2)
WORKLOADS = ('scale', 'synthetic', 'job-light')
METRICS = ('median_q_error', 'p95_q_error', 'max_q_error')
CARDS = dict(postgres='est_card', deepdb='dd_est_card', exact='act_card')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, data):
    temporary = Path(path).with_suffix('.json.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(temporary, path)


class Evidence:
    def __init__(self):
        self.hashes = {}

    def bind(self, path, expected=None):
        path = Path(path).resolve()
        actual = sha256(path)
        require(expected is None or actual == expected, f'Changed evidence: {path}')
        require(str(path) not in self.hashes or self.hashes[str(path)] == actual,
                f'Changed evidence during read: {path}')
        self.hashes[str(path)] = actual
        return actual

    def json(self, path, expected=None):
        self.bind(path, expected)
        return read_json(path)

    def artifacts(self, directory, hashes, required):
        require(set(required).issubset(hashes), 'Missing artifact hashes')
        directory = Path(directory).resolve()
        for relative, expected in hashes.items():
            path = (directory / relative).resolve()
            require(path.is_relative_to(directory), 'Artifact path escapes evidence directory')
            self.bind(path, expected)

    def recheck(self):
        for path, expected in self.hashes.items():
            require(sha256(path) == expected, f'Changed evidence after aggregation: {path}')


def quantile(values, fraction):
    values = sorted(values)
    require(bool(values), 'Empty values')
    location = (len(values) - 1) * fraction
    low, high = math.floor(location), math.ceil(location)
    return values[low] + (values[high] - values[low]) * (location - low)


def float32(value):
    return struct.unpack('f', struct.pack('f', value))[0]


def gnn_labels(path, milliseconds):
    import joblib
    import numpy as np
    normalizer = joblib.load(path)  # Local, SHA-verified artifact; never a model checkpoint.
    require(list(normalizer.named_steps) == ['scale'] and
            normalizer.named_steps['scale'].feature_range == (.01, 1), 'Unexpected label normalization')
    labels = np.asarray(milliseconds, dtype=np.float32)
    labels /= 1000
    return normalizer.inverse_transform(normalizer.transform(labels.reshape(-1, 1))).ravel().tolist()


def audit_rows(rows, raw_labels, method, expected_labels=None):
    rows = sorted(rows)
    require([r[0] for r in rows] == list(range(len(raw_labels))) and bool(rows),
            'Missing/duplicate query coverage')
    errors = []
    for (index, label, predicted), expected in zip(rows, raw_labels):
        require(type(index) is int and all(math.isfinite(x) and x > 0 for x in (label, predicted)),
                'Expected positive finite predictions and labels')
        canonical = expected_labels[index] if expected_labels is not None else (float32(expected) if method == 'gnn' else expected)
        require(label == canonical, 'CSV runtime differs from official runtime in its recorded dtype')
        errors.append(max(label / predicted, predicted / label))
    return dict(queries=len(rows), **{key: quantile(errors, q) for key, q in zip(METRICS, (.5, .95, 1))})


def compare_metrics(actual, expected, tolerance=1e-12):
    require(actual['queries'] == expected['queries'], 'Receipt query count mismatch')
    for metric in METRICS:
        require(math.isclose(actual[metric], float(expected[metric]), rel_tol=tolerance, abs_tol=1e-12),
                f'Receipt metric mismatch: {metric}')


def read_gnn_csv(path):
    csv.field_size_limit(100_000_000)
    with Path(path).open(newline='', encoding='utf-8') as stream:
        records = list(csv.DictReader(stream))
    require(len(records) == 1, 'Expected one GNN evaluation record')
    record = records[0]
    columns = [ast.literal_eval(record[key]) for key in ('val_sample_idxs', 'val_labels', 'val_preds')]
    require(len({len(c) for c in columns}) == 1, 'GNN column length mismatch')
    return record, list(zip(*columns))


def read_flat_csv(path):
    with Path(path).open(newline='', encoding='utf-8') as stream:
        records = list(csv.DictReader(stream))
    rows = []
    for row in records:
        index, label, predicted = int(row['sample_index']), float(row['runtime_seconds']), float(row['predicted_seconds'])
        require(all(math.isfinite(v) and v > 0 for v in (label, predicted)), 'Nonpositive flattened prediction')
        require(math.isclose(float(row['q_error']), max(label / predicted, predicted / label), rel_tol=1e-12),
                'Stored flattened Q-error mismatch')
        rows.append((index, label, predicted))
    return rows


def check_gnn_receipt(receipt, job_id, manifest_digest):
    checkpoint = receipt.get('checkpoint', {})
    epoch, unimproved = checkpoint.get('epochs_completed'), checkpoint.get('epochs_without_improvement')
    require(receipt.get('status') == 'VERIFIED' and receipt.get('job_id') == job_id and
            receipt.get('manifest_sha256') == manifest_digest and checkpoint.get('finished') is True and
            type(epoch) is int and 1 <= epoch <= 200 and type(unimproved) is int and unimproved >= 0 and
            (epoch == 200 or unimproved > 20) and receipt.get('checkpoint_reload_matches') is True and
            receipt.get('metrics_independently_verified') is True,
            'GNN receipt is not a complete independently verified model')


def check_training_contract(config, job, inputs):
    paths = config['train_paths']
    require(config['mode'] == job['mode'] and config['seed'] == job['seed'] and
            config['held_out'] == job['held_out_database'] == 'imdb' and
            config['cardinality_key'] == CARDS[job['mode']] and paths == job['train_paths'] and
            len(set(paths)) == len(paths) and len({Path(p).parent.name for p in paths}) == 19 and
            all(Path(p).parent.name != 'imdb' for p in paths) and
            all(config['input_hashes'].get(p) == inputs.get(p) for p in paths),
            'Baseline/GNN source isolation, order, cardinality or hash contract mismatch')


def missing_gnn(available):
    return [f'imdb_{mode}_s{seed}' for mode in MODES for seed in SEEDS
            if f'imdb_{mode}_s{seed}' not in available]


def aggregate(per_seed):
    grouped = defaultdict(list)
    for row in per_seed:
        grouped[(row['method'], row['mode'], row['workload'])].append(row)
    output = []
    for (method, mode, workload), rows in sorted(grouped.items()):
        require(sorted(r['seed'] for r in rows) == list(SEEDS), 'Expected all three distinct seeds')
        require(len({r['queries'] for r in rows}) == 1, 'Query count differs across seeds')
        item = dict(method=method, mode=mode, workload=workload, seeds=list(SEEDS), queries_per_seed=rows[0]['queries'])
        for metric in METRICS:
            values = [r[metric] for r in rows]
            item[metric + '_mean'] = statistics.mean(values)
            item[metric + '_sample_sd'] = statistics.stdev(values)
        output.append(item)
    return output


def collect(root=ROOT, gnn_job_ids=None):
    import numpy as np
    import sklearn
    root = Path(root)
    base = root / 'output/full_reproduction'
    evidence = Evidence()
    evidence.bind(Path(__file__))
    manifest = evidence.json(base / 'manifest.json')
    content = {k: v for k, v in manifest.items() if k != 'binding_sha256'}
    digest = hashlib.sha256(json.dumps(content, sort_keys=True, allow_nan=False).encode()).hexdigest()
    require(manifest['binding_sha256'] == digest, 'Manifest digest mismatch')
    require(manifest['protocol']['target_epochs'] == 200 and manifest['protocol']['early_stopping_patience'] == 20,
            'Training budget changed')
    require(np.__version__ == manifest['runtime']['packages']['numpy'] and
            sklearn.__version__ == manifest['runtime']['packages']['scikit-learn'], 'Label replay package version mismatch')
    for path, expected in {**manifest['source_hashes'], **manifest['configs']}.items():
        evidence.bind(root / path, expected)
    evidence.bind(root / 'flattened_baseline.py')
    paper = root / 'Zero-Shot Cost Models for Out-of-the-box Learned Cost Prediction.pdf'
    evidence.bind(paper, '1f0ecb6a530f69eceacdace87191f13d3a264336e00dcf5654fb893e5653704e')
    labels, raw_milliseconds, test_paths = {}, {}, {}
    for workload in WORKLOADS:
        relative = f'data/runs/deepdb_augmented/imdb/{workload}_c8220.json'
        data = evidence.json(root / relative, manifest['inputs'][relative])
        raw_milliseconds[workload] = [float(plan['plan_runtime']) for plan in data['parsed_plans']]
        labels[workload] = [v / 1000 for v in raw_milliseconds[workload]]
        test_paths[workload] = relative
        del data
    jobs = {job['id']: job for job in manifest['jobs']}
    if gnn_job_ids is not None:
        require(len(set(gnn_job_ids)) == len(gnn_job_ids) and
                set(gnn_job_ids).issubset({f'imdb_{mode}_s{seed}' for mode in MODES for seed in SEEDS}),
                'Invalid snapshot model selection')
    per_seed, available, training = [], set(), []
    flat_checks = ('model_reloaded', 'full_test_coverage', 'input_hashes_verified', 'artifact_hashes_verified',
                   'source_split_verified', 'metrics_independently_recomputed')
    for mode in MODES:
        for seed in SEEDS:
            job_id = f'imdb_{mode}_s{seed}'
            job = jobs[job_id]
            run = base / 'flattened_baseline' / job_id
            receipt = evidence.json(run / 'verification.json')
            require(receipt.get('status') == 'PASS' and all(receipt.get(k) is True for k in flat_checks),
                    'Flattened verification is incomplete')
            config = evidence.json(run / 'config.json', receipt['config_sha256'])
            require(config['script_sha256'] == sha256(root / 'flattened_baseline.py'), 'Flattened code changed')
            check_training_contract(config, job, manifest['inputs'])
            require(all(config['input_hashes'].get(p) == manifest['inputs'][p] and p in config['test_paths']
                        for p in test_paths.values()), 'Flattened test identity mismatch')
            summary = evidence.json(run / 'summary.json')
            require(summary['mode'] == mode and summary['seed'] == seed and
                    (summary['source_queries'], summary['training_queries'], summary['validation_queries']) ==
                    (190000, 161500, 28500), 'Flattened training scope mismatch')
            evidence.artifacts(run, summary['artifact_hashes'], {'fit.json', 'model.txt'} |
                               {f'predictions_{w}_c8220.csv' for w in WORKLOADS})
            training.append(dict(job_id=job_id, method='flattened', best_iteration=summary['best_iteration'],
                                 exact_author_configuration=False))
            for workload in WORKLOADS:
                name = workload + '_c8220'
                value = audit_rows(read_flat_csv(run / f'predictions_{name}.csv'), labels[workload], 'flattened')
                compare_metrics(value, receipt['metrics'][name])
                compare_metrics(value, summary['metrics'][name])
                per_seed.append(dict(method='flattened', mode=mode, seed=seed, workload=workload, **value))
            run = base / 'jobs' / job_id
            if gnn_job_ids is not None and job_id not in gnn_job_ids:
                continue
            receipt_path = run / 'verification.json'
            if not receipt_path.exists():
                require(gnn_job_ids is None, f'Snapshot GNN receipt disappeared: {job_id}')
                if (run / 'state.json').exists():
                    require(read_json(run / 'state.json').get('status') != 'VERIFIED', 'Missing VERIFIED GNN receipt')
                continue
            receipt = evidence.json(receipt_path)
            check_gnn_receipt(receipt, job_id, digest)
            names = {Path(p).stem for p in job['test_paths']}
            require(names == set(receipt['test_results']), 'GNN full-test coverage receipt differs')
            evidence.artifacts(run, receipt['artifacts'], {'binding.json', 'model.pt', 'model.csv', 'model_label_norm.pkl'} |
                               {f'test_model_{name}.csv' for name in names})
            require(evidence.json(run / 'binding.json') == dict(manifest_sha256=digest, job=job), 'GNN binding differs')
            stats = base / 'statistics/imdb/statistics.json'
            stats_receipt = evidence.json(stats.with_name('binding.json'))
            require(stats_receipt['binding'] == dict(manifest_sha256=digest, train_paths=job['train_paths']) and
                    stats_receipt['sha256'] == receipt['statistics_sha256'], 'GNN feature statistics binding differs')
            evidence.bind(stats, receipt['statistics_sha256'])
            for workload in WORKLOADS:
                name = workload + '_c8220'
                record, rows = read_gnn_csv(run / f'test_model_{name}.csv')
                require(int(record['seed']) == seed and record['plan_featurization_name'] ==
                        {'postgres':'PostgresEstSystemCardDetail', 'deepdb':'PostgresDeepDBEstSystemCardDetail',
                         'exact':'PostgresTrueCardDetail'}[mode], 'GNN CSV seed/cardinality differs')
                expected_labels = gnn_labels(run / 'model_label_norm.pkl', raw_milliseconds[workload])
                value = audit_rows(rows, labels[workload], 'gnn', expected_labels)
                compare_metrics(value, receipt['test_results'][name])
                compare_metrics(value, dict(queries=len(rows), **{k:float(record[f'val_median_q_error_{q}'])
                                for k, q in zip(METRICS, (50,95,100))}), tolerance=1e-5)
                per_seed.append(dict(method='gnn', mode=mode, seed=seed, workload=workload, **value))
            available.add(job_id)
            training.append(dict(job_id=job_id, method='gnn', **receipt['checkpoint']))
    aggregates = aggregate(per_seed)
    lookup = {(r['method'], r['mode'], r['workload']): r for r in aggregates}
    comparisons = []
    for mode in MODES:
        for workload in WORKLOADS:
            flat = lookup['flattened', mode, workload]
            gnn = lookup.get(('gnn', mode, workload))
            comparisons.append(dict(mode=mode, workload=workload, matched_cardinality=True,
                                    gnn_available=gnn is not None,
                                    flattened_mean_median_q=flat['median_q_error_mean'],
                                    gnn_mean_median_q=gnn['median_q_error_mean'] if gnn else None,
                                    flattened_to_gnn_ratio=flat['median_q_error_mean']/gnn['median_q_error_mean'] if gnn else None))
    missing = missing_gnn(available)
    result = dict(schema_version=1, status='VERIFIED_AVAILABLE_COMPARISONS', full_paper_reproduction=False,
                  included_gnn_jobs=sorted(available),
                  original_figure10_all_series_available=not missing, missing_gnn_jobs=missing,
                  original_flattened_cardinality='not specified; all three local modes reported without selecting one',
                  original_figure10_numeric_values='not supplied as a table; no invented or digitized exact values',
                  implementation_track=manifest['protocol']['implementation_track'],
                  label_environment='author PostgreSQL 12 / CloudLab c8220 runtimes; GPU only trains predictor',
                  seed_policy='local seeds 0/1/2; per-seed quantiles then mean and sample SD; no query pooling',
                  training_source_rehash=False,
                  training_source_evidence='38 source-file SHA values agree in previously verified receipts and current manifest; no fresh large-source scan',
                  checkpoint_reloaded_this_run=False,
                  checkpoint_evidence='prior independent reload PASS plus current hash verification; no Torch import',
                  label_policy='flattened float64 seconds; GNN exact float32 milliseconds / 1000 then saved MinMaxScaler transform/inverse roundtrip',
                  query_counts={w:len(v) for w,v in labels.items()}, training=training,
                  per_seed=per_seed, aggregate=aggregates, comparisons=comparisons)
    evidence.recheck()
    return result, evidence


def write_csv(path, rows):
    with Path(path).open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_result(result, output):
    with tempfile.TemporaryDirectory(prefix='.plot-', dir=output) as cache:
        os.environ['MPLCONFIGDIR'] = cache
        _render_plot(result, output)


def _render_plot(result, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.9), sharey=True)
    lookup = {(r['method'], r['mode'], r['workload']): r for r in result['aggregate']}
    for ax, mode in zip(axes, MODES):
        for method, offset, color, label in [('flattened', -.18, '#bf7aab', 'Flattened LightGBM'),
                                              ('gnn', .18, '#4876aa', 'Corrected GNN')]:
            rows = [lookup.get((method, mode, w)) for w in WORKLOADS]
            if all(r is not None for r in rows):
                ax.bar([i+offset for i in range(3)], [r['median_q_error_mean'] for r in rows],
                       width=.34, yerr=[r['median_q_error_sample_sd'] for r in rows], capsize=3,
                       label=label, color=color, edgecolor='white', linewidth=.5)
        if mode == 'postgres' and any(x.startswith('imdb_postgres_') for x in result['missing_gnn_jobs']):
            ax.text(.5, .92, 'GNN Postgres: missing', transform=ax.transAxes, ha='center', fontsize=9)
        ax.set_title({'postgres':'Postgres cardinalities', 'deepdb':'DeepDB cardinalities', 'exact':'Exact cardinalities'}[mode])
        ax.set_xticks(range(3), ['Scale', 'Synthetic', 'JOB-light'])
        ax.set_ylim(1, max(r['median_q_error_mean']+r['median_q_error_sample_sd'] for r in result['aggregate'])+.22)
        ax.grid(axis='y', alpha=.2)
        ax.set_axisbelow(True)
    axes[0].set_ylabel('Median Q-error (lower is better)')
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=2, bbox_to_anchor=(.5, .92), frameon=False)
    fig.suptitle('Figure 10 reconstruction: matched cardinality comparisons', y=.99)
    fig.text(.5, .025, 'Mean ± sample SD over 3 local seeds. Flattened author cardinality/configuration unknown; original GNN track not reproduced.',
             ha='center', fontsize=8)
    fig.subplots_adjust(top=.76, bottom=.17, wspace=.1)
    for suffix in ('png', 'pdf', 'svg'):
        fig.savefig(output / f'figure10_reconstruction.{suffix}', dpi=180)
    plt.close(fig)


def verify(output=OUTPUT):
    output = Path(output)
    receipt = read_json(output / 'verification.json')
    for path, expected in receipt['evidence_sha256'].items():
        require(sha256(path) == expected, f'Changed bound evidence: {path}')
    for name, expected in receipt['output_sha256'].items():
        require(sha256(output / name) == expected, f'Changed output: {name}')
    saved = read_json(output / 'analysis.json')
    actual, _ = collect(gnn_job_ids=saved['included_gnn_jobs'])
    require(actual == saved, 'Independent reaggregation differs')
    return dict(status='PASS', models=len(actual['training']), per_seed_workload_groups=len(actual['per_seed']),
                missing_gnn_jobs=actual['missing_gnn_jobs'], full_paper_reproduction=False)


def resolve_output(path):
    path = Path(path)
    path = (ROOT / path).resolve() if not path.is_absolute() else path.resolve()
    require(path.parent == (ROOT / 'output/full_reproduction').resolve() and
            path.name.startswith('figure10_results_'), 'Use a distinct figure10_results_* output directory')
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'verify', 'plot'))
    parser.add_argument('--plot-python', help='Optional existing Python with matplotlib; no installation')
    parser.add_argument('--output', type=Path, default=OUTPUT, help='New figure10_results_* snapshot directory')
    args = parser.parse_args(argv)
    output = resolve_output(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if args.action == 'plot':
        require(not (output / 'verification.json').exists(), 'Already sealed output; do not replace plots')
        plot_result(read_json(output / 'analysis.json'), output)
        return
    if args.action == 'verify' or (output / 'verification.json').exists():
        print(json.dumps(verify(output), ensure_ascii=False))
        return
    result, evidence = collect()
    write_json(output / 'analysis.json', result)
    write_csv(output / 'per_seed_metrics.csv', result['per_seed'])
    write_csv(output / 'aggregate_metrics.csv', result['aggregate'])
    write_csv(output / 'matched_cardinality_comparison.csv', result['comparisons'])
    if args.plot_python:
        subprocess.run([args.plot_python, '-B', '-X', 'utf8', str(Path(__file__).resolve()), 'plot', '--output', str(output)], check=True)
    else:
        plot_result(result, output)
    outputs = ['analysis.json', 'per_seed_metrics.csv', 'aggregate_metrics.csv', 'matched_cardinality_comparison.csv']
    outputs += [f'figure10_reconstruction.{suffix}' for suffix in ('png', 'pdf', 'svg')]
    evidence.recheck()
    write_json(output / 'verification.json', dict(status='PASS', independent_csv_metric_recalculation=True,
               same_official_query_ids_and_runtime=True, previous_model_reload_receipts_reused=True,
               fresh_model_inference=False, evidence_sha256=evidence.hashes,
               output_sha256={name:sha256(output/name) for name in outputs}))
    print(json.dumps(verify(output), ensure_ascii=False))


if __name__ == '__main__':
    main()
