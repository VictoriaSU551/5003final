"""Figure 4 standard-workload readout from complete, verified local model receipts."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import tempfile

from figure10_results import (Evidence, audit_rows, check_gnn_receipt, compare_metrics,
                              gnn_labels, read_gnn_csv, read_json, require, sha256,
                              write_csv, write_json)

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / 'output/full_reproduction/figure4_verified_v1'
SEEDS = (0, 1, 2)
MODES = ('deepdb', 'exact')
VARIANTS = ('ols_intercept', 'ols_origin_sensitivity')
WORKLOAD = 'workload_100k_s1_c8220'
METRICS = ('median_q_error', 'p95_q_error', 'max_q_error')
BASELINE_CHECKS = ('independent_process_model_reload', 'coefficient_svd_check', 'train_only_labels',
                   'split_identity_checked', 'full_test_coverage', 'predictions_and_qerrors_recomputed')


def complete_databases(databases, gnn_ids, baseline_ids):
    return [db for db in databases if all(f'{db}_{mode}_s{s}' in gnn_ids for mode in MODES for s in SEEDS)
            and all(f'main_{db}_s{s}' in baseline_ids for s in SEEDS)]


def check_source_contract(gnn, baseline, gnn_inputs, baseline_inputs):
    paths = gnn['train_paths']
    held = gnn['held_out_database']
    require(baseline['held_out'] == held and baseline['seed'] == gnn['seed'] and
            baseline['train_paths'] == paths and len(paths) == len(set(paths)) and
            len({Path(p).parent.name for p in paths}) == 19 and
            all(Path(p).parent.name != held for p in paths) and
            all(gnn_inputs.get(p) is not None and gnn_inputs.get(p) == baseline_inputs.get(p) for p in paths),
            'GNN/baseline source order, isolation or hash contract mismatch')


def audit_baseline_rows(rows, expected, model, floor):
    rows = sorted(rows, key=lambda r: int(r['sample_index']))
    require([int(r['sample_index']) for r in rows] == list(range(len(expected))) and bool(rows),
            'Baseline query coverage incomplete or duplicated')
    predictions, clipped = [], 0
    for row, plan in zip(rows, expected):
        cost, seconds = float(row['optimizer_cost']), float(row['runtime_seconds'])
        require(cost == plan['cost'] and seconds == plan['seconds'] and row['plan_sha256'] == plan['plan_sha256'],
                'Baseline cost/runtime/plan identity mismatch')
        raw = float(model['intercept_seconds']) + float(model['slope']) * cost
        predicted = max(raw, floor)
        require(math.isfinite(raw) and math.isclose(raw, float(row['raw_predicted_seconds']), rel_tol=1e-13, abs_tol=1e-13)
                and predicted == float(row['predicted_seconds']) and int(row['was_clipped']) == int(raw < floor),
                'Baseline coefficient or fixed clipping replay mismatch')
        q = max(seconds / predicted, predicted / seconds)
        require(math.isclose(q, float(row['q_error']), rel_tol=1e-12), 'Baseline Q-error mismatch')
        clipped += int(raw < floor)
        predictions.append((int(row['sample_index']), seconds, predicted))
    result = audit_rows(predictions, [p['seconds'] for p in expected], 'baseline')
    result['clipped_predictions'] = clipped
    return result


def aggregate(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row['database'], row['method'])].append(row)
    result = []
    for (database, method), values in sorted(groups.items()):
        require(sorted(r['seed'] for r in values) == list(SEEDS), 'Three distinct seeds are required')
        require(len({r['queries'] for r in values}) == 1, 'Inconsistent query counts')
        item = dict(database=database, method=method, queries_per_seed=values[0]['queries'], seeds=list(SEEDS),
                    clipped_predictions_sum=sum(r['clipped_predictions'] for r in values))
        for metric in METRICS:
            item[metric+'_mean'] = statistics.mean(r[metric] for r in values)
            item[metric+'_sample_sd'] = statistics.stdev(r[metric] for r in values)
        result.append(item)
    return result


def bind_subset(evidence, directory, hashes, required):
    require(set(required).issubset(hashes), 'Missing selected artifact hashes')
    evidence.artifacts(directory, {name:hashes[name] for name in required}, required)


def available_receipts(directory, successful_status):
    return {path.parent.name for path in directory.glob('*/verification.json')
            if read_json(path).get('status') == successful_status}


def collect(root=ROOT, databases=None):
    import numpy as np
    import sklearn
    root = Path(root)
    base = root / 'output/full_reproduction'
    baseline_base = base / 'scaled_optimizer'
    evidence = Evidence()
    evidence.bind(Path(__file__))
    evidence.bind(root / 'figure10_results.py')
    paper = root / 'Zero-Shot Cost Models for Out-of-the-box Learned Cost Prediction.pdf'
    evidence.bind(paper, '1f0ecb6a530f69eceacdace87191f13d3a264336e00dcf5654fb893e5653704e')
    manifest = evidence.json(base / 'manifest.json')
    digest = hashlib.sha256(json.dumps({k:v for k,v in manifest.items() if k!='binding_sha256'},
                                       sort_keys=True, allow_nan=False).encode()).hexdigest()
    require(digest == manifest['binding_sha256'], 'GNN manifest digest differs')
    require(manifest['protocol']['target_epochs'] == 200 and manifest['protocol']['early_stopping_patience'] == 20,
            'GNN training budget differs')
    require(np.__version__ == manifest['runtime']['packages']['numpy'] and
            sklearn.__version__ == manifest['runtime']['packages']['scikit-learn'], 'Label replay package version differs')
    for relative, expected in {**manifest['source_hashes'], **manifest['configs']}.items():
        evidence.bind(root / relative, expected)
    baseline_manifest_path = baseline_base / 'manifest.json'
    baseline_manifest = evidence.json(baseline_manifest_path)
    baseline_digest = evidence.hashes[str(baseline_manifest_path.resolve())]
    evidence.bind(root / 'scaled_optimizer_baseline.py', baseline_manifest['source_sha256'])
    preregistration = evidence.json(baseline_base / 'preregistration.json')
    require(preregistration['protocol'] == baseline_manifest['protocol'], 'Baseline preregistration changed')
    floor = baseline_manifest['protocol']['positive_prediction_floor_seconds']
    require(floor == 1e-6, 'Baseline fixed positive floor changed')
    gnn_jobs = {job['id']:job for job in manifest['jobs']}
    baseline_jobs = {job['id']:job for job in baseline_manifest['jobs']}
    all_databases = sorted({job['held_out_database'] for job in manifest['jobs']})
    require(len(all_databases) == 20, 'Expected all 20 paper databases')
    if databases is None:
        databases = complete_databases(all_databases, available_receipts(base/'jobs', 'VERIFIED'),
                                       available_receipts(baseline_base/'jobs', 'PASS'))
    require(databases and len(databases) == len(set(databases)) and set(databases).issubset(all_databases),
            'Invalid or empty database snapshot')
    databases = sorted(databases)
    per_seed, training, query_counts = [], [], {}
    for database in databases:
        relative = f'data/runs/deepdb_augmented/{database}/{WORKLOAD}.json'
        require(baseline_manifest['inputs'][relative] == manifest['inputs'][relative], 'Test input manifests differ')
        data = evidence.json(root / relative, manifest['inputs'][relative])
        expected = [dict(cost=float(plan['plan_parameters']['est_cost']), seconds=float(plan['plan_runtime'])/1000,
                         milliseconds=float(plan['plan_runtime']), plan_sha256=hashlib.sha256(json.dumps(
                             plan, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest())
                    for plan in data['parsed_plans']]
        del data
        labels = [p['seconds'] for p in expected]
        require(len(expected) == 5000, f'Unexpected standard query count: {database}')
        query_counts[database] = len(expected)
        for seed in SEEDS:
            baseline_job = baseline_jobs[f'main_{database}_s{seed}']
            run = baseline_base/'jobs'/baseline_job['id']
            receipt = evidence.json(run/'verification.json')
            require(receipt.get('status') == 'PASS' and receipt.get('job_id') == baseline_job['id'] and
                    receipt.get('manifest_sha256') == baseline_digest and all(receipt.get(k) is True for k in BASELINE_CHECKS),
                    'Baseline model lacks complete independent verification')
            require(baseline_job['scope'] == 'main' and relative in baseline_job['test_paths'], 'Baseline workload differs')
            summary = evidence.json(run/'summary.json', receipt['summary_sha256'])
            require((summary['source_queries'], summary['training_queries'], summary['validation_queries']) ==
                    (190000,161500,28500), 'Baseline source split counts differ')
            required = ['config.json', 'split.npz'] + [f'{v}.json' for v in VARIANTS] + [f'{v}_{WORKLOAD}.csv' for v in VARIANTS]
            bind_subset(evidence, run, summary['artifact_hashes'], required)
            require(evidence.json(run/'config.json') == dict(job=baseline_job, manifest_sha256=baseline_digest),
                    'Baseline job binding differs')
            for variant in VARIANTS:
                require(set(receipt['results'][variant]) == {Path(p).stem for p in baseline_job['test_paths']},
                        'Baseline full-test receipt coverage differs')
                model = evidence.json(run/f'{variant}.json')
                require(model['fit_intercept'] is (variant == 'ols_intercept'), 'Baseline variant changed')
                with (run/f'{variant}_{WORKLOAD}.csv').open(newline='',encoding='utf-8') as stream:
                    rows = list(csv.DictReader(stream))
                metrics = audit_baseline_rows(rows, expected, model, floor)
                for recorded in (receipt['results'][variant][WORKLOAD], summary['variants'][variant]['tests'][WORKLOAD]):
                    compare_metrics(metrics, recorded)
                    require(metrics['clipped_predictions'] == recorded['clipped_predictions'], 'Baseline clip count differs')
                per_seed.append(dict(database=database, method=variant, seed=seed, **metrics))
            for mode in MODES:
                job_id = f'{database}_{mode}_s{seed}'
                job = gnn_jobs[job_id]
                check_source_contract(job, baseline_job, manifest['inputs'], baseline_manifest['inputs'])
                require(job['held_out_database'] == database and job['mode'] == mode and job['seed'] == seed and
                        relative in job['test_paths'] and job['test_scopes'][relative] == 'main_zero_shot', 'GNN job condition differs')
                run = base/'jobs'/job_id
                receipt = evidence.json(run/'verification.json')
                check_gnn_receipt(receipt, job_id, digest)
                require(set(receipt['test_results']) == {Path(p).stem for p in job['test_paths']}, 'GNN full-test receipt differs')
                required = ['binding.json', 'model.pt', 'model.csv', 'model_label_norm.pkl', f'test_model_{WORKLOAD}.csv']
                bind_subset(evidence, run, receipt['artifacts'], required)
                require(evidence.json(run/'binding.json') == dict(manifest_sha256=digest, job=job), 'GNN job binding differs')
                stats = base/'statistics'/database/'statistics.json'
                stats_binding = evidence.json(stats.with_name('binding.json'))
                require(stats_binding['binding'] == dict(manifest_sha256=digest, train_paths=job['train_paths']) and
                        stats_binding['sha256'] == receipt['statistics_sha256'], 'GNN statistics source binding differs')
                evidence.bind(stats, receipt['statistics_sha256'])
                record, rows = read_gnn_csv(run/f'test_model_{WORKLOAD}.csv')
                require(int(record['seed']) == seed and record['plan_featurization_name'] ==
                        {'deepdb':'PostgresDeepDBEstSystemCardDetail', 'exact':'PostgresTrueCardDetail'}[mode], 'GNN CSV mode/seed differs')
                replayed = gnn_labels(run/'model_label_norm.pkl', [p['milliseconds'] for p in expected])
                metrics = audit_rows(rows, labels, 'gnn', replayed)
                compare_metrics(metrics, receipt['test_results'][WORKLOAD])
                compare_metrics(metrics, dict(queries=len(rows), **{key:float(record[f'val_median_q_error_{q}'])
                                for key,q in zip(METRICS,(50,95,100))}), tolerance=1e-5)
                per_seed.append(dict(database=database, method='gnn_'+mode, seed=seed, clipped_predictions=0, **metrics))
                training.append(dict(job_id=job_id, **receipt['checkpoint']))
    grouped = aggregate(per_seed)
    lookup = {(r['database'],r['method']):r for r in grouped}
    comparisons = [dict(database=db, mode=mode, baseline_mean_median_q=lookup[db,'ols_intercept']['median_q_error_mean'],
                        gnn_mean_median_q=lookup[db,'gnn_'+mode]['median_q_error_mean'],
                        baseline_to_gnn_ratio=lookup[db,'ols_intercept']['median_q_error_mean']/lookup[db,'gnn_'+mode]['median_q_error_mean'])
                   for db in databases for mode in MODES]
    result = dict(schema_version=1, status='VERIFIED_COMPLETE_DATABASE_SUBSET', full_paper_reproduction=False,
                  all_databases=all_databases, included_databases=databases,
                  pending_databases=[db for db in all_databases if db not in databases],
                  standard_left_panel_complete=len(databases)==20, original_right_panel_complete=False,
                  original_right_panel_missing=['SSB original workload execution traces', 'TPC-H author rewritten SQL and execution traces'],
                  standard_workload=WORKLOAD, query_counts=query_counts,
                  implementation_track=manifest['protocol']['implementation_track'],
                  training_protocol='official standard+index recipe; paper prose focuses on standard workloads and does not enumerate training files',
                  seed_policy='three local seeds 0/1/2; per-database per-seed quantiles, then mean and sample SD; no pooling',
                  baseline_protocol=baseline_manifest['protocol'],
                  runtime_domain='PostgreSQL 12 / CloudLab c8220 labels; no newly executed queries',
                  fresh_checks='selected standard input JSON, complete query IDs, root cost/full-plan hash, label normalization replay, CSV Q-errors, selected artifact/model SHA',
                  reused_checks='previous independent GNN reload and baseline SVD/split verification; source-data SHA agreement without re-reading all source files',
                  excluded_checks='no training, no GNN inference, no fresh nonstandard-workload re-evaluation',
                  training=training, per_seed=per_seed, aggregate=grouped, comparisons=comparisons)
    evidence.recheck()
    return result, evidence


def plot(result, output):
    with tempfile.TemporaryDirectory(prefix='.plot-', dir=output) as cache:
        os.environ['MPLCONFIGDIR'] = cache
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        dbs = result['included_databases']
        lookup = {(r['database'],r['method']):r for r in result['aggregate']}
        fig, ax = plt.subplots(figsize=(max(10, len(dbs)*.8), 4.8))
        for method, offset, color, label in [('ols_intercept',-.25,'#686868','Scaled optimizer (OLS + intercept)'),
                ('gnn_deepdb',0,'#579b69','Corrected GNN / DeepDB'), ('gnn_exact',.25,'#5178b1','Corrected GNN / exact')]:
            values = [lookup[db,method] for db in dbs]
            ax.bar([i+offset for i in range(len(dbs))], [v['median_q_error_mean'] for v in values], .24,
                   yerr=[v['median_q_error_sample_sd'] for v in values], capsize=2, color=color, label=label)
        names = {'imdb':'IMDB','ssb':'SSB','tpc_h':'TPC-H','fhnk':'Fhnk'}
        ax.set_xticks(range(len(dbs)), [names.get(db,db.capitalize()) for db in dbs], rotation=35, ha='right')
        ax.set_ylabel('Median Q-error (lower is better)')
        ax.set_ylim(bottom=0)
        ax.grid(axis='y',alpha=.2)
        ax.set_axisbelow(True)
        ax.legend(loc='upper right',frameon=False,fontsize=8)
        ax.set_title(f'Figure 4 standard workload: {len(dbs)}/20 complete databases\nCorrected implementation + local OLS reconstruction',fontsize=12)
        fig.text(.5,.025,'Mean ± sample SD over 3 seeds. Pending databases and original SSB / TPC-H right panel are excluded.',ha='center',fontsize=8)
        fig.tight_layout(rect=(0,.06,1,1))
        for suffix in ('png','pdf','svg'):
            fig.savefig(output/f'figure4_current.{suffix}',dpi=180)
        plt.close(fig)


def verify(output=OUTPUT):
    output=Path(output)
    receipt=read_json(output/'verification.json')
    for path,expected in receipt['evidence_sha256'].items():
        require(sha256(path)==expected,f'Changed bound evidence: {path}')
    for name,expected in receipt['output_sha256'].items():
        require(sha256(output/name)==expected,f'Changed output: {name}')
    saved=read_json(output/'analysis.json')
    current,_=collect(databases=saved['included_databases'])
    require(current==saved,'Independent fixed-database reaggregation differs')
    return dict(status='PASS',complete_databases=len(saved['included_databases']),per_seed_groups=len(saved['per_seed']),
                pending_databases=saved['pending_databases'],original_right_panel_complete=False,full_paper_reproduction=False)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('run','verify','plot'))
    parser.add_argument('--output',type=Path,default=OUTPUT)
    parser.add_argument('--plot-python',help='Existing Python with matplotlib, without installing dependencies')
    args=parser.parse_args(argv)
    output=args.output.resolve()
    require(output.parent==(ROOT/'output/full_reproduction').resolve() and output.name.startswith('figure4_verified_'),
            'Use a distinct figure4_verified_* output directory')
    output.mkdir(parents=True,exist_ok=True)
    if args.action=='plot':
        require(not (output/'verification.json').exists(),'Cannot change sealed figure')
        plot(read_json(output/'analysis.json'),output)
        return
    if args.action=='verify' or (output/'verification.json').exists():
        print(json.dumps(verify(output)))
        return
    result,evidence=collect()
    write_json(output/'analysis.json',result)
    for name,key in [('per_seed_metrics.csv','per_seed'),('aggregate_metrics.csv','aggregate'),('baseline_gnn_comparison.csv','comparisons')]:
        write_csv(output/name,result[key])
    if args.plot_python:
        subprocess.run([args.plot_python,'-B','-X','utf8',str(Path(__file__).resolve()),'plot','--output',str(output)],check=True)
    else:
        plot(result,output)
    names=['analysis.json','per_seed_metrics.csv','aggregate_metrics.csv','baseline_gnn_comparison.csv']
    names += [f'figure4_current.{s}' for s in ('png','pdf','svg')]
    evidence.recheck()
    write_json(output/'verification.json',dict(status='PASS',standard_only=True,fresh_training_or_gnn_inference=False,
               evidence_sha256=evidence.hashes,output_sha256={n:sha256(output/n) for n in names}))
    print(json.dumps(verify(output)))


if __name__=='__main__':
    main()
