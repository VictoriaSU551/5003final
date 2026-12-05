"""Reaggregate verified Figure 7 Synthetic predictions without training or GPU use."""
import argparse
import ast
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import statistics

ROOT = Path(__file__).resolve().parent
SCALES = (1, 2, 4, 8)
SEEDS = (0, 1, 2)
BASELINE_VARIANTS = ('ols_intercept', 'ols_origin_sensitivity')
BASELINE_CHECKS = ('independent_process_model_reload', 'coefficient_svd_check', 'train_only_labels',
                   'split_identity_checked', 'full_test_coverage', 'predictions_and_qerrors_recomputed')
METRICS = ('median_q_error', 'p95_q_error', 'max_q_error')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value):
    temporary = Path(path).with_suffix('.json.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    os.replace(temporary, path)


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def digest(value, compact=True):
    options = {'separators': (',', ':'), 'ensure_ascii': False} if compact else {}
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False, **options).encode()).hexdigest()


class Evidence:
    def __init__(self):
        self.hashes = {}

    def bind(self, path, expected=None):
        path = Path(path).resolve()
        actual = sha256(path)
        require(expected is None or actual == expected, f'Changed evidence: {path}')
        require(str(path) not in self.hashes or self.hashes[str(path)] == actual, f'Evidence changed during read: {path}')
        self.hashes[str(path)] = actual
        return actual

    def json(self, path, expected=None):
        self.bind(path, expected)
        return read_json(path)

    def artifacts(self, directory, hashes, required):
        require(isinstance(hashes, dict) and set(required).issubset(hashes), 'Missing required artifact hashes')
        directory = Path(directory).resolve()
        for relative, expected in hashes.items():
            path = (directory/relative).resolve()
            require(path.is_relative_to(directory), 'Artifact path escapes its evidence directory')
            self.bind(path, expected)

    def recheck(self):
        for path, expected in self.hashes.items():
            require(sha256(path) == expected, f'Evidence changed during aggregation: {path}')


def workload(scale):
    return 'synthetic_c8220' if scale == 1 else f'synthetic_repl_{SCALES.index(scale)}_c8220'


def relative_input(scale):
    return f'data/runs/deepdb_augmented/imdb/{workload(scale)}.json'


def load_identity(root, directory, evidence):
    directory = Path(directory)
    report = evidence.json(directory/'report.json')
    require(report.get('status') == 'PASS', 'SQL identity audit is not PASS')
    fields = ('jobs', 'sources', 'packages', 'parser_flags', 'receipt_sha256', 'scales')
    require(report.get('binding_sha256') == digest({key:report[key] for key in fields}), 'SQL identity binding mismatch')
    evidence.artifacts(directory, report['artifacts'], ('identity.sqlite', 'common_unique_sql.jsonl', 'all_common_sql.jsonl'))
    independent_path=directory/'independent_verification.json'
    require(independent_path.is_file(), 'Missing independent SQL identity verification receipt')
    independent=evidence.json(independent_path)
    require(independent.get('status')=='PASS' and independent.get('original_artifacts_unchanged') is True and
            independent.get('parent_report_sha256')==evidence.hashes[str((directory/'report.json').resolve())] and
            independent.get('parent_binding_sha256')==report['binding_sha256'] and
            independent.get('mapped_records_verified')==sum(row['mapped_queries'] for row in report['scales']) and
            independent.get('strict_unique_common_sql')==report['intersection']['strict_unique_common_sql'],
            'Independent SQL identity receipt does not match the completed parent report')
    require(all(independent.get('artifact_sha256',{}).get(name)==report['artifacts'][name]
                for name in ('identity.sqlite','common_unique_sql.jsonl','all_common_sql.jsonl')),
            'Independent SQL mapping artifact hashes differ')
    jobs = {row['scale']:row for row in report['jobs']}
    summaries = {row['scale']:row for row in report['scales']}
    require(len(report['jobs']) == len(report['scales']) == 4 and set(jobs) == set(summaries) == set(SCALES),
            'Identity scale coverage is incomplete or duplicated')
    input_hashes, mappings = {}, {}
    connection = sqlite3.connect((directory/'identity.sqlite').resolve().as_uri()+'?mode=ro', uri=True)
    connection.row_factory = sqlite3.Row
    try:
        states = list(connection.execute('SELECT scale,status,report_json FROM scales'))
        require(len(states) == 4 and {row['scale'] for row in states} == set(SCALES), 'SQLite scale coverage mismatch')
        for row in states:
            require(row['status'] == 'PASS' and json.loads(row['report_json']) == summaries[row['scale']], 'SQLite scale receipt mismatch')
        for scale in SCALES:
            relative = relative_input(scale)
            path = (Path(root)/relative).resolve()
            published = Path(jobs[scale]['paths']['deepdb_augmented']).resolve()
            require(path == published, 'SQL mapping refers to a different input path')
            expected = jobs[scale]['expected_sha256'][str(published)]
            require(summaries[scale].get('status') == 'PASS' and
                    summaries[scale]['published_input_sha256'].get(str(published)) == expected, 'Identity input receipt mismatch')
            input_hashes[relative] = evidence.bind(path, expected)
            rows = [dict(row) for row in connection.execute('''SELECT m.*,r.sql,r.disposition,r.sql_sha256 raw_sql_sha256
                FROM mappings m JOIN raw_queries r USING(scale,raw_locator) WHERE m.scale=? ORDER BY m.deepdb_row''', (scale,))]
            count = summaries[scale]['mapped_queries']
            require(len(rows) == count == connection.execute('SELECT count(*) FROM mappings WHERE scale=?',(scale,)).fetchone()[0],
                    'Missing or duplicated joined SQL mappings')
            require([r['deepdb_row'] for r in rows] == list(range(count)) and
                    [r['parsed_row'] for r in rows] == list(range(count)) and
                    len({r['raw_locator'] for r in rows}) == count, 'Missing/extra/duplicate mapping sample indices')
            for row in rows:
                require(row['disposition'] == 'ACCEPTED' and row['sql_sha256'] == row['raw_sql_sha256'] ==
                        hashlib.sha256(row['sql'].encode()).hexdigest(), 'SQL identity hash or accepted disposition mismatch')
            mappings[scale] = rows
    finally:
        connection.close()
    counts = {scale:Counter(row['sql_sha256'] for row in rows) for scale, rows in mappings.items()}
    common = set.intersection(*(set(values) for values in counts.values()))
    strict = {key for key in common if all(counts[scale][key] == 1 for scale in SCALES)}
    require(len(strict) == report['intersection']['strict_unique_common_sql'] and strict, 'Strict common SQL population mismatch/empty')
    expected_rows = {key:[] for key in strict}
    sql_by_hash = {}
    for scale, rows in mappings.items():
        for row in rows:
            if row['sql_sha256'] in strict:
                key = row['sql_sha256']
                require(key not in sql_by_hash or sql_by_hash[key] == row['sql'], 'SQL collision across scales')
                sql_by_hash[key] = row['sql']
                expected_rows[key].append({field:row[field] for field in ('scale','raw_locator','parsed_row','deepdb_row')})
    seen = set()
    with (directory/'common_unique_sql.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            key = row['sql_sha256']
            require(key in strict and key not in seen and row.get('unique_in_every_scale') is True and
                    row['sql'] == sql_by_hash[key] and row['rows'] == expected_rows[key], 'Strict common SQL mapping mismatch/duplicate')
            seen.add(key)
    require(seen == strict, 'Missing strict common SQL entries')
    return mappings, strict, input_hashes


def quantile(sorted_values, fraction):
    position = (len(sorted_values)-1)*fraction
    lower = int(position)
    upper = min(lower+1, len(sorted_values)-1)
    return sorted_values[lower]+(sorted_values[upper]-sorted_values[lower])*(position-lower)


def metrics(rows):
    require(bool(rows), 'Empty evaluation population')
    q = sorted(float(row['q_error']) for row in rows)
    return dict(queries=len(q), median_q_error=quantile(q,.5), p95_q_error=quantile(q,.95),
                max_q_error=q[-1], clipped_predictions=sum(int(row.get('was_clipped',0)) for row in rows))


def compare_metrics(actual, expected, tolerance=1e-12):
    require(actual['queries'] == expected['queries'], 'Full-workload receipt query count differs')
    for key in METRICS:
        require(math.isclose(actual[key], expected[key], rel_tol=tolerance, abs_tol=1e-12), f'Recomputed {key} differs from verified receipt')
    if 'clipped_predictions' in expected:
        require(actual['clipped_predictions'] == expected['clipped_predictions'], 'Clipped prediction count differs')


def finite_positive(value):
    value = float(value)
    require(math.isfinite(value) and value > 0, 'Nonfinite/nonpositive runtime or prediction')
    return value


def attach_predictions(rows, mapping, method, seed, scale, strict):
    require(len(rows) == len(mapping), 'Missing/extra full-workload predictions')
    by_index = {}
    for row in rows:
        index = row['sample_index']
        require(type(index) is int and index not in by_index, 'Duplicate/noninteger prediction sample index')
        by_index[index] = row
    require(set(by_index) == set(range(len(mapping))), 'Missing/extra prediction sample index')
    result = []
    for identity in mapping:
        row = by_index[identity['deepdb_row']]
        y, p = finite_positive(row['runtime_seconds']), finite_positive(row['predicted_seconds'])
        q = max(y/p, p/y)
        require(math.isfinite(float(row['q_error'])) and math.isclose(float(row['q_error']), q, rel_tol=1e-12), 'Incorrect stored Q-error')
        result.append(dict(method=method, seed=seed, scale=scale, workload=workload(scale),
                           sample_index=row['sample_index'], raw_locator=identity['raw_locator'],
                           sql_sha256=identity['sql_sha256'], strict_common=int(identity['sql_sha256'] in strict),
                           runtime_seconds=y, predicted_seconds=p, q_error=q, was_clipped=int(row.get('was_clipped',0)),
                           prediction_plan_sha256=row.get('plan_sha256',''), parsed_plan_sha256=identity['plan_sha256']))
    return result


def load_baseline(root, directory, evidence, mappings, strict, input_hashes):
    directory = Path(directory)
    manifest_path = directory/'manifest.json'
    manifest = evidence.json(manifest_path)
    evidence.bind(Path(root)/'scaled_optimizer_baseline.py', manifest['source_sha256'])
    require(all(manifest['inputs'].get(key) == value for key,value in input_hashes.items()), 'Baseline/SQL input SHA mismatch')
    floor = finite_positive(manifest['protocol']['positive_prediction_floor_seconds'])
    result = []
    for seed in SEEDS:
        selected = [job for job in manifest['jobs'] if job['id'] == f'main_imdb_s{seed}']
        require(len(selected) == 1, 'Missing/duplicate baseline job')
        job = selected[0]
        require(job['scope'] == 'main' and job['held_out'] == 'imdb' and job['seed'] == seed and
                set(input_hashes).issubset(job['test_paths']) and job['train_paths'] and
                not set(job['train_paths']) & set(job['test_paths']) and
                all(Path(path).parent.name != 'imdb' for path in job['train_paths']), 'Baseline train/test or seed protocol mismatch')
        run = directory/'jobs'/job['id']
        receipt = evidence.json(run/'verification.json')
        require(receipt.get('status') == 'PASS' and receipt.get('job_id') == job['id'] and
                receipt.get('manifest_sha256') == evidence.hashes[str(manifest_path.resolve())] and
                all(receipt.get(key) is True for key in BASELINE_CHECKS), 'Baseline is not independently verified')
        summary = evidence.json(run/'summary.json', receipt['summary_sha256'])
        required = ['config.json']+[f'{variant}.json' for variant in BASELINE_VARIANTS]
        required += [f'{variant}_{Path(path).stem}.csv' for variant in BASELINE_VARIANTS for path in job['test_paths']]
        evidence.artifacts(run, summary['artifact_hashes'], required)
        require(evidence.json(run/'config.json') == dict(job=job,manifest_sha256=evidence.hashes[str(manifest_path.resolve())]),
                'Baseline job configuration binding mismatch')
        for variant in BASELINE_VARIANTS:
            require(set(receipt['results'][variant]) == {Path(path).stem for path in job['test_paths']}, 'Baseline receipt workload coverage mismatch')
            model = evidence.json(run/f'{variant}.json')
            for scale in SCALES:
                with (run/f'{variant}_{workload(scale)}.csv').open(newline='',encoding='utf-8') as stream:
                    rows = list(csv.DictReader(stream))
                for row in rows:
                    row['sample_index'] = int(row['sample_index'])
                    row['was_clipped'] = int(row['was_clipped'])
                    raw = float(model['intercept_seconds'])+float(model['slope'])*float(row['optimizer_cost'])
                    require(math.isfinite(raw) and math.isclose(raw,float(row['raw_predicted_seconds']),rel_tol=1e-13,abs_tol=1e-13) and
                            max(raw,floor) == float(row['predicted_seconds']) and row['was_clipped'] == int(raw < floor), 'Reloaded coefficient prediction mismatch')
                    require(len(row['plan_sha256']) == 64 and all(char in '0123456789abcdef' for char in row['plan_sha256']), 'Invalid plan identity hash')
                attached = attach_predictions(rows,mappings[scale],f'scaled_optimizer_{variant}',seed,scale,strict)
                actual = metrics(attached)
                compare_metrics(actual,receipt['results'][variant][workload(scale)])
                compare_metrics(actual,summary['variants'][variant]['tests'][workload(scale)])
                result.extend(attached)
    # Same published row must retain the same label/plan fingerprint across all seeds and variants.
    identities = {}
    for row in result:
        key=(row['scale'],row['sample_index'])
        value=(row['runtime_seconds'],row['prediction_plan_sha256'])
        require(key not in identities or identities[key] == value, 'Baseline row identity differs across seeds/variants')
        identities[key]=value
    return result


def load_gnn(directory, evidence, mappings, strict, input_hashes):
    """Read completed engine receipts only; no checkpoint unpickling or Torch import."""
    result, pending = [], []
    directory = Path(directory) if directory is not None else None
    manifest = None
    for mode in ('deepdb','exact'):
        for seed in SEEDS:
            job_id = f'imdb_{mode}_s{seed}'
            run = directory/'jobs'/job_id if directory is not None else None
            if run is None or not (run/'verification.json').exists():
                state = read_json(run/'state.json').get('status','PENDING') if run is not None and (run/'state.json').exists() else 'PENDING'
                require(state != 'VERIFIED', 'GNN marked VERIFIED but verification receipt is missing')
                pending.append(dict(job_id=job_id,status=state,reason='No complete VERIFIED receipt; no predictions used'))
                continue
            if manifest is None:
                manifest=evidence.json(directory/'manifest.json')
                require(manifest['binding_sha256'] == digest({k:v for k,v in manifest.items() if k!='binding_sha256'},compact=False), 'GNN manifest digest mismatch')
                require(all(manifest['inputs'].get(k)==v for k,v in input_hashes.items()), 'GNN/SQL input SHA mismatch')
            selected=[job for job in manifest['jobs'] if job['id']==job_id]
            require(len(selected)==1, 'GNN job missing/duplicated in manifest')
            job=selected[0]
            require(job['mode']==mode and job['seed']==seed and job['held_out_database']=='imdb' and
                    set(input_hashes).issubset(job['test_paths']) and not set(job['train_paths']) & set(job['test_paths']) and
                    all(Path(p).parent.name!='imdb' for p in job['train_paths']), 'GNN job protocol mismatch')
            receipt=evidence.json(run/'verification.json')
            checkpoint=receipt.get('checkpoint',{})
            epoch, unimproved=checkpoint.get('epochs_completed'),checkpoint.get('epochs_without_improvement')
            target,patience=manifest['protocol']['target_epochs'],manifest['protocol']['early_stopping_patience']
            require(receipt.get('status')=='VERIFIED' and receipt.get('job_id')==job_id and
                    receipt.get('manifest_sha256')==manifest['binding_sha256'] and checkpoint.get('finished') is True and
                    type(epoch) is int and type(unimproved) is int and 1<=epoch<=target and unimproved>=0 and
                    (epoch==target or unimproved>patience) and receipt.get('checkpoint_reload_matches') is True and
                    receipt.get('metrics_independently_verified') is True, 'GNN receipt is not a complete independently verified model')
            names={Path(p).stem for p in job['test_paths']}
            require(set(receipt['test_results'])==names, 'GNN full-test coverage mismatch')
            for path in job['test_paths']:
                value=receipt['test_results'][Path(path).stem]
                require(value.get('scope')==job['test_scopes'][path] and
                        type(value.get('queries')) is int and value['queries']>0, 'GNN test scope/count mismatch')
            evidence.artifacts(run,receipt['artifacts'],{'binding.json','model.pt','model.csv','model_label_norm.pkl'} |
                               {f'test_model_{name}.csv' for name in names})
            require(evidence.json(run/'binding.json')==dict(manifest_sha256=manifest['binding_sha256'],job=job), 'GNN job binding mismatch')
            stats=directory/'statistics/imdb/statistics.json'
            stats_receipt=evidence.json(stats.with_name('binding.json'))
            require(stats_receipt['binding']==dict(manifest_sha256=manifest['binding_sha256'],train_paths=job['train_paths']) and
                    stats_receipt['sha256']==receipt['statistics_sha256'], 'GNN statistics binding mismatch')
            evidence.bind(stats,receipt['statistics_sha256'])
            csv.field_size_limit(100_000_000)
            for scale in SCALES:
                with (run/f'test_model_{workload(scale)}.csv').open(newline='',encoding='utf-8') as stream:
                    records=list(csv.DictReader(stream))
                require(len(records)==1,'Expected one GNN evaluation record')
                record=records[0]
                columns=[ast.literal_eval(record[key]) for key in ('val_sample_idxs','val_labels','val_preds')]
                require(len({len(c) for c in columns})==1,'GNN prediction column lengths differ')
                rows=[dict(sample_index=i,runtime_seconds=y,predicted_seconds=p,q_error=max(finite_positive(y)/finite_positive(p),p/y))
                      for i,y,p in zip(*columns)]
                attached=attach_predictions(rows,mappings[scale],f'zero_shot_{mode}',seed,scale,strict)
                compare_metrics(metrics(attached),receipt['test_results'][workload(scale)],tolerance=1e-5)
                compare_metrics(metrics(attached),dict(queries=len(rows),**{key:float(record[f'val_median_q_error_{q}'])
                                for key,q in zip(METRICS,(50,95,100))}),tolerance=1e-5)
                result.extend(attached)
    return result,pending


def aggregate(rows):
    groups=defaultdict(list)
    for row in rows:
        key=(row['method'],int(row['seed']),int(row['scale']))
        groups[(*key,'full')].append(row)
        if int(row['strict_common']): groups[(*key,'strict_common_sql')].append(row)
    per_seed=[]
    for (method,seed,scale,subset),values in sorted(groups.items()):
        per_seed.append(dict(method=method,seed=seed,scale=scale,subset=subset,**metrics(values)))
    grouped=defaultdict(list)
    for row in per_seed: grouped[(row['method'],row['scale'],row['subset'])].append(row)
    summary=[]
    for (method,scale,subset),values in sorted(grouped.items()):
        require(len({r['seed'] for r in values})==len(values),'Duplicate seed in aggregation')
        row=dict(method=method,scale=scale,subset=subset,seeds=[r['seed'] for r in values],
                 complete_three_seed_group=len(values)==3,queries_per_seed=[r['queries'] for r in values])
        for metric in METRICS:
            numbers=[r[metric] for r in values]
            row[metric+'_mean']=statistics.mean(numbers)
            row[metric+'_sample_sd']=statistics.stdev(numbers) if len(numbers)>1 else None
        summary.append(row)
    return per_seed,summary


def write_csv(path, rows):
    require(bool(rows),'Cannot publish an empty result CSV')
    with Path(path).open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def run(root, identity_dir, baseline_dir, output, gnn_dir=None):
    output=Path(output)
    output.mkdir(parents=True,exist_ok=False)
    report=dict(status='RUNNING',started_utc=datetime.now(timezone.utc).isoformat(),
                scope='Figure 7 Synthetic prediction reaggregation; not full-paper completion',
                protocol={'full':'Every official valid query, separately at 1x/2x/4x/8x',
                          'strict_common_sql':'Sensitivity only: identical exact SQL uniquely present at all four scales',
                          'aggregation':'Per-seed workload Q-errors, then arithmetic mean and sample SD (ddof=1) of each metric across seeds; never pooled across seeds',
                          'baseline':'Source-only local OLS reconstruction; intercept primary and origin sensitivity both retained',
                          'seeds':'Local IDs 0/1/2, not established author seeds; no refitting',
                          'gnn':'Only complete VERIFIED receipts with full budget/early stopping and independent reload checks'})
    write_json(output/'report.json',report)
    try:
        evidence=Evidence(); evidence.bind(__file__)
        mappings,strict,input_hashes=load_identity(root,identity_dir,evidence)
        rows=load_baseline(root,baseline_dir,evidence,mappings,strict,input_hashes)
        gnn,pending=load_gnn(gnn_dir,evidence,mappings,strict,input_hashes)
        baseline_labels={(r['scale'],r['sample_index']):r['runtime_seconds'] for r in rows}
        for row in gnn:
            require(math.isclose(row['runtime_seconds'],baseline_labels[row['scale'],row['sample_index']],rel_tol=1e-5),
                    'GNN label differs from the verified published-row baseline label')
        rows.extend(gnn)
        per_seed,summary=aggregate(rows)
        write_csv(output/'per_query.csv',rows)
        write_csv(output/'per_seed.csv',per_seed)
        write_csv(output/'summary.csv',summary)
        evidence.recheck()
        report.update(status='PASS',query_rows=len(rows),strict_common_queries_per_scale=len(strict),
                      full_queries_per_scale={str(s):len(mappings[s]) for s in SCALES},gnn_pending=pending,
                      per_seed=per_seed,summary=summary,input_sha256=evidence.hashes,
                      artifacts={name:sha256(output/name) for name in ('per_query.csv','per_seed.csv','summary.csv')},
                      finished_utc=datetime.now(timezone.utc).isoformat())
        report['result_binding_sha256']=digest({k:v for k,v in report.items() if k!='result_binding_sha256'})
        write_json(output/'report.json',report)
        return report
    except BaseException as error:
        report.update(status='FAIL',error=f'{type(error).__name__}: {error}')
        write_json(output/'report.json',report)
        raise


def verify(output):
    output=Path(output)
    report=read_json(output/'report.json')
    require(report.get('status')=='PASS','Aggregation did not complete')
    require(report['result_binding_sha256']==digest({k:v for k,v in report.items() if k!='result_binding_sha256'}),'Result report binding changed')
    evidence=Evidence()
    for path,expected in report['input_sha256'].items(): evidence.bind(path,expected)
    evidence.artifacts(output,report['artifacts'],('per_query.csv','per_seed.csv','summary.csv'))
    with (output/'per_query.csv').open(newline='',encoding='utf-8') as stream: rows=list(csv.DictReader(stream))
    require(len(rows)==report['query_rows'],'Output query count differs')
    for row in rows:
        y,p=finite_positive(row['runtime_seconds']),finite_positive(row['predicted_seconds'])
        require(math.isclose(float(row['q_error']),max(y/p,p/y),rel_tol=1e-12),'Output Q-error differs')
    per_seed,summary=aggregate(rows)
    require(per_seed==report['per_seed'] and summary==report['summary'],'Independent result reaggregation differs')
    return dict(status='PASS',query_rows=len(rows),result_binding_sha256=report['result_binding_sha256'],
                checked_input_files=len(evidence.hashes),gnn_pending=report['gnn_pending'])


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('run','verify'))
    parser.add_argument('--identity-dir',type=Path,default=ROOT/'output/full_reproduction/figure7_identity_full_v1')
    parser.add_argument('--baseline-dir',type=Path,default=ROOT/'output/full_reproduction/scaled_optimizer')
    parser.add_argument('--gnn-dir',type=Path,default=ROOT/'output/full_reproduction')
    parser.add_argument('--output',type=Path,default=ROOT/'output/full_reproduction/figure7_results')
    args=parser.parse_args(argv)
    if args.action=='run':
        value=run(ROOT,args.identity_dir,args.baseline_dir,args.output,gnn_dir=args.gnn_dir)
        value={key:value[key] for key in ('status','query_rows','strict_common_queries_per_scale','gnn_pending')}
    else: value=verify(args.output)
    print(json.dumps(value,indent=2))
    return 0


if __name__=='__main__':
    raise SystemExit(main())
