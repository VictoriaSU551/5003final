import csv
import hashlib
import json
from pathlib import Path
import sqlite3

import pytest

import figure7_results as subject


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


@pytest.fixture
def fixture(tmp_path):
    root, identity, baseline = tmp_path, tmp_path/'identity', tmp_path/'baseline'
    identity.mkdir()
    source = root/'scaled_optimizer_baseline.py'
    source.write_text('# baseline fixture')
    db = sqlite3.connect(identity/'identity.sqlite')
    db.executescript('''CREATE TABLE mappings(scale,raw_locator,parsed_row,deepdb_row,sql_sha256,plan_sha256);
        CREATE TABLE raw_queries(scale,raw_locator,sql_sha256,sql,disposition);
        CREATE TABLE scales(scale,status,report_json);''')
    jobs, scales, inputs, common = [], [], {}, []
    mapping = {}
    for scale in (1, 2, 4, 8):
        name = 'synthetic_c8220' if scale == 1 else f'synthetic_repl_{(1,2,4,8).index(scale)}_c8220'
        relative = f'data/runs/deepdb_augmented/imdb/{name}.json'
        dump(root/relative, {'fixture_scale': scale})
        inputs[relative] = sha(root/relative)
        paths = {'deepdb_augmented': str(root/relative)}
        hashes = {str(root/relative): inputs[relative]}
        jobs.append(dict(scale=scale, paths=paths, expected_sha256=hashes))
        summary = dict(scale=scale, status='PASS', mapped_queries=3, published_input_sha256=hashes)
        scales.append(summary)
        db.execute('INSERT INTO scales VALUES (?,?,?)', (scale, 'PASS', json.dumps(summary)))
        for idx in range(3):
            sql = f'SELECT {idx}' if idx < 2 else f'SELECT {scale}, {idx}'
            sql_hash = hashlib.sha256(sql.encode()).hexdigest()
            db.execute('INSERT INTO mappings VALUES (?,?,?,?,?,?)', (scale, idx+5, idx, idx, sql_hash, 'a'*64))
            db.execute('INSERT INTO raw_queries VALUES (?,?,?,?,?)', (scale, idx+5, sql_hash, sql, 'ACCEPTED'))
            mapping[scale, idx] = dict(scale=scale, raw_locator=idx+5, parsed_row=idx, deepdb_row=idx)
    db.commit(); db.close()
    for idx in range(2):
        sql = f'SELECT {idx}'
        common.append(dict(sql=sql, sql_sha256=hashlib.sha256(sql.encode()).hexdigest(),
                           unique_in_every_scale=True, rows=[mapping[scale, idx] for scale in (1,2,4,8)]))
    common.sort(key=lambda row: row['sql_sha256'])
    for name in ('common_unique_sql.jsonl', 'all_common_sql.jsonl'):
        (identity/name).write_text(''.join(json.dumps(row)+'\n' for row in common))
    identity_report = dict(status='PASS', jobs=jobs, scales=scales, sources={}, packages={}, parser_flags={},
                           receipt_sha256={}, intersection={'strict_unique_common_sql':2},
                           artifacts={p.name:sha(p) for p in identity.iterdir()})
    identity_report['binding_sha256'] = digest({key:identity_report[key] for key in
        ('jobs','sources','packages','parser_flags','receipt_sha256','scales')})
    dump(identity/'report.json', identity_report)
    dump(identity/'independent_verification.json', dict(status='PASS',parent_report_sha256=sha(identity/'report.json'),
        parent_binding_sha256=identity_report['binding_sha256'],artifact_sha256=identity_report['artifacts'],
        original_artifacts_unchanged=True,mapped_records_verified=12,strict_unique_common_sql=2))
    baseline_jobs = [dict(id=f'main_imdb_s{seed}', scope='main', held_out='imdb', seed=seed,
                         train_paths=['data/runs/deepdb_augmented/source/train.json'], test_paths=list(inputs))
                     for seed in (0,1,2)]
    manifest = dict(inputs=inputs, source_sha256=sha(source), jobs=baseline_jobs,
                    protocol={'positive_prediction_floor_seconds':1e-6})
    dump(baseline/'manifest.json', manifest)
    for job in baseline_jobs:
        run = baseline/'jobs'/job['id']
        dump(run/'config.json', dict(job=job, manifest_sha256=sha(baseline/'manifest.json')))
        summary = {'variants':{}, 'artifact_hashes':{}}
        results = {}
        for variant in subject.BASELINE_VARIANTS:
            summary['variants'][variant] = {'tests':{}}
            results[variant] = {}
            dump(run/f'{variant}.json', {'slope':0, 'intercept_seconds':job['seed']+1})
            for relative in inputs:
                name = Path(relative).stem
                records = []
                with (run/f'{variant}_{name}.csv').open('w', newline='') as stream:
                    writer = csv.DictWriter(stream, fieldnames=('sample_index','plan_sha256','optimizer_cost',
                        'runtime_seconds','raw_predicted_seconds','predicted_seconds','was_clipped','q_error'))
                    writer.writeheader()
                    for idx in range(3):
                        y, p = float(idx+1), float(job['seed']+1)
                        row = dict(sample_index=idx,plan_sha256='a'*64,optimizer_cost=100,
                                   runtime_seconds=y,raw_predicted_seconds=p,predicted_seconds=p,
                                   was_clipped=0,q_error=max(y/p,p/y))
                        writer.writerow(row)
                        records.append(row)
                # Tiny hand-computed values, independent of the new aggregator.
                q = sorted(row['q_error'] for row in records)
                value = dict(queries=3,median_q_error=q[1],p95_q_error=q[1]+.9*(q[2]-q[1]),
                             max_q_error=q[2],clipped_predictions=0)
                summary['variants'][variant]['tests'][name] = results[variant][name] = value
        summary['artifact_hashes'] = {p.name:sha(p) for p in run.iterdir()}
        dump(run/'summary.json', summary)
        receipt = dict(status='PASS',job_id=job['id'],manifest_sha256=sha(baseline/'manifest.json'),
                       summary_sha256=sha(run/'summary.json'),results=results)
        receipt.update({key:True for key in subject.BASELINE_CHECKS})
        dump(run/'verification.json', receipt)
    return root, identity, baseline


def test_full_and_common_arithmetic_and_independent_verify(fixture):
    root, identity, baseline = fixture
    report = subject.run(root, identity, baseline, root/'results', gnn_dir=None)
    assert report['status'] == 'PASS'
    assert report['query_rows'] == 72 and report['strict_common_queries_per_scale'] == 2
    rows = report['summary']
    selected = next(r for r in rows if r['method']=='scaled_optimizer_ols_intercept' and r['scale']==1 and r['subset']=='full')
    assert selected['median_q_error_mean'] == pytest.approx((2+1.5+1.5)/3)
    assert selected['median_q_error_sample_sd'] == pytest.approx((1/12)**.5)
    assert subject.verify(root/'results')['status'] == 'PASS'
    assert len(report['gnn_pending']) == 6


@pytest.mark.parametrize('damage', ['duplicate','missing','extra','wrong_q','nonpositive'])
def test_predictions_fail_closed(fixture, damage):
    root, identity, baseline = fixture
    path = baseline/'jobs/main_imdb_s0/ols_intercept_synthetic_c8220.csv'
    with path.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    if damage == 'duplicate': rows[1]['sample_index'] = rows[0]['sample_index']
    elif damage == 'missing': rows.pop()
    elif damage == 'extra': rows.append(dict(rows[-1],sample_index='3'))
    elif damage == 'wrong_q': rows[0]['q_error'] = '9'
    else: rows[0]['predicted_seconds'] = '0'
    with path.open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    # Renew container hashes to test semantic validation, not only SHA rejection.
    summary_path = path.parent/'summary.json'
    summary = json.loads(summary_path.read_text()); summary['artifact_hashes'][path.name] = sha(path)
    dump(summary_path,summary)
    receipt_path = path.parent/'verification.json'
    receipt = json.loads(receipt_path.read_text()); receipt['summary_sha256'] = sha(summary_path); dump(receipt_path,receipt)
    with pytest.raises(ValueError): subject.run(root,identity,baseline,root/'results',gnn_dir=None)
    assert json.loads((root/'results/report.json').read_text())['status'] == 'FAIL'


@pytest.mark.parametrize('damage', ['mapping_hash','input_hash','receipt_flag','summary_metric','common_row',
                                  'independent_missing','independent_parent','independent_status'])
def test_evidence_bindings_fail_closed(fixture, damage):
    root, identity, baseline = fixture
    if damage == 'mapping_hash':
        with (identity/'identity.sqlite').open('ab') as stream: stream.write(b'changed')
    elif damage == 'input_hash':
        (root/'data/runs/deepdb_augmented/imdb/synthetic_c8220.json').write_text('changed')
    elif damage in ('receipt_flag','summary_metric'):
        path = baseline/'jobs/main_imdb_s0/verification.json'; receipt=json.loads(path.read_text())
        if damage == 'receipt_flag': receipt['train_only_labels']=False
        else: receipt['results']['ols_intercept']['synthetic_c8220']['median_q_error']=99
        dump(path,receipt)
    elif damage == 'common_row':
        path=identity/'common_unique_sql.jsonl'
        rows=[json.loads(line) for line in path.read_text().splitlines()]
        rows[0]['rows'][0]['deepdb_row']=2
        path.write_text(''.join(json.dumps(row)+'\n' for row in rows))
        report=json.loads((identity/'report.json').read_text()); report['artifacts'][path.name]=sha(path)
        dump(identity/'report.json',report)
        path=identity/'independent_verification.json'; receipt=json.loads(path.read_text())
        receipt['parent_report_sha256']=sha(identity/'report.json'); receipt['artifact_sha256']=report['artifacts']
        dump(path,receipt)
    elif damage == 'independent_missing': (identity/'independent_verification.json').unlink()
    else:
        path=identity/'independent_verification.json'; receipt=json.loads(path.read_text())
        if damage == 'independent_parent': receipt['parent_report_sha256']='0'*64
        else: receipt['status']='RUNNING'
        dump(path,receipt)
    with pytest.raises(ValueError): subject.run(root,identity,baseline,root/'results',gnn_dir=None)


def test_gnn_partial_is_pending_and_never_a_result(fixture):
    root, identity, baseline=fixture
    gnn=root/'gnn'; dump(gnn/'manifest.json',{'jobs':[]})
    dump(gnn/'jobs/imdb_deepdb_s0/state.json',{'status':'PARTIAL'})
    report=subject.run(root,identity,baseline,root/'results',gnn_dir=gnn)
    assert all(r['method'].startswith('scaled_optimizer_') for r in report['summary'])
    assert any(r['job_id']=='imdb_deepdb_s0' and r['status']=='PARTIAL' for r in report['gnn_pending'])


def test_reject_output_overwrite_and_changed_output(fixture):
    root,identity,baseline=fixture
    subject.run(root,identity,baseline,root/'results',gnn_dir=None)
    with pytest.raises(FileExistsError): subject.run(root,identity,baseline,root/'results',gnn_dir=None)
    (root/'results/per_query.csv').write_text('changed')
    with pytest.raises(ValueError): subject.verify(root/'results')


def make_verified_gnn(root, baseline):
    directory=root/'gnn'
    inputs=json.loads((baseline/'manifest.json').read_text())['inputs']
    job=dict(id='imdb_deepdb_s0',mode='deepdb',seed=0,held_out_database='imdb',
             train_paths=['data/runs/deepdb_augmented/source/train.json'],test_paths=list(inputs))
    job['test_scopes']={path:'main_zero_shot' if 'repl' not in path else 'figure7_zero_shot_updates' for path in inputs}
    manifest=dict(jobs=[job],inputs=inputs,protocol={'target_epochs':200,'early_stopping_patience':20})
    manifest['binding_sha256']=hashlib.sha256(json.dumps(manifest,sort_keys=True,allow_nan=False).encode()).hexdigest()
    dump(directory/'manifest.json',manifest)
    run=directory/'jobs'/job['id']
    dump(run/'binding.json',dict(manifest_sha256=manifest['binding_sha256'],job=job))
    for name in ('model.pt','model.csv','model_label_norm.pkl'): (run/name).write_text('bound fixture')
    results={}
    for path in inputs:
        name=Path(path).stem
        with (run/f'test_model_{name}.csv').open('w',newline='') as stream:
            row=dict(val_sample_idxs='[2, 0, 1]',val_labels='[3.0, 1.0, 2.0]',val_preds='[1.0, 1.0, 1.0]',
                     val_median_q_error_50=2,val_median_q_error_95=2.9,val_median_q_error_100=3)
            writer=csv.DictWriter(stream,fieldnames=list(row)); writer.writeheader(); writer.writerow(row)
        results[name]=dict(queries=3,median_q_error=2,p95_q_error=2.9,max_q_error=3,scope=job['test_scopes'][path])
    stats=directory/'statistics/imdb/statistics.json'; dump(stats,{'fixture':True})
    dump(stats.with_name('binding.json'),dict(binding={'manifest_sha256':manifest['binding_sha256'],
        'train_paths':job['train_paths']},sha256=sha(stats)))
    receipt=dict(status='VERIFIED',job_id=job['id'],manifest_sha256=manifest['binding_sha256'],
                 checkpoint={'finished':True,'epochs_completed':40,'epochs_without_improvement':21},
                 checkpoint_reload_matches=True,metrics_independently_verified=True,statistics_sha256=sha(stats),
                 artifacts={p.name:sha(p) for p in run.iterdir()},test_results=results)
    dump(run/'verification.json',receipt)
    return directory,run


def test_complete_gnn_uses_sample_ids_not_csv_order(fixture):
    root,identity,baseline=fixture
    directory,_=make_verified_gnn(root,baseline)
    report=subject.run(root,identity,baseline,root/'results',gnn_dir=directory)
    assert report['query_rows']==84 and len(report['gnn_pending'])==5
    group=next(r for r in report['summary'] if r['method']=='zero_shot_deepdb' and r['scale']==1 and r['subset']=='full')
    assert group['median_q_error_mean']==2 and group['median_q_error_sample_sd'] is None
    assert not group['complete_three_seed_group']
    assert subject.verify(root/'results')['status']=='PASS'


@pytest.mark.parametrize('damage',['finished','patience','reload','coverage','artifacts','label','scope'])
def test_incomplete_or_inconsistent_gnn_receipt_fails_closed(fixture,damage):
    root,identity,baseline=fixture
    directory,run=make_verified_gnn(root,baseline)
    receipt=json.loads((run/'verification.json').read_text())
    if damage=='finished': receipt['checkpoint']['finished']=False
    elif damage=='patience': receipt['checkpoint']['epochs_without_improvement']=20
    elif damage=='reload': receipt['checkpoint_reload_matches']=False
    elif damage=='coverage': receipt['test_results'].pop('synthetic_c8220')
    elif damage=='artifacts': receipt['artifacts']={}
    elif damage=='scope': receipt['test_results']['synthetic_c8220']['scope']='wrong'
    else:
        path=run/'test_model_synthetic_c8220.csv'
        text=path.read_text().replace('[3.0, 1.0, 2.0]','[3.0, 1.0, 2.001]')
        path.write_text(text); receipt['artifacts'][path.name]=sha(path)
    dump(run/'verification.json',receipt)
    with pytest.raises(ValueError): subject.run(root,identity,baseline,root/'results',gnn_dir=directory)
