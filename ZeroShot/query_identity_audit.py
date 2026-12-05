"""Prove Figure 7 SQL identities using the unchanged official parser.

`plan` only inspects receipts/source metadata. `run` scans four Synthetic raw
members and their eight published plan files; it never imports Torch or DGL.
"""
import argparse
import ast
import contextlib
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import inspect
import io
import json
import os
from pathlib import Path
import sqlite3
import sys
from types import SimpleNamespace
import warnings
import zipfile

ROOT = Path(__file__).resolve().parent
SCALES = (1, 2, 4, 8)
FLAGS = dict(min_runtime=100, max_runtime=30000, parse_baseline=True, cap_queries=5000,
             parse_join_conds=True, include_zero_card=False, explain_only=False)
ADDED_FIELDS = {'dd_est_card', 'dd_est_children_card', 'est_pg', 'est_deepdb'}
PARSER_SOURCES = ['cross_db_benchmark/benchmark_tools/' + path for path in (
    'postgres/parse_plan.py', 'postgres/plan_operator.py', 'postgres/parse_filter.py',
    'postgres/utils.py', 'utils.py', 'generate_workload.py', 'column_types.py',
    'parse_run.py', 'postgres/combine_plans.py')]
PARSER_SOURCES += ['dbgensetup.py', 'deepdb.py',
                  'data_driven_cardinalities/deepdb/evaluation/augment_cards.py', 'query_identity_audit.py']


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False,
                      allow_nan=False, default=lambda obj: obj.__dict__)


def plain(value):
    return json.loads(canonical(value))


def digest(value):
    return hashlib.sha256(canonical(value).encode('utf-8')).hexdigest()


def namespace(value):
    return json.loads(json.dumps(value), object_hook=lambda item: SimpleNamespace(**item))


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(temporary, path)


class JsonArrayDocument:
    """Bounded incremental decoder for a top-level object containing one array."""
    def __init__(self, stream, array_key, chunk_size=65536, max_value_chars=8 * 1024 * 1024):
        self.stream, self.key = stream, array_key
        self.chunk_size, self.max_value_chars = chunk_size, max_value_chars
        self.buffer, self.eof, self.used = '', False, False
        self.decoder = json.JSONDecoder()
        self.metadata, self.keys = {}, set()
        self._expect('{')
        while True:
            if self._peek() == '}':
                raise ValueError(f'Missing array {array_key}')
            key = self._key()
            if key == array_key:
                self._expect('[')
                break
            self.metadata[key] = self._value()
            self._expect(',')

    def _fill(self):
        chunk = self.stream.read(self.chunk_size)
        if chunk:
            self.buffer += chunk
        else:
            self.eof = True

    def _peek(self):
        while True:
            self.buffer = self.buffer.lstrip(' \t\r\n')
            if self.buffer or self.eof:
                return self.buffer[:1]
            self._fill()

    def _expect(self, character):
        if self._peek() != character:
            raise ValueError(f'Invalid/truncated JSON: expected {character!r}')
        self.buffer = self.buffer[1:]

    def _value(self):
        self._peek()
        while True:
            try:
                value, end = self.decoder.raw_decode(self.buffer)
                # A scalar number may continue in the next chunk (e.g. 1e+3).
                delimited = end < len(self.buffer) and self.buffer[end] in ',]}: \t\r\n'
                if delimited or self.eof and end == len(self.buffer):
                    if end > self.max_value_chars:
                        raise ValueError('JSON value exceeds bounded decoder limit')
                    self.buffer = self.buffer[end:]
                    return value
            except json.JSONDecodeError:
                pass
            if len(self.buffer) > self.max_value_chars:
                raise ValueError('JSON value exceeds bounded decoder limit')
            if self.eof:
                raise ValueError('Invalid/truncated JSON value')
            self._fill()

    def _key(self):
        key = self._value()
        if not isinstance(key, str) or key in self.keys:
            raise ValueError('Invalid or duplicate top-level JSON key')
        self.keys.add(key)
        self._expect(':')
        return key

    def __iter__(self):
        if self.used:
            raise ValueError('JSON array stream can only be consumed once')
        self.used = True
        if self._peek() != ']':
            while True:
                yield self._value()
                if self._peek() == ']':
                    break
                self._expect(',')
        self._expect(']')
        while self._peek() != '}':
            self._expect(',')
            key = self._key()
            self.metadata[key] = self._value()
        self._expect('}')
        if self._peek():
            raise ValueError('Trailing content after JSON document')


class HashingReader(io.RawIOBase):
    def __init__(self, stream):
        self.stream, self.hasher = stream, hashlib.sha256()

    def readable(self):
        return True

    def readinto(self, buffer):
        data = self.stream.read(len(buffer))
        self.hasher.update(data)
        buffer[:len(data)] = data
        return len(data)


@contextlib.contextmanager
def document(binary, key):
    reader = HashingReader(binary)
    with io.TextIOWrapper(io.BufferedReader(reader), encoding='utf-8') as text:
        doc = JsonArrayDocument(text, key)
        yield doc, reader.hasher


def open_index(path):
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    connection.execute('PRAGMA cache_size=-8192')
    connection.execute('PRAGMA temp_store=MEMORY')
    connection.executescript('''
        CREATE TABLE IF NOT EXISTS raw_queries(
            scale INTEGER, raw_locator INTEGER, sql_sha256 TEXT, sql TEXT, query_json TEXT,
            disposition TEXT, reason TEXT, PRIMARY KEY(scale, raw_locator));
        CREATE TABLE IF NOT EXISTS mappings(
            scale INTEGER, raw_locator INTEGER, parsed_row INTEGER, deepdb_row INTEGER,
            sql_sha256 TEXT, plan_sha256 TEXT, PRIMARY KEY(scale, parsed_row));
        CREATE INDEX IF NOT EXISTS mappings_sql ON mappings(sql_sha256, scale);
        CREATE TABLE IF NOT EXISTS scales(scale INTEGER PRIMARY KEY, status TEXT, report_json TEXT);
    ''')
    return connection


class QuerySequence:
    def __init__(self, connection, scale, count):
        self.connection, self.scale, self.count = connection, scale, count

    def __len__(self):
        return self.count

    def __iter__(self):
        cursor = self.connection.execute('SELECT raw_locator,query_json FROM raw_queries WHERE scale=? ORDER BY raw_locator', (self.scale,))
        for row in cursor:
            query = namespace(json.loads(row['query_json']))
            if hasattr(query, '_identity_audit_raw_locator'):
                raise ValueError('Raw query uses reserved audit field')
            query._identity_audit_raw_locator = row['raw_locator']
            self.connection.execute("UPDATE raw_queries SET disposition='VISITED' WHERE scale=? AND raw_locator=?", (self.scale, row['raw_locator']))
            yield query


def stripped_deepdb(plan):
    plan = plain(plan)
    def clean(node):
        for key in ADDED_FIELDS:
            node['plan_parameters'].pop(key, None)
        for child in node.get('children', []):
            clean(child)
    clean(plan)
    return plan


def parser_events(parser):
    path = Path(inspect.getsourcefile(parser))
    # Author regex strings use legacy escapes; inspecting their AST does not
    # change them, and repeating their deprecation warnings adds no evidence.
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='invalid escape sequence', category=DeprecationWarning)
        tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == parser.__name__)
    parents = {child: node for node in ast.walk(function) for child in ast.iter_child_nodes(node)}
    accepts, skips = [], {}
    for node in ast.walk(function):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name) and node.func.value.id == 'parsed_plans'
                and node.func.attr == 'append'):
            accepts.append(node.lineno)
        if isinstance(node, ast.Continue):
            parent = parents[node]
            while not isinstance(parent, ast.If):
                parent = parents[parent]
            skips[node.lineno] = ast.unparse(parent.test)
    if len(accepts) != 1:
        raise ValueError('Official parser accepted-event structure changed')
    return accepts[0], skips


def audit_scale(connection, scale, raw_binary, parsed_path, deepdb_path, expected_hashes, log_path=None):
    """One complete scale, or raise. Partial rows never create a successful scale."""
    from cross_db_benchmark.benchmark_tools.postgres.parse_plan import parse_plans
    if connection.execute('SELECT 1 FROM scales WHERE scale=?', (scale,)).fetchone():
        raise ValueError('Scale already attempted; use a new audit directory')
    connection.execute('INSERT INTO scales VALUES (?, ?, ?)', (scale, 'RUNNING', '{}'))
    connection.commit()
    try:
        with document(raw_binary, 'query_list') as (raw, raw_hash):
            count = 0
            for locator, query in enumerate(raw):
                sql = query.get('sql')
                if not isinstance(sql, str) or not sql:
                    raise ValueError(f'Missing SQL at raw locator {locator}')
                sql_hash = hashlib.sha256(sql.encode('utf-8')).hexdigest()
                connection.execute('INSERT INTO raw_queries VALUES (?,?,?,?,?,?,?)',
                                   (scale, locator, sql_hash, sql, canonical(query), 'NOT_VISITED', None))
                count += 1
            metadata, raw_digest = raw.metadata, raw_hash.hexdigest()
        connection.commit()
        run = namespace({key: metadata[key] for key in ('database_stats', 'run_kwargs')})
        run.query_list = QuerySequence(connection, scale, count)
        accepted_line, skip_lines = parser_events(parse_plans)
        accepted = 0
        sentinel = object()
        with contextlib.ExitStack() as stack:
            documents = []
            for path in (parsed_path, deepdb_path):
                binary = stack.enter_context(Path(path).open('rb'))
                documents.append(stack.enter_context(document(binary, 'parsed_plans')))
            parsed_doc, parsed_hash = documents[0]
            deepdb_doc, deepdb_hash = documents[1]
            parsed_iter, deepdb_iter = iter(parsed_doc), iter(deepdb_doc)
            def observe(frame, event, arg):
                nonlocal accepted
                if frame.f_code is not parse_plans.__code__:
                    return None
                if event == 'line' and frame.f_lineno in skip_lines:
                    query = frame.f_locals['q']
                    connection.execute("UPDATE raw_queries SET disposition='SKIPPED',reason=? WHERE scale=? AND raw_locator=?",
                        (skip_lines[frame.f_lineno], scale, query._identity_audit_raw_locator))
                elif event == 'line' and frame.f_lineno == accepted_line:
                    query = frame.f_locals['q']
                    replayed = plain(frame.f_locals['analyze_plan'])
                    published, augmented = next(parsed_iter, sentinel), next(deepdb_iter, sentinel)
                    if published is sentinel or augmented is sentinel:
                        raise ValueError(f'Missing published row at scale={scale}, accepted={accepted}')
                    if canonical(replayed) != canonical(published):
                        raise ValueError(f'Full parsed plan mismatch scale={scale}, raw={query._identity_audit_raw_locator}, row={accepted}')
                    if canonical(published) != canonical(stripped_deepdb(augmented)):
                        raise ValueError(f'Full DeepDB plan mismatch scale={scale}, row={accepted}')
                    sql_hash = hashlib.sha256(query.sql.encode('utf-8')).hexdigest()
                    connection.execute('INSERT INTO mappings VALUES (?,?,?,?,?,?)',
                        (scale, query._identity_audit_raw_locator, accepted, accepted, sql_hash, digest(published)))
                    connection.execute("UPDATE raw_queries SET disposition='ACCEPTED' WHERE scale=? AND raw_locator=?", (scale, query._identity_audit_raw_locator))
                    accepted += 1
                return observe
            log = stack.enter_context(Path(log_path).open('w', encoding='utf-8')) if log_path else io.StringIO()
            if sys.gettrace() is not None:
                raise ValueError('Run identity audit without another active Python tracer')
            with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                sys.settrace(observe)
                try:
                    replayed, _ = parse_plans(run, **FLAGS)
                finally:
                    sys.settrace(None)
            if len(replayed['parsed_plans']) != accepted:
                raise ValueError('Accepted-event observer count mismatch')
            if next(parsed_iter, sentinel) is not sentinel or next(deepdb_iter, sentinel) is not sentinel:
                raise ValueError('Extra published plan rows after official parser completed')
            expected_metadata = plain({key: replayed[key] for key in ('database_stats', 'run_kwargs')})
            if canonical(parsed_doc.metadata) != canonical(expected_metadata) or canonical(deepdb_doc.metadata) != canonical(expected_metadata):
                raise ValueError('Published metadata differs from official parser enrichment')
            input_hashes = {str(parsed_path): parsed_hash.hexdigest(), str(deepdb_path): deepdb_hash.hexdigest()}
            if any(expected_hashes.get(path) != actual for path, actual in input_hashes.items()):
                raise ValueError('Published input hash differs from existing data receipt')
        if connection.execute("SELECT count(*) FROM raw_queries WHERE scale=? AND disposition='VISITED'", (scale,)).fetchone()[0]:
            raise ValueError('Unclassified parser disposition')
        unvisited = connection.execute("SELECT count(*) FROM raw_queries WHERE scale=? AND disposition='NOT_VISITED'", (scale,)).fetchone()[0]
        if unvisited and accepted != FLAGS['cap_queries']:
            raise ValueError('Unvisited raw rows without the configured query cap')
        connection.execute("UPDATE raw_queries SET disposition='CAP_NOT_VISITED', reason='accepted query cap reached' WHERE scale=? AND disposition='NOT_VISITED'", (scale,))
        counts = {row[0]: row[1] for row in connection.execute('SELECT disposition,count(*) FROM raw_queries WHERE scale=? GROUP BY disposition', (scale,))}
        reasons = {row[0]: row[1] for row in connection.execute("SELECT reason,count(*) FROM raw_queries WHERE scale=? AND disposition='SKIPPED' GROUP BY reason", (scale,))}
        duplicate_groups = connection.execute('SELECT count(*) FROM (SELECT sql_sha256 FROM mappings WHERE scale=? GROUP BY sql_sha256 HAVING count(*)>1)', (scale,)).fetchone()[0]
        raw_duplicates = connection.execute('SELECT count(*) FROM (SELECT sql_sha256 FROM raw_queries WHERE scale=? GROUP BY sql_sha256 HAVING count(*)>1)', (scale,)).fetchone()[0]
        report = dict(scale=scale, status='PASS', raw_queries=count, mapped_queries=accepted,
                      dispositions=counts, skip_conditions=reasons, duplicate_mapped_sql_groups=duplicate_groups,
                      raw_duplicate_sql_groups=raw_duplicates,
                      raw_member_sha256=raw_digest, published_input_sha256=input_hashes,
                      metadata_sha256=digest(expected_metadata), parser_flags=FLAGS)
        connection.execute('UPDATE scales SET status=?,report_json=? WHERE scale=?', ('PASS', canonical(report), scale))
        connection.commit()
        return report
    except BaseException as error:
        connection.execute('UPDATE scales SET status=?,report_json=? WHERE scale=?', ('FAIL', canonical({'error': str(error)}), scale))
        connection.commit()
        raise


def write_intersection(connection, output):
    states = {row[0]: row[1] for row in connection.execute('SELECT scale,status FROM scales')}
    if states != {scale: 'PASS' for scale in SCALES}:
        raise ValueError('All four complete scales must pass before publishing an intersection')
    # Preserve every occurrence in SQLite; no arbitrary first occurrence.
    common = list(connection.execute('SELECT sql_sha256,count(*) n FROM mappings GROUP BY sql_sha256 HAVING count(DISTINCT scale)=4 ORDER BY sql_sha256'))
    strict = [row['sql_sha256'] for row in common if row['n'] == 4]
    with Path(output).open('x', encoding='utf-8') as stream, Path(output).with_name('all_common_sql.jsonl').open('x', encoding='utf-8') as all_stream:
        for item in common:
            sql_hash = item['sql_sha256']
            rows = list(connection.execute('SELECT m.*,r.sql FROM mappings m JOIN raw_queries r USING(scale,raw_locator) WHERE m.sql_sha256=? ORDER BY m.scale', (sql_hash,)))
            if len({row['sql'] for row in rows}) != 1:
                raise ValueError('SQL hash collision or corrupt SQL identity')
            record = canonical({'sql_sha256': sql_hash, 'sql': rows[0]['sql'],
                                'unique_in_every_scale': item['n'] == 4,
                                'rows': [{key: row[key] for key in ('scale', 'raw_locator', 'parsed_row', 'deepdb_row')} for row in rows]}) + '\n'
            all_stream.write(record)
            if item['n'] == 4:
                stream.write(record)
    return dict(all_scale_common_sql=len(common), strict_unique_common_sql=len(strict),
                excluded_nonunique_common_sql=len(common)-len(strict),
                interpretation='Sensitivity subset only; preserve each official full-file result separately')


def make_plan(root=ROOT):
    root = Path(root).resolve()
    raw_receipt_path, receipt_path = root/'data/raw_inventory.json', root/'data/manifest.json'
    raw_receipt = json.loads(raw_receipt_path.read_text(encoding='utf-8'))
    receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
    archive = root/'data/raw.zip'
    if (raw_receipt.get('sha256_verified') is not True or raw_receipt.get('zip_crc_verified') is not True
            or archive.stat().st_size != raw_receipt['bytes']):
        raise ValueError('Missing verified raw archive receipt or changed archive size')
    entries = {entry['path']: entry for entry in raw_receipt['entries']}
    jobs = []
    with zipfile.ZipFile(archive) as zipped:
        for replica, scale in enumerate(SCALES):
            suffix = '' if replica == 0 else f'_repl_{replica}'
            name = f'synthetic{suffix}_c8220.json'
            member = f'raw/imdb/{name}'
            info, expected = zipped.getinfo(member), entries[member]
            if (info.file_size != expected['size'] or info.compress_size != expected['compressed_size']
                    or f'{info.CRC:08x}' != expected['crc32']):
                raise ValueError(f'Raw member metadata changed: {member}')
            paths = {kind: root/'data/runs'/kind/'imdb'/name for kind in ('parsed_plans', 'deepdb_augmented')}
            jobs.append(dict(scale=scale, raw_member=member, raw_member_crc32=expected['crc32'],
                             raw_member_bytes=info.file_size, paths={k: str(v) for k,v in paths.items()},
                             expected_sha256={str(path): receipt[kind]['files'][f'{kind}/imdb/{name}'] for kind,path in paths.items()}))
    return dict(schema_version=1, action='PLAN_ONLY', full_scan_started=False, jobs=jobs, parser_flags=FLAGS,
                sources={name: sha256(root/name) for name in PARSER_SOURCES},
                packages={name: importlib.metadata.version(name) for name in ('numpy','tqdm')},
                python=sys.version, raw_archive=str(archive), raw_archive_sha256_from_verified_receipt=raw_receipt['sha256'],
                archive_hash_recomputed=False, receipt_sha256={str(p): sha256(p) for p in (raw_receipt_path,receipt_path)},
                scope='Complete four-scale SQL identity mapping only; not full-paper or model evaluation completion')


def run(plan, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    report = dict(plan, action='RUN', status='RUNNING', full_scan_started=True,
                  started_utc=datetime.now(timezone.utc).isoformat(), scales=[])
    write_json(output/'report.json', report)
    connection = None
    try:
        connection = open_index(output/'identity.sqlite')
        with zipfile.ZipFile(plan['raw_archive']) as archive:
            for job in plan['jobs']:
                with archive.open(job['raw_member']) as raw:
                    result = audit_scale(connection, job['scale'], raw, job['paths']['parsed_plans'],
                        job['paths']['deepdb_augmented'], job['expected_sha256'], output/f"parser_{job['scale']}x.log")
                report['scales'].append(result)
                write_json(output/'report.json', report)
                print(json.dumps({'scale': job['scale'], 'status': 'PASS', 'mapped': result['mapped_queries']}), flush=True)
        if make_plan() != plan:
            raise ValueError('Source/receipt/runtime binding changed during identity audit')
        report['intersection'] = write_intersection(connection, output/'common_unique_sql.jsonl')
        connection.close()
        connection = None
        report['status'] = 'PASS'
        report['binding_sha256'] = digest({key: report[key] for key in ('jobs','sources','packages','parser_flags','receipt_sha256','scales')})
        report['artifacts'] = {path.name: sha256(path) for path in output.iterdir() if path.name != 'report.json'}
    except BaseException as error:
        report['status'] = 'FAIL'
        report['error'] = f'{type(error).__name__}: {error}'
        if connection is not None:
            connection.close()
        # A partial intersection, if publication itself failed, is not success.
        for name in ('common_unique_sql', 'all_common_sql'):
            partial = output/f'{name}.jsonl'
            if partial.exists():
                partial.rename(output/f'{name}.incomplete.jsonl')
        write_json(output/'report.json', report)
        raise
    report['finished_utc'] = datetime.now(timezone.utc).isoformat()
    write_json(output/'report.json', report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('plan', 'run'))
    parser.add_argument('--output', type=Path)
    args = parser.parse_args(argv)
    plan = make_plan()
    if args.action == 'plan':
        print(json.dumps(plan, indent=2))
        return 0
    if args.output is None:
        parser.error('run requires a new --output directory inside output/full_reproduction')
    destination = args.output.resolve()
    if not destination.is_relative_to(ROOT/'output/full_reproduction'):
        parser.error('--output must stay inside this project output/full_reproduction')
    for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    print(json.dumps(run(plan, destination), indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
