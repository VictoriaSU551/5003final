"""Verified per-source plan records, shared across splits/seeds/held-out databases.

Only trusted local JSON inputs are converted to pickle. A receipt commits the
complete cache; existing committed caches are hash-checked, never silently fixed.
Workers receive paths and small indices, and open read-only maps lazily.
"""
from bisect import bisect_right
from contextlib import contextmanager, ExitStack
import hashlib
import json
import mmap
import os
from pathlib import Path
import pickle
import sys
import tempfile
import time

import numpy as np

from cross_db_benchmark.benchmark_tools import utils
from full_reproduction_safety import training_job_lock

CACHE_SCHEME = 'source_pickle_mmap_v1'
ARTIFACTS = ('records.bin', 'offsets.npy', 'runtimes.npy', 'metadata.pkl')


def _sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _binding(source):
    return {'scheme': CACHE_SCHEME, 'source_sha256': _sha256(source),
            'encoder_sha256': _sha256(__file__), 'parser_sha256': _sha256(utils.__file__),
            'python': list(sys.version_info[:2]), 'pickle_protocol': pickle.HIGHEST_PROTOCOL}


def _publish(directory, name, writer):
    descriptor, temporary = tempfile.mkstemp(prefix='build_', suffix='.tmp', dir=directory)
    try:
        with os.fdopen(descriptor, 'wb') as stream:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, directory / name)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _check_receipt(directory, binding):
    receipt = json.loads((directory / 'receipt.json').read_text(encoding='utf-8'))
    if receipt['binding'] != binding:
        raise ValueError(f'Plan cache binding changed: {directory}')
    if set(receipt['artifact_hashes']) != set(ARTIFACTS):
        raise ValueError(f'Plan cache artifact inventory changed: {directory}')
    for name, digest in receipt['artifact_hashes'].items():
        if _sha256(directory / name) != digest:
            raise ValueError(f'Plan cache artifact hash changed: {directory / name}')
    offsets = np.load(directory / 'offsets.npy', mmap_mode='r', allow_pickle=False)
    runtimes = np.load(directory / 'runtimes.npy', mmap_mode='r', allow_pickle=False)
    count = receipt['count']
    if (type(count) is not int or count < 0 or offsets.shape != (count + 1,) or
            runtimes.shape != (count,) or offsets.dtype != np.dtype('int64') or
            offsets[0] != 0 or offsets[-1] != (directory / 'records.bin').stat().st_size or
            np.any(np.diff(offsets) <= 0)):
        raise ValueError(f'Plan cache count/offset structure changed: {directory}')
    return receipt


@contextmanager
def _cache_build_lock(directory, timeout):
    deadline = time.monotonic() + timeout
    while True:
        stack = ExitStack()
        try:
            stack.enter_context(training_job_lock(directory))
        except RuntimeError as exc:
            stack.close()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f'Timed out waiting for cache build lock: {directory}') from exc
            time.sleep(min(.1, remaining))
        else:
            break
    with stack:
        yield


def ensure_source_cache(source, cache_root, lock_timeout=300):
    """Read at most one source JSON at a time; commit receipt after all files."""
    source = Path(source)
    binding = _binding(source)
    key = hashlib.sha256(json.dumps(binding, sort_keys=True).encode()).hexdigest()[:24]
    directory = Path(cache_root).resolve() / key
    # A committed cache is immutable. Concurrent readers validate the same
    # files without taking a writer lock; only unfinished builds need exclusion.
    if (directory / 'receipt.json').exists():
        _check_receipt(directory, binding)
        return directory
    with _cache_build_lock(directory, lock_timeout):
        # Another process may have committed while this process was waiting.
        if (directory / 'receipt.json').exists():
            _check_receipt(directory, binding)
            return directory
        run = utils.load_json(source)
        offsets, runtimes = [0], []

        def records(stream):
            for plan in run.parsed_plans:
                pickle.dump(plan, stream, protocol=pickle.HIGHEST_PROTOCOL)
                offsets.append(stream.tell())
                runtimes.append(plan.plan_runtime / 1000)

        _publish(directory, 'records.bin', records)
        _publish(directory, 'offsets.npy', lambda stream: np.save(
            stream, np.asarray(offsets, dtype=np.int64), allow_pickle=False))
        _publish(directory, 'runtimes.npy', lambda stream: np.save(
            stream, np.asarray(runtimes), allow_pickle=False))
        run.database_stats.run_kwars = run.run_kwargs
        _publish(directory, 'metadata.pkl', lambda stream: pickle.dump(
            run.database_stats, stream, protocol=pickle.HIGHEST_PROTOCOL))
        if _sha256(source) != binding['source_sha256']:
            raise ValueError(f'Source changed while caching: {source}')
        receipt = {'binding': binding, 'count': len(runtimes),
                   'artifact_hashes': {name: _sha256(directory / name) for name in ARTIFACTS}}
        _publish(directory, 'receipt.json', lambda stream: stream.write(
            (json.dumps(receipt, indent=2) + '\n').encode('utf-8')))
    return directory


class _SourceRecords:
    def __init__(self, directory):
        self.directory = str(directory)
        self._file = self._records = self._offsets = None

    def __getitem__(self, index):
        if self._records is None:
            directory = Path(self.directory)
            self._file = (directory / 'records.bin').open('rb')
            self._records = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
            self._offsets = np.load(directory / 'offsets.npy', mmap_mode='r', allow_pickle=False)
        start, end = int(self._offsets[index]), int(self._offsets[index + 1])
        return pickle.loads(memoryview(self._records)[start:end])

    def __getstate__(self):
        return {'directory': self.directory}

    def __setstate__(self, state):
        self.directory = state['directory']
        self._file = self._records = self._offsets = None

    def __del__(self):
        try:
            if self._records is not None:
                self._records.close()
            if self._file is not None:
                self._file.close()
        except (AttributeError, BufferError):
            pass


class CachedPlanCollection:
    def __init__(self, directories, counts):
        self.sources = [_SourceRecords(directory) for directory in directories]
        self.ends = np.cumsum(counts).tolist()

    def __len__(self):
        return self.ends[-1] if self.ends else 0

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        source = bisect_right(self.ends, index)
        local = index - (self.ends[source - 1] if source else 0)
        plan = self.sources[source][local]
        # The same physical source cache may occupy a different position in
        # each leave-one-database-out task or single-workload evaluation.
        plan.database_id = source
        return plan


class CachedPlanDataset:
    def __init__(self, plans, indices):
        self.plans = plans
        self.idxs = np.asarray(indices, dtype=np.int64)

    def __len__(self):
        return len(self.idxs)

    def __getitem__(self, index):
        identity = int(self.idxs[index])
        return identity, self.plans[identity]


def read_cached_workload_runs(paths, cache_root, limit_queries=None, limit_queries_affected_wl=None):
    directories, counts, runtime_parts, database_statistics = [], [], [], {}
    for i, source in enumerate(paths):
        directory = ensure_source_cache(source, cache_root)
        receipt = json.loads((directory / 'receipt.json').read_text(encoding='utf-8'))
        count = receipt['count']
        if limit_queries is not None and i >= len(paths) - limit_queries_affected_wl:
            limit = limit_queries // limit_queries_affected_wl
            # Preserve upstream's append-before-(p_id > limit) behavior exactly.
            count = min(count, max(1, limit + 2))
        with (directory / 'metadata.pkl').open('rb') as stream:
            database_statistics[i] = pickle.load(stream)
        runtime_parts.append(np.load(directory / 'runtimes.npy', allow_pickle=False)[:count])
        directories.append(directory)
        counts.append(count)
    plans = CachedPlanCollection(directories, counts)
    print(f'No of Plans: {len(plans)} (verified per-source mmap cache)')
    runtimes = np.concatenate(runtime_parts) if runtime_parts else np.empty(0)
    return plans, database_statistics, runtimes
