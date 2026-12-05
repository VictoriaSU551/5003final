"""Worker-owned locking and recoverable, single-file training checkpoints.

Integration: hold ``training_job_lock(target_dir)`` inside the training worker,
before reading any checkpoint. The controller may call ``assert_job_unlocked``
before changing its job state, but the worker must also acquire the lock itself.
Use save/load_training_checkpoint instead of separate authoritative PT/CSV/PKL
commits. Existing checkpoints are promoted only by an explicit migration call.

This module does not start training, change RNG states, or adjust model values.
"""
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile

BUNDLE_VERSION = 1


@contextmanager
def _job_lock(target_dir, record_owner):
    target = Path(target_dir)
    target.mkdir(parents=True, exist_ok=True)
    path = target / 'training_worker.lock'
    descriptor = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    with os.fdopen(descriptor, 'r+b') as stream:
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
            # Only byte zero is locked, so metadata can still be inspected.
            stream.seek(1)
            owner = stream.read().decode('utf-8', errors='replace')
            raise RuntimeError(f'An active training worker holds {path}; last owner: {owner}') from exc
        try:
            if record_owner:
                owner = {'pid': os.getpid(), 'acquired_at': datetime.now(timezone.utc).isoformat()}
                stream.seek(1)
                stream.write(json.dumps(owner).encode('utf-8'))
                stream.truncate()
                stream.flush()
            yield
        finally:
            stream.seek(0)
            if os.name == 'nt':
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream, fcntl.LOCK_UN)


@contextmanager
def training_job_lock(target_dir):
    """Hold the per-job writer lock in the worker, including load and evaluation.

    The OS releases this lock when the worker dies, even if the controller has
    already died. The metadata is informational; PID reuse cannot grant a lock.
    """
    with _job_lock(target_dir, record_owner=True):
        yield


def assert_job_unlocked(target_dir):
    """Reject a live/orphan worker before the controller touches its job state."""
    with _job_lock(target_dir, record_owner=False):
        pass


def _validate_rows(checkpoint, rows):
    if not isinstance(rows, list) or not rows:
        raise ValueError('Checkpoint must contain nonempty epoch statistics')
    try:
        epoch = int(checkpoint['epoch'])
        epochs = [int(row['epoch']) for row in rows]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError('Invalid checkpoint epoch statistics') from exc
    if epoch < 0 or epochs != list(range(epoch + 1)):
        raise ValueError('Checkpoint epoch and CSV statistics do not agree')


def _atomic_write(path, write):
    """Publish one same-directory file with os.replace, including on Windows."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=f'.{path.name}.', suffix='.tmp', dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, 'wb') as stream:
            write(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _atomic_bytes_if_changed(path, content):
    path = Path(path)
    if path.exists() and path.read_bytes() == content:
        return
    _atomic_write(path, lambda stream: stream.write(content))


def _restore_sidecars(checkpoint_path, checkpoint):
    import joblib
    rows = checkpoint['csv_stats']
    _validate_rows(checkpoint, rows)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    csv_buffer = io.StringIO(newline='')
    writer = csv.DictWriter(csv_buffer, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    path = Path(checkpoint_path)
    _atomic_bytes_if_changed(path.with_suffix('.csv'), csv_buffer.getvalue().encode('utf-8'))
    norm_path = path.with_name(path.stem + '_label_norm.pkl')
    if checkpoint['label_norm'] is not None:
        norm_buffer = io.BytesIO()
        joblib.dump(checkpoint['label_norm'], norm_buffer, compress=1)
        _atomic_bytes_if_changed(norm_path, norm_buffer.getvalue())
    elif norm_path.exists():
        norm_path.unlink()


def save_training_checkpoint(checkpoint, csv_stats, label_norm, checkpoint_path):
    """Commit a complete training state, then update its recoverable sidecars.

    PT publication is the commit point. A later CSV/PKL error can propagate to
    the controller; loading the committed PT will repair those derived files.
    Callers must already hold the training worker lock when training is active.
    """
    import torch
    _validate_rows(checkpoint, csv_stats)
    bundle = dict(checkpoint, reproduction_bundle_version=BUNDLE_VERSION,
                  csv_stats=csv_stats, label_norm=label_norm)
    _atomic_write(checkpoint_path, lambda stream: torch.save(bundle, stream))
    _restore_sidecars(checkpoint_path, bundle)


def load_training_checkpoint(checkpoint_path, map_location=None):
    """Load the authoritative state and repair sidecars for bundled checkpoints.

    Legacy checkpoints are returned unchanged; promotion is deliberately a
    separate, explicit operation. No RNG state is consumed or restored here.
    """
    import torch
    checkpoint = torch.load(checkpoint_path, map_location=map_location, weights_only=False)
    version = checkpoint.get('reproduction_bundle_version')
    if version is not None:
        if version != BUNDLE_VERSION:
            raise ValueError(f'Unsupported reproduction checkpoint bundle version: {version}')
        if 'label_norm' not in checkpoint or 'csv_stats' not in checkpoint:
            raise ValueError('Incomplete reproduction checkpoint bundle')
        _restore_sidecars(checkpoint_path, checkpoint)
    return checkpoint


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def promote_legacy_checkpoint(checkpoint_path):
    """Explicitly wrap a trusted legacy checkpoint without taking another step.

    Verifies the epoch/CSV binding, preserves the original PT, and embeds the
    original CSV and label normalizer. The caller is responsible for archiving
    the old protocol binding and recording this migration receipt before reuse.
    """
    import joblib
    import torch
    path = Path(checkpoint_path)
    with training_job_lock(path.parent):
        checkpoint = torch.load(path, map_location='cpu', weights_only=False)
        backup = path.with_name(path.stem + '.pre_bundle' + path.suffix)
        if checkpoint.get('reproduction_bundle_version') is not None:
            load_training_checkpoint(path)
            return {'status': 'ALREADY_BUNDLED', 'checkpoint_sha256': _sha256(path),
                    'backup_path': str(backup)}
        with path.with_suffix('.csv').open(newline='', encoding='utf-8') as stream:
            rows = list(csv.DictReader(stream))
        _validate_rows(checkpoint, rows)
        norm_path = path.with_name(path.stem + '_label_norm.pkl')
        label_norm = joblib.load(norm_path) if norm_path.exists() else None
        original_sha256 = _sha256(path)
        if backup.exists():
            if _sha256(backup) != original_sha256:
                raise ValueError('Existing legacy backup differs; refusing to overwrite evidence')
        else:
            with backup.open('xb') as destination, path.open('rb') as source:
                for chunk in iter(lambda: source.read(1024 * 1024), b''):
                    destination.write(chunk)
                destination.flush()
                os.fsync(destination.fileno())
        save_training_checkpoint(checkpoint, rows, label_norm, path)
        return {'status': 'PROMOTED', 'original_sha256': original_sha256,
                'checkpoint_sha256': _sha256(path), 'backup_path': str(backup),
                'epoch': int(checkpoint['epoch']), 'finished': bool(checkpoint['finished'])}
