"""Small, dependency-free helpers for immutable downloaded artifacts."""
import hashlib
from pathlib import Path


def digest(path):
    sha = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            sha.update(chunk)
    return sha.hexdigest()


def verify_files(directory, files):
    directory = Path(directory)
    for name, expected in files.items():
        path = directory / name
        if not path.is_file() or path.stat().st_size != expected['bytes'] or digest(path) != expected['sha256']:
            raise ValueError(f'Missing, incomplete, or corrupt artifact: {path}')
