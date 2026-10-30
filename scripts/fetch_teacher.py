"""Verify the installed golden teacher (assets/teacher_manifest.json).

The golden teacher of the TPU experiments is not on HF: it is installed from the
experiments' GCS work directory (or symlinked from a shared workdir) and only verified.
"""
import json

from experiments.true_target.spec import TEACHER
from scripts.artifact_utils import digest
from settings import REPO, WORKDIR


def main():
    destination = WORKDIR / 'ckpts' / TEACHER
    expected = json.loads((REPO / 'assets/teacher_manifest.json').read_text())['sha256']
    if not destination.exists():
        raise FileNotFoundError(f'The golden teacher is not installed at {destination}')
    for name, sha in expected.items():
        if digest(destination / name) != sha:
            raise ValueError(f'Installed golden teacher changed: {name}')
    print('Verified existing golden teacher:', destination)


if __name__ == '__main__':
    main()
