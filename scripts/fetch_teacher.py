"""Install the exact frozen teacher from public HF; --archive supports the older offline bundle."""
import argparse
import json
from pathlib import Path
import shutil
import tarfile
import tempfile
from scripts.artifact_utils import digest
from settings import REPO, WORKDIR


def install(archive):
    metadata = json.loads((REPO / 'assets/teacher_bundle.json').read_text())
    if digest(archive) != metadata['sha256']:
        raise ValueError('Teacher archive SHA256 mismatch')
    destination = WORKDIR / 'ckpts/true_target_ctx16_v1'
    expected = json.loads((REPO / 'assets/teacher_manifest.json').read_text())['sha256']
    if destination.exists():
        for name, sha in expected.items():
            assert digest(destination / name) == sha
        print('Verified existing teacher:', destination)
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix='teacher-stage-') as directory:
        stage = Path(directory)
        with tarfile.open(archive) as bundle:
            members = bundle.getmembers()
            allowed = {'teacher/config.json', 'teacher/model.safetensors', 'teacher/manifest.json'}
            if {m.name for m in members} != allowed or not all(m.isfile() for m in members):
                raise ValueError('Unexpected teacher archive contents')
            for member in members:
                output = stage / Path(member.name).name
                with bundle.extractfile(member) as source, output.open('wb') as target:
                    shutil.copyfileobj(source, target)
        for name, sha in expected.items():
            assert digest(stage / name) == sha, name
        for path in stage.iterdir():
            path.chmod(0o444)
        stage.rename(destination)
        destination.chmod(0o555)
    print('Installed exact frozen teacher:', destination)
    return destination



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, help='Install the original offline release archive')
    args = parser.parse_args()
    if args.archive:
        install(args.archive)
        return
    destination = WORKDIR / 'ckpts/true_target_ctx16_v1'
    # Retain compatibility with teachers installed from the original GitHub archive.
    if destination.exists():
        expected = json.loads((REPO / 'assets/teacher_manifest.json').read_text())['sha256']
        for name, sha in expected.items():
            if digest(destination / name) != sha:
                raise ValueError(f'Existing frozen teacher changed: {name}')
        print('Verified existing original teacher:', destination)
        return
    from scripts.fetch_models import fetch_model, load_manifest
    fetch_model(load_manifest(), 'teacher', WORKDIR)


if __name__ == '__main__':
    main()
