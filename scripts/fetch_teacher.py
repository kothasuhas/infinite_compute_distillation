"""Install the published, hash-verified teacher without downloading DCLM."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
import urllib.request
from settings import REPO, WORKDIR

API = 'https://api.github.com/repos/kothasuhas/infinite_compute_distillation'


def github_token():
    token = os.environ.get('GH_TOKEN') or os.environ.get('GITHUB_TOKEN')
    if token:
        return token
    if shutil.which('gh'):
        result = subprocess.run(['gh', 'auth', 'token'], capture_output=True, text=True)
        if result.returncode == 0:
            return result.stdout.strip()
    result = subprocess.run(['git', 'credential', 'fill'], input='protocol=https\nhost=github.com\n\n',
                            capture_output=True, text=True, timeout=20,
                            env={**os.environ, 'GIT_TERMINAL_PROMPT': '0'})
    return dict(line.split('=', 1) for line in result.stdout.splitlines() if '=' in line).get('password', '')


def digest(path):
    sha = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            sha.update(chunk)
    return sha.hexdigest()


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
    parser.add_argument('--archive', type=Path, help='Install an already downloaded release asset')
    args = parser.parse_args()
    if args.archive:
        install(args.archive)
        return
    metadata = json.loads((REPO / 'assets/teacher_bundle.json').read_text())
    token = github_token()
    headers = {'Accept': 'application/vnd.github+json', 'User-Agent': 'infinite-compute-distillation'}
    if token:
        headers['Authorization'] = 'Bearer '+token
    request = urllib.request.Request(API+'/releases/tags/'+metadata['tag'], headers=headers)
    with urllib.request.urlopen(request) as response:
        release = json.load(response)
    asset = next(asset for asset in release['assets'] if asset['name'] == metadata['filename'])
    headers['Accept'] = 'application/octet-stream'
    WORKDIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=WORKDIR, prefix='teacher-download-') as directory:
        archive = Path(directory) / metadata['filename']
        with urllib.request.urlopen(urllib.request.Request(asset['url'], headers=headers)) as response, archive.open('wb') as output:
            shutil.copyfileobj(response, output)
        install(archive)


if __name__ == '__main__':
    main()
