"""Download the exact original teacher-sample splits from a pinned public HF revision."""
import argparse
import json
from pathlib import Path
from scripts.fetch_teacher import digest
from settings import REPO, WORKDIR

SPLITS = ('train', 'tune', 'test')


def verify_split(directory, split, manifest):
    directory = Path(directory)
    for name in ('tokens.bin', 'metadata.json'):
        expected = manifest['files'][f'samples_{split}/{name}']
        path = directory / name
        if not path.is_file() or path.stat().st_size != expected['bytes']:
            raise ValueError(f'Missing or incomplete dataset file: {path}')
        if digest(path) != expected['sha256']:
            raise ValueError(f'Dataset SHA256 mismatch: {path}')
    metadata = json.loads((directory / 'metadata.json').read_text())
    if metadata['target_sha256'] != manifest['target_sha256']:
        raise ValueError(f'Teacher provenance mismatch: {directory}')
    return metadata


def fetch(manifest, workdir, splits=SPLITS, verify_only=False, downloader=None):
    """Keep valid installed splits; install each new split only after both files verify."""
    root = Path(workdir) / 'data' / 'true_target'
    staging = Path(workdir) / 'downloads' / 'teacher_samples_v1'
    missing = []
    # Check every occupied destination before downloading or installing anything.
    for split in splits:
        destination = root / f'samples_{split}'
        if destination.exists():
            verify_split(destination, split, manifest)
            print(f'Verified existing {split}: {destination}', flush=True)
        else:
            missing.append(split)
    if verify_only and missing:
        raise ValueError(f'Splits not installed: {missing}')
    if not missing:
        return root
    if downloader is None:
        from huggingface_hub import hf_hub_download
        downloader = hf_hub_download
    if not manifest.get('revision'):
        raise ValueError('The dataset manifest needs a pinned HF revision')
    staging.mkdir(parents=True, exist_ok=True)
    root.mkdir(parents=True, exist_ok=True)
    for split in missing:
        for name in ('tokens.bin', 'metadata.json'):
            filename = f'samples_{split}/{name}'
            print(f'Downloading {filename}', flush=True)
            downloader(repo_id=manifest['repo_id'], repo_type='dataset', filename=filename,
                       revision=manifest['revision'], local_dir=staging, token=False)
        prepared = staging / f'samples_{split}'
        metadata = verify_split(prepared, split, manifest)
        prepared.rename(root / f'samples_{split}')
        print(f'Installed {split}: {metadata["generated_tokens"]:,} original target tokens', flush=True)
    return root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--splits', nargs='+', choices=SPLITS, default=list(SPLITS))
    parser.add_argument('--verify-only', action='store_true', help='Verify installed files without downloading')
    args = parser.parse_args()
    manifest = json.loads((REPO / 'assets' / 'sample_data.json').read_text())
    fetch(manifest, WORKDIR, args.splits, args.verify_only)


if __name__ == '__main__':
    main()
