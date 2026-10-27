"""Download the exact original teacher samples or DCLM splits from pinned public HF revisions."""
import argparse
import json
from pathlib import Path
from scripts.artifact_utils import digest
from settings import REPO, WORKDIR

SPLITS = ('train', 'tune', 'test')
DATASETS = {'samples': ('sample_data.json', SPLITS),
            'dclm': ('dclm_data.json', ('train', 'validation'))}


def verify_split(directory, split, manifest):
    directory = Path(directory)
    prefix = manifest.get('directory_prefix', 'samples')
    for name in ('tokens.bin', 'metadata.json'):
        expected = manifest['files'][f'{prefix}_{split}/{name}']
        path = directory / name
        if not path.is_file() or path.stat().st_size != expected['bytes']:
            raise ValueError(f'Missing or incomplete dataset file: {path}')
        if digest(path) != expected['sha256']:
            raise ValueError(f'Dataset SHA256 mismatch: {path}')
    metadata = json.loads((directory / 'metadata.json').read_text())
    if 'target_sha256' in manifest and metadata.get('target_sha256') != manifest['target_sha256']:
        raise ValueError(f'Teacher provenance mismatch: {directory}')
    return metadata


def fetch(manifest, workdir, splits=SPLITS, verify_only=False, downloader=None):
    """Keep valid installed splits; install each new split only after both files verify."""
    root = Path(workdir) / 'data' / 'true_target'
    prefix = manifest.get('directory_prefix', 'samples')
    staging = Path(workdir) / 'downloads' / manifest.get('download_directory', 'teacher_samples_v1')
    missing = []
    # Check every occupied destination before downloading or installing anything.
    for split in splits:
        destination = root / f'{prefix}_{split}'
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
            filename = f'{prefix}_{split}/{name}'
            print(f'Downloading {filename}', flush=True)
            downloader(repo_id=manifest['repo_id'], repo_type='dataset', filename=filename,
                       revision=manifest['revision'], local_dir=staging, token=False)
        prepared = staging / f'{prefix}_{split}'
        metadata = verify_split(prepared, split, manifest)
        prepared.rename(root / f'{prefix}_{split}')
        tokens = metadata.get('generated_tokens', metadata.get('predicted_tokens'))
        print(f'Installed {prefix}_{split}: {tokens:,} original payload tokens', flush=True)
    return root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=DATASETS, default='samples')
    parser.add_argument('--splits', nargs='+', help='Defaults to every split in the selected dataset')
    parser.add_argument('--verify-only', action='store_true', help='Verify installed files without downloading')
    args = parser.parse_args()
    filename, defaults = DATASETS[args.dataset]
    splits = args.splits or defaults
    if set(splits) - set(defaults):
        parser.error(f'{args.dataset} supports splits: {", ".join(defaults)}')
    manifest = json.loads((REPO / 'assets' / filename).read_text())
    fetch(manifest, WORKDIR, splits, args.verify_only)


if __name__ == '__main__':
    main()
