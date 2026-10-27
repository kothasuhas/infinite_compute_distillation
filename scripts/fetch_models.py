"""Download a public teacher/student checkpoint and matching tokenizer at a pinned revision."""
import argparse
import json
from pathlib import Path
from scripts.artifact_utils import verify_files
from settings import REPO, WORKDIR


def fetch_model(manifest, model_id='teacher', workdir=WORKDIR, downloader=None, destination=None):
    model = manifest['models'][model_id]
    output = Path(destination) if destination else Path(workdir) / 'ckpts' / model['directory']
    if output.exists():
        verify_files(output, model['files'])
        print('Verified existing model:', output, flush=True)
        return output
    if not manifest.get('revision'):
        raise ValueError('Model downloads require a pinned HF revision')
    staging = Path(workdir) / 'downloads' / 'models'
    staging.mkdir(parents=True, exist_ok=True)
    if downloader is None:
        from huggingface_hub import hf_hub_download
        downloader = hf_hub_download
    for name, record in model['files'].items():
        print('Downloading', model_id, name, flush=True)
        downloader(repo_id=manifest['repo_id'], repo_type='model', filename=record['path'],
                   revision=manifest['revision'], local_dir=staging, token=False)
    prepared = staging / model['subfolder'] if model['subfolder'] else staging
    verify_files(prepared, model['files'])
    # Stage only the selected model's files, independent of HF cache metadata/other models.
    import tempfile
    import shutil
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='model-install-', dir=output.parent) as directory:
        stage = Path(directory)
        for name in model['files']:
            shutil.copyfile(prepared / name, stage / name)
        verify_files(stage, model['files'])
        stage.rename(output)
    if model.get('kind') == 'teacher':
        for path in output.iterdir():
            path.chmod(0o444)
        output.chmod(0o555)
    print('Installed', model_id, 'at', output, flush=True)
    return output


def load_manifest():
    return json.loads((REPO / 'assets/models.json').read_text())


def main():
    manifest = load_manifest()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default='teacher', help='Model ID from --list')
    parser.add_argument('--list', action='store_true')
    parser.add_argument('--best-method', help='Choose a real checkpoint by full tune NLL')
    parser.add_argument('--tokens', type=int, help='Horizon for --best-method; defaults to its longest available horizon')
    parser.add_argument('--destination', type=Path, help='Optional explicit installation directory')
    args = parser.parse_args()
    if args.list:
        for key, model in manifest['models'].items():
            print(key, 'tokens='+str(model['predicted_tokens']), 'LR='+str(model.get('lr', 'teacher')))
        return
    model_id = args.model
    if args.best_method:
        choices = manifest['best_measured_by_tune'].get(args.best_method, {})
        if not choices:
            parser.error('No published checkpoints for this method; use --list')
        tokens = args.tokens if args.tokens is not None else max(map(int, choices))
        if str(tokens) not in choices:
            parser.error('No published checkpoint for this horizon')
        model_id = choices[str(tokens)]
    if model_id not in manifest['models']:
        parser.error('Unknown model ID; use --list')
    fetch_model(manifest, model_id, destination=args.destination)


if __name__ == '__main__':
    main()
