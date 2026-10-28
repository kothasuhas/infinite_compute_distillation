"""Publish a snapshot of the frozen teacher and every fully evaluated student checkpoint.

Dry-run by default. Use --submit --public --repo-id YOUR_NAMESPACE/REPO to publish.
Weights are read from the work directory; no training or checkpoint rewriting occurs.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil

from scripts.artifact_utils import digest
from settings import REPO, WORKDIR

METHODS = ['adamw_seed123', 'adamh', 'adamw_bs1024', 'muonh', 'adamw_seed42',
           'adamw_logits_seed42', 'adamw_logits_from_teacher', 'adamw_logits_dclm_seed42']
TOKENIZER_REPO = 'Ryukijano/parameter-golf-sp4096'
TOKENIZER_REVISION = '23dbd5ab0fcc1edfd25eedf1ae9d41a5d8b6b233'
TOKENIZER_SHA256 = '85bf00b61e6af7f157820c2b259603f7a3d9908916573177bb511929f725836a'


def prepare_tokenizer(staging):
    from huggingface_hub import hf_hub_download
    import sentencepiece as spm
    from sentencepiece import sentencepiece_model_pb2
    from tokenizers import normalizers, Regex
    from transformers import LlamaTokenizerFast
    source = Path(hf_hub_download(TOKENIZER_REPO, 'tokenizers/fineweb_4096_bpe.model',
        repo_type='dataset', revision=TOKENIZER_REVISION, token=False, cache_dir=staging / 'hf-cache'))
    assert digest(source) == TOKENIZER_SHA256
    processor = spm.SentencePieceProcessor(model_file=str(source))
    assert (processor.vocab_size(), processor.bos_id(), processor.eos_id()) == (4096, 1, 2)
    folder = staging / 'tokenizer'
    folder.mkdir(exist_ok=True)
    tokenizer = LlamaTokenizerFast(vocab_file=str(source), legacy=True,
        bos_token=processor.id_to_piece(1), eos_token=processor.id_to_piece(2),
        unk_token=processor.id_to_piece(processor.unk_id()), add_bos_token=True,
        add_eos_token=False, model_max_length=16, split_special_tokens=True)
    proto = sentencepiece_model_pb2.ModelProto()
    proto.ParseFromString(source.read_bytes())
    spec = proto.normalizer_spec
    assert not spec.add_dummy_prefix and spec.remove_extra_whitespaces and spec.escape_whitespaces
    # Llama's converter omits this tokenizer's original NFKC map/whitespace cleanup.
    tokenizer.backend_tokenizer.normalizer = normalizers.Sequence([
        normalizers.Precompiled(spec.precompiled_charsmap), normalizers.Strip(),
        normalizers.Replace(Regex(" +"), " "), normalizers.Replace(" ", "▁")])
    texts = ['', 'Hello world!', ' leading spaces', '  two  spaces  ', '\nline\n',
             'Unicode: café π 日本語 🙂', '\t tab\r\n', 'a'*100, '0123.4567',
             ' punctuation: []{}<>|_+=\\/', '<s> literal </s>', '<unk>']
    for text in texts:
        expected = processor.encode(text, out_type=int)
        actual = tokenizer.encode(text, add_special_tokens=False)
        if actual != expected:
            raise RuntimeError(f'Fast tokenizer differs from the original SentencePiece model: {text!r}')
    tokenizer.save_pretrained(folder)
    shutil.copyfile(source, folder / 'tokenizer.model')
    return sorted(p for p in folder.iterdir() if p.is_file())


def prepare(workdir, repo_id, staging):
    workdir, staging = Path(workdir), Path(staging)
    staging.mkdir(parents=True, exist_ok=True)
    common = prepare_tokenizer(staging)
    teacher = workdir / 'ckpts/true_target_ctx16_v1'
    teacher_manifest = json.loads((teacher / 'manifest.json').read_text())
    if teacher_manifest.get('target_kind') == 'random':
        raise ValueError('The random target is published separately under random_target/teacher; do not replace the trained root teacher')
    manifest = dict(repo_id=repo_id, revision=None, snapshot_utc=datetime.now(timezone.utc).isoformat(),
        description='Original trained teacher plus every fully evaluated finite student at this snapshot.',
        tokenizer_source=dict(repo_id=TOKENIZER_REPO, repo_type='dataset', revision=TOKENIZER_REVISION,
                              filename='tokenizers/fineweb_4096_bpe.model', sha256=TOKENIZER_SHA256),
        models={}, best_measured_by_tune={}, ongoing_methods=[])
    sources = {}

    def add(model_id, source, subfolder, directory, metadata, extra):
        files = {}
        paths = {name: source / name for name in ['config.json', 'model.safetensors']}
        paths.update({p.name: p for p in common})
        paths.update(extra)
        for name, path in paths.items():
            if not path.is_file():
                raise FileNotFoundError(path)
            remote = f'{subfolder}/{name}' if subfolder else name
            checksum = digest(path)
            files[name] = dict(path=remote, bytes=path.stat().st_size, sha256=checksum)
            sources[remote] = str(path)
        manifest['models'][model_id] = dict(subfolder=subfolder, directory=directory, files=files, **metadata)
        return files

    files = add('teacher', teacher, '', 'true_target_ctx16_v1',
        dict(kind='teacher', trained_on='DCLM', predicted_tokens=614400000),
        {'manifest.json': REPO / 'assets/teacher_manifest.json'})
    for name, checksum in teacher_manifest['sha256'].items():
        assert files[name]['sha256'] == checksum
    results = workdir / 'cache/true_target'
    for method in METHODS:
        folder = results / ('' if method == 'adamw_seed123' else method)
        rows = []
        for path in sorted(folder.glob('d8-t*-lr*-seed*.json')):
            row = json.loads(path.read_text())
            if row.get('complete') and 'test' in row and not row.get('divergent'):
                assert row['target_sha256'] == teacher_manifest['sha256']
                rows.append(row)
        required = folder / 'required.json'
        if required.exists():
            wanted = set(map(tuple, json.loads(required.read_text())))
            if wanted - {(r['predicted_tokens'], r['lr']) for r in rows}:
                manifest['ongoing_methods'].append(method)
        for row in rows:
            model_id = f'{method}/{row["name"]}'
            subfolder = 'students/' + model_id
            metrics = {key: row[key] for key in [
                'name', 'lr', 'model_seed', 'optimizer', 'training_objective', 'student_initialization',
                'batch_size', 'num_micro_batches', 'predicted_tokens', 'input_tokens',
                'final_validation_nll', 'complete', 'test', 'target_sha256', 'distillation',
                'training_source', 'training_data'] if key in row}
            metrics_path = staging / 'metadata' / method / row['name'] / 'metrics.json'
            metrics_path.parent.mkdir(parents=True, exist_ok=True)
            metrics_path.write_text(json.dumps(metrics, indent=2, sort_keys=True)+'\n')
            add(model_id, Path(row['model_path']), subfolder, 'published_students/' + model_id,
                dict(kind='student', method=method, name=row['name'], lr=row['lr'],
                     predicted_tokens=row['predicted_tokens'], student_seed=row['model_seed'],
                     tune_nll=row['final_validation_nll'], test_kl=row['test']['conditional_kl']['mean']),
                {'metrics.json': metrics_path})
        selected = {}
        for tokens in sorted({r['predicted_tokens'] for r in rows}):
            best = min([r for r in rows if r['predicted_tokens'] == tokens],
                       key=lambda r: (r['final_validation_nll'], r['lr']))
            selected[str(tokens)] = f'{method}/{best["name"]}'
        manifest['best_measured_by_tune'][method] = selected
        print(f'{method}: {len(rows)} evaluated checkpoints', flush=True)
    (staging / 'prepared_models.json').write_text(json.dumps(manifest, indent=2, sort_keys=True)+'\n')
    (staging / 'source_map.json').write_text(json.dumps(sources, indent=2, sort_keys=True)+'\n')
    return manifest, sources


def model_card(manifest):
    counts = Counter(m.get('method', 'teacher') for m in manifest['models'].values())
    rows = '\n'.join(f'| {method} | {count} |' for method, count in sorted(counts.items()))
    students = sum(model.get('kind') == 'student' for model in manifest['models'].values())
    random_note = ('\nThe [frozen random-target control](tree/main/random_target/teacher) is also published: '
                   'the original seed-42 d8 standard initialization, with zero training updates. '
                   'Its matched tokenizer and manifest accompany the exact weights.\n'
                   if any(model.get('target_kind') == 'random' for model in manifest['models'].values()) else '')
    return f'''---
library_name: transformers
pipeline_tag: text-generation
tags:
- distillation
- llama
- text-generation
- dclm
datasets:
- kothasuhas/infinite_compute_distillation
---

# Infinite compute distillation checkpoints

The original context-16 d8 teacher is at the repository root. All **{students} fully evaluated student checkpoints** available at snapshot {manifest['snapshot_utc']} are under `students/<method>/<run>/`. Every folder includes exact original FP32 weights/config, the matching 4096-token tokenizer, and portable measured metrics for students. `model_index.json` lists paths, model/data provenance, file SHA256 values, horizon, LR, seed, tune NLL, and held-out test KL.
{random_note}

| Method | Checkpoints |
|---|---:|
{rows}

The teacher has 8 Llama layers, width 512, MLP width 1792, 8 heads, head dimension 64, untied embeddings, and no QK norm (34,611,712 parameters). It was trained from scratch on 614.4M DCLM payload tokens. It is a context-16 research model, not a chat/instruction model. Student architectures match it exactly. Training/inference used FP32 weights and BF16 autocast. The original [tokenizer source](https://huggingface.co/datasets/{TOKENIZER_REPO}) is pinned at `{TOKENIZER_REVISION}`; its SentencePiece bytes match the original cached tokenizer used for DCLM preparation.

Teacher weights SHA256: `1337eaec061a873932eaa6de968aa113f221334dd6c3de56d6f09006f06387fe`.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
repo = "{manifest['repo_id']}"
teacher = AutoModelForCausalLM.from_pretrained(repo)
tokenizer = AutoTokenizer.from_pretrained(repo)
# For a student, pass subfolder="students/<method>/<run>" to both loaders.
```

In the [experiment code repository](https://github.com/kothasuhas/infinite_compute_distillation):

```bash
uv run --frozen --extra data python -m scripts.fetch_teacher
uv run --frozen --extra data python -m scripts.fetch_models --list
uv run --frozen --extra data python -m scripts.fetch_models --best-method adamw_logits_seed42 --tokens 1006632960
```

Downloads are public and hash-verified from an immutable revision. Sample generation in the research code uses the native PyTorch loop, with no HF or vLLM generation. The original [teacher samples and prepared DCLM arrays](https://huggingface.co/datasets/kothasuhas/infinite_compute_distillation) are also public.

The index's best-measured entries select real trained checkpoints using full tune sample NLL at each horizon. They are distinct from the plotted intermediate LR estimates, for which no checkpoint was trained. Methods still running at this snapshot: {', '.join(manifest['ongoing_methods']) or 'none'}. Pending/incomplete runs and diverged runs are excluded; rerun the publisher to add newly evaluated checkpoints.
'''


def publish(manifest, sources, staging, public):
    from huggingface_hub import HfApi, CommitOperationAdd
    api = HfApi()
    api.create_repo(manifest['repo_id'], repo_type='model', private=not public, exist_ok=True)
    info = api.model_info(manifest['repo_id'])
    if info.private == public:
        raise ValueError('Existing HF model visibility differs from the requested publication mode')
    previous = {}
    previous_index = {}
    try:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(manifest['repo_id'], 'model_index.json', cache_dir=staging / 'hf-cache')
        previous_index = json.loads(Path(path).read_text())
        previous = previous_index.get('models', {})
    except Exception as error:
        from huggingface_hub.errors import EntryNotFoundError
        if not isinstance(error, EntryNotFoundError):
            raise
    pending = [(key, model) for key, model in manifest['models'].items()
               if previous.get(key, {}).get('files') != model['files']]
    for start in range(0, len(pending), 12):
        batch = pending[start:start+12]
        operations = [CommitOperationAdd(path_in_repo=f['path'], path_or_fileobj=sources[f['path']])
                      for _, model in batch for f in model['files'].values()]
        api.create_commit(manifest['repo_id'], repo_type='model', operations=operations,
            commit_message=f'Publish verified experiment checkpoints {start+1}-{start+len(batch)} of {len(pending)}')
        print(f'Uploaded checkpoints {start+1}-{start+len(batch)} / {len(pending)}', flush=True)
    # Retain published controls/checkpoints absent from this local work directory.
    manifest['models'] = {**previous, **manifest['models']}
    for method, choices in previous_index.get('best_measured_by_tune', {}).items():
        manifest['best_measured_by_tune'][method] = {**choices, **manifest['best_measured_by_tune'].get(method, {})}
    card = staging / 'README.md'
    card.write_text(model_card(manifest))
    remote_index = staging / 'model_index.json'
    remote_index.write_text(json.dumps({k:v for k,v in manifest.items() if k!='revision'}, indent=2, sort_keys=True)+'\n')
    commit = api.create_commit(manifest['repo_id'], repo_type='model', operations=[
        CommitOperationAdd(path_in_repo='README.md', path_or_fileobj=str(card)),
        CommitOperationAdd(path_in_repo='model_index.json', path_or_fileobj=str(remote_index))],
        commit_message='Index all published checkpoints with exact hashes and tune-selected measured models')
    manifest['revision'] = commit.oid
    (REPO / 'assets/models.json').write_text(json.dumps(manifest, indent=2, sort_keys=True)+'\n')
    print('PUBLISHED_MODELS_REVISION='+commit.oid, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo-id', required=True)
    parser.add_argument('--workdir', type=Path, default=WORKDIR)
    parser.add_argument('--staging', type=Path, default=WORKDIR / 'model-publication')
    parser.add_argument('--submit', action='store_true')
    parser.add_argument('--public', action='store_true')
    args = parser.parse_args()
    manifest, sources = prepare(args.workdir, args.repo_id, args.staging)
    print('Prepared', len(manifest['models']), 'checkpoints', flush=True)
    if args.submit:
        publish(manifest, sources, args.staging, args.public)
