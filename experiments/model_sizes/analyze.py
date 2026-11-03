"""Validate size-sweep cells and regenerate the existing two-panel figures."""
import json

from experiments.true_target.spec import (
    BATCH, DATA, HORIZONS, RESULTS, STUDENT_SEED, frozen_manifest, write_json,
)
from experiments.model_sizes.spec import MODELS, OUTPUT, architecture_for, method_for, parameter_count


def analyze(allow_partial=False):
    from plotting.common import make_plots
    from plotting.model_sizes import make_comparison
    from scripts.export_results import export
    manifest = frozen_manifest()
    train_sha = json.loads((DATA / 'samples_train/metadata.json').read_text())['sha256']
    analyses = {}
    for model in MODELS:
        method = method_for(model)
        folder = RESULTS / method
        rows = [json.loads(p.read_text()) for p in folder.glob(f'{model}-t*-lr*-seed{STUDENT_SEED}.json')]
        rows = [r for r in rows if r.get('complete') and ('test' in r or r.get('divergent'))]
        architecture = architecture_for(manifest['architecture'], model)
        for row in rows:
            assert row['target_sha256'] == manifest['sha256']
            assert row['student_model'] == model and row['student_architecture'] == architecture
            assert row['model_seed'] == STUDENT_SEED and row['batch_size'] == BATCH
            assert row['num_micro_batches'] == 4 and row['training_objective'] == 'sample_nll'
            assert row['student_initialization'] == 'random' and row['training_source'] == 'teacher_samples'
            assert row['optimizer'] == dict(name='adamw', weight_decay=.1, beta1=.9, beta2=.95,
                epsilon=1e-8, grad_clip=1., warmup_fraction=.01, schedule='cos')
            assert row['training_data']['sha256'] == train_sha
            assert row['training_data']['repeated_sequences'] == 0
            if not row.get('divergent'):
                assert row['student_parameter_count'] == parameter_count(architecture)
                assert row['test']['distribution'] == 'true_target_samples'
        if not any(not r.get('divergent') for r in rows):
            if allow_partial:
                continue
            raise RuntimeError(f'No finite completed rows for {model}')
        export(method)
        estimates, fit = make_plots(method, allow_partial=allow_partial)
        best, boundaries = [], []
        for tokens in HORIZONS:
            group = [r for r in rows if r['predicted_tokens'] == tokens and not r.get('divergent')]
            if not group:
                continue
            chosen = min(group, key=lambda r: r['final_validation_nll'])
            best.append(dict(predicted_tokens=tokens, lr=chosen['lr']))
            tried = [r['lr'] for r in rows if r['predicted_tokens'] == tokens]
            if chosen['lr'] in (min(tried), max(tried)):
                boundaries.append(tokens)
        analyses[model] = dict(completed=len(rows), best=best, boundaries=boundaries,
            interpolated=estimates, fit=None if fit is None else dict(
                parameters=fit.parameters.tolist(), asymptote=float(fit.asymptote)))
    make_comparison(allow_partial=allow_partial)
    write_json(OUTPUT / 'analysis.json', analyses)
    return analyses
