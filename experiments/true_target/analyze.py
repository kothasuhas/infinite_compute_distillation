"""Validate completed cells and delegate figures to the CPU-only plotting module."""
import argparse
import json
import numpy as np
from experiments.true_target.spec import *
from scripts.train_one import METHODS


def analyze(require_complete=True, optimizer_name='adamw', batch_size=BATCH,
            student_seed=STUDENT_SEED, objective='sample_nll', initialization='random',
            training_source='teacher_samples'):
    variant = experiment_variant(optimizer_name, batch_size, student_seed, objective, initialization, training_source)
    method = variant or 'adamw_seed123'
    output = RESULTS / variant
    manifest = frozen_manifest()
    if manifest.get('target_kind') == 'random':
        if variant:
            raise ValueError('The random-target comparison uses the default AdamW sample-training baseline')
        method = 'adamw_random_target'
    rows = []
    for path in sorted(output.glob(f'd8-t*-lr*-seed{student_seed}.json')):
        row = json.loads(path.read_text())
        if not row.get('complete') or not ('test' in row or row.get('divergent')):
            continue
        assert row['target_sha256'] == manifest['sha256']
        assert row.get('target_kind', 'trained') == manifest.get('target_kind', 'trained')
        assert row['model_seed'] == student_seed
        assert row.get('batch_size', BATCH) == batch_size
        assert row.get('optimizer', {'name': 'adamw'})['name'] == optimizer_name
        assert row.get('training_objective', 'sample_nll') == objective
        assert row.get('student_initialization', 'random') == initialization
        assert row.get('training_source', 'teacher_samples') == training_source
        if training_source == 'dclm':
            assert row['training_data']['sha256'] == manifest['dclm_train_sha256']
            assert row.get('validation_distribution') == 'true_target_samples'
        if optimizer_name in {'adamh', 'muonh'}:
            from importlib import import_module
            provenance = import_module('experiments.true_target.'+optimizer_name).provenance()
            assert row['optimizer']['source_sha256'] == provenance['source_sha256']
        if objective == 'teacher_cross_entropy':
            from experiments.true_target.logit_distillation import provenance
            assert row['distillation'] == provenance()
        if objective in WHITENED_OBJECTIVES:
            from experiments.true_target.whitened_mse import provenance
            assert row['distillation'] == provenance(objective)
        if objective == WHITENED_CE_OBJECTIVE:
            from experiments.true_target.whitened_ce import provenance
            assert row['distillation'] == provenance()
        if initialization == 'teacher_checkpoint':
            from experiments.true_target.teacher_start import validate_teacher_start
            validate_teacher_start(row['initialization'], manifest)
        elif student_seed == TARGET_SEED:
            from experiments.true_target.initialization import validate_initialization_record
            validate_initialization_record(row['initialization'])
        rows.append(row)
    rates = experiment_learning_rates(optimizer_name, batch_size, student_seed, objective, initialization, training_source)
    required_path = output / 'required.json'
    required = json.loads(required_path.read_text()) if required_path.exists() else [
        [tokens, lr] for tokens in HORIZONS for lr in rates]
    from scripts.export_results import FIELDS
    bundle = dict(method=method, source_variant=variant, required=required,
                  runs=[{k: row[k] for k in FIELDS if k in row} for row in rows])
    if initialization == 'teacher_checkpoint':
        control = json.loads((output / 'teacher_checkpoint_baseline.json').read_text())
        assert control['target_sha256'] == manifest['sha256']
        assert abs(control['test']['conditional_kl']['mean']) < 1e-7
        bundle['baseline'] = {k: control[k] for k in ['test', 'target_sha256']}
    data_dir = output / 'plot_data'
    write_json(data_dir / f'{method}.json', bundle)
    if method == 'adamw_random_target':
        write_json(ROOT / 'results' / f'{method}.json', bundle)
    from plotting.common import make_plots
    estimates, fit = make_plots(method, results_dir=data_dir, allow_partial=not require_complete)
    best, boundaries = [], []
    for tokens in HORIZONS:
        group = [r for r in rows if r['predicted_tokens'] == tokens and not r.get('divergent')]
        if not group:
            continue
        chosen = min(group, key=lambda r: r['final_validation_nll'])
        best.append(chosen)
        tried = [r['lr'] for r in rows if r['predicted_tokens'] == tokens]
        if chosen['lr'] in {min(tried), max(tried)}:
            boundaries.append(tokens)
    fits = {}
    if fit:
        xs = np.asarray([r['predicted_tokens'] for r in estimates])
        kl = np.asarray([r['conditional_kl'] for r in estimates])
        fits['kl_free'] = dict(a=float(fit.parameters[0]), beta=float(fit.parameters[1]),
                              asymptote=float(fit.asymptote),
                              rmse=float(np.sqrt(np.mean((fit.evaluate(xs)-kl)**2))))
    result = dict(completed=len(rows), best=best, boundaries=boundaries,
                  interpolated=estimates, fits=fits)
    write_json(output / 'analysis.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--optimizer', choices=['adamw', 'adamh', 'muonh'], default='adamw')
    parser.add_argument('--batch-size', type=int, default=BATCH)
    parser.add_argument('--student-seed', type=int, default=STUDENT_SEED)
    parser.add_argument('--objective', choices=['sample_nll', 'teacher_cross_entropy', WHITENED_CE_OBJECTIVE,
                                               *WHITENED_OBJECTIVES], default='sample_nll')
    parser.add_argument('--initialization', choices=['random', 'teacher_checkpoint'], default='random')
    parser.add_argument('--training-source', choices=['teacher_samples', 'dclm'], default='teacher_samples')
    args = parser.parse_args()
    analyze(optimizer_name=args.optimizer, batch_size=args.batch_size, student_seed=args.student_seed,
            objective=args.objective, initialization=args.initialization, training_source=args.training_source)
