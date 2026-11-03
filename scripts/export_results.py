"""Export evaluated run metadata into small portable result bundles for plotting."""
import argparse
import json
from pathlib import Path
from scripts.train_one import METHODS
from experiments.true_target.spec import RESULTS, ROOT, experiment_variant, experiment_learning_rates, HORIZONS

FIELDS = ['name', 'lr', 'model_seed', 'optimizer', 'training_objective', 'student_initialization',
          'batch_size', 'num_micro_batches', 'input_tokens', 'predicted_tokens', 'final_validation_nll',
          'complete', 'divergent', 'test', 'target_sha256', 'distillation', 'training_source', 'training_data',
          'target_kind', 'distillation_training', 'initialization', 'student_model',
          'student_architecture', 'student_parameter_count']


def export(method, output_dir=None):
    if method == 'adamw_random_target':
        from experiments.random_target.target import verify_target
        from experiments.true_target.spec import FROZEN
        verify_target(FROZEN)
    args = METHODS[method]
    variant = experiment_variant(**args)
    folder = RESULTS / variant
    model = args.get('student_model', 'd8')
    rows = [json.loads(path.read_text()) for path in sorted(folder.glob(f'{model}-t*-lr*-seed*.json'))]
    rows = [{k: row[k] for k in FIELDS if k in row} for row in rows
            if row.get('complete') and ('test' in row or row.get('divergent'))]
    if not rows:
        raise RuntimeError(f'No evaluated runs in {folder}')
    required_file = folder / 'required.json'
    required = json.loads(required_file.read_text()) if required_file.exists() else [
        [tokens, lr] for tokens in HORIZONS for lr in experiment_learning_rates(**args)]
    bundle = dict(method=method, source_variant=variant, required=required, runs=rows)
    baseline = folder / 'teacher_checkpoint_baseline.json'
    if baseline.exists():
        control = json.loads(baseline.read_text())
        bundle['baseline'] = {k: control[k] for k in ['test', 'target_sha256']}
    output = Path(output_dir or ROOT / 'results') / f'{method}.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(bundle, indent=2, sort_keys=True)+'\n')
    print(f'{len(rows)} evaluated runs -> {output}')
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', choices=METHODS, required=True)
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    export(args.method, args.output_dir)
