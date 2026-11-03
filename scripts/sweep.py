"""Print a full sweep by default; submit only with --submit and explicit cluster settings."""
import argparse
import importlib
from experiments.true_target.spec import HORIZONS, LEARNING_RATES, RESULTS, WHITENED_OBJECTIVES, write_json
from scripts.train_one import METHODS


def debug_baseline():
    from experiments.true_target.train import train_model
    result = train_model('student', tokens=HORIZONS[0], lr=.003, debug=True)
    assert result['outcome']['completed_steps'] == 8
    return result


def train_baseline(tokens, lr):
    from experiments.true_target.train import train_model
    return train_model('student', tokens=tokens, lr=lr)


def finalize_baseline():
    from experiments.true_target.launch import finalize
    return finalize()


def baseline(submit=False):
    from slurm_launch import launch_job, launch_job_array
    from experiments.true_target.launch import ENV
    calls = [f'train_baseline(tokens={t}, lr={lr!r})' for t in reversed(HORIZONS) for lr in LEARNING_RATES]
    print('AdamW baseline: 5 horizons x 5 LRs = 25 cells')
    for call in calls:
        print(call)
    if not submit:
        return
    path = RESULTS / 'standalone_pipeline.json'
    if path.exists():
        raise RuntimeError(f'Baseline already submitted; inspect {path}')
    debug = launch_job('debug_baseline()', 'gpu', 1, cpus=2, mem=32,
                       extra_env=ENV, time_limit='00:15:00')
    sweep = launch_job_array(calls, 'gpu', 1, cpus=2, mem=32, max_concurrent=8,
                             dependency=f'afterok:{debug}', extra_env=ENV, time_limit='24:00:00')
    finalizer = launch_job('finalize_baseline()', 'cpu', 0, cpus=4, mem=32,
                           dependency=f'afterany:{sweep}', extra_env=ENV, time_limit='01:00:00')
    write_json(path, dict(debug=debug, sweep=sweep, finalize=finalizer))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', choices=METHODS, required=True)
    parser.add_argument('--submit', action='store_true')
    args = parser.parse_args()
    if args.method == 'adamw_seed123':
        baseline(args.submit)
    elif METHODS[args.method].get('student_model'):
        parser.error('For the six-size sweep use: python -m experiments.model_sizes.launch [--submit]. '
                     'Individual model-size methods are supported by scripts.train_one.')
    elif args.method in WHITENED_OBJECTIVES.values():
        from experiments.true_target.launch_whitened_mse import pipeline
        pipeline(args.submit)
    elif args.method == 'adamw_wce_seed42':
        from experiments.true_target.launch_whitened_ce import pipeline
        pipeline(args.submit)
    elif args.method == 'adamw_random_target':
        from experiments.random_target.launch import pipeline
        pipeline(args.submit)
    elif args.method == 'adamw_logits_dclm_seed42':
        from experiments.true_target.launch_adamw_logits_dclm import pipeline
        pipeline(args.submit)
    elif args.method in {'adamw_seed42', 'adamw_logits_seed42', 'adamw_logits_from_teacher'}:
        from experiments.true_target.launch_adamw_seed42 import pipeline
        options = METHODS[args.method]
        pipeline(args.submit, objective=options.get('objective', 'sample_nll'),
                 initialization=options.get('initialization', 'random'))
    else:
        module = {'adamh': 'launch_adamh', 'muonh': 'launch_muonh',
                  'adamw_bs1024': 'launch_adamw_bs1024'}[args.method]
        importlib.import_module('experiments.true_target.'+module).pipeline(args.submit)


if __name__ == '__main__':
    main()
