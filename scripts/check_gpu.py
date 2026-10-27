"""Optional end-to-end check: exact teacher copy, held-out baseline, eight logit updates."""
import argparse


def run_check():
    from experiments.true_target.launch_adamw_seed42 import debug_initialization
    return debug_initialization(objective='teacher_cross_entropy', initialization='teacher_checkpoint')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--submit', action='store_true')
    args = parser.parse_args()
    if args.submit:
        from slurm_launch import launch_job
        print(launch_job('run_check()', 'gpu', 1, cpus=2, mem=32, time_limit='00:20:00'))
    else:
        print('run_check(): run locally by importing run_check; use --submit for a Slurm GPU check')
