"""AdamW logit-distillation ablation initialized at the frozen trained teacher."""
import argparse

from experiments.true_target.launch_adamw_seed42 import pipeline, recover_debug


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--submit", action="store_true")
    parser.add_argument("--recover-debug", action="store_true")
    args = parser.parse_args()
    options = dict(submit=args.submit, objective="teacher_cross_entropy", initialization="teacher_checkpoint")
    (recover_debug if args.recover_debug else pipeline)(**options)
