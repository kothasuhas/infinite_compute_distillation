"""Joint jag/MISO AdamW, batch 4096, seed 42, full teacher-probability targets."""
import argparse

from experiments.true_target.launch_adamw_seed42 import pipeline, recover_debug
from experiments.true_target.logit_distillation import OBJECTIVE


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--submit", action="store_true")
    parser.add_argument("--recover-debug", action="store_true")
    args = parser.parse_args()
    if args.recover_debug:
        recover_debug(submit=args.submit, objective=OBJECTIVE)
    else:
        pipeline(submit=args.submit, objective=OBJECTIVE)
