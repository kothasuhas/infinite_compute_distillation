"""Regenerate three two-panel figures and the KL comparison; no GPU required."""
import argparse
from pathlib import Path
from experiments.true_target.spec import WHITENED_OBJECTIVES
from plotting.common import make_plots
from plotting.whitened_mse import make_comparison


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir', type=Path)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--allow-partial', action='store_true')
    args = parser.parse_args()
    for method in WHITENED_OBJECTIVES.values():
        make_plots(method, args.results_dir, args.output_dir, args.allow_partial)
    make_comparison(args.results_dir, args.output_dir, args.allow_partial)
