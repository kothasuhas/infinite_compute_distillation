"""Regenerate per-size LR/KL figures and the d6--d12 comparison without GPUs."""
import argparse
from pathlib import Path
from plotting.model_sizes import regenerate

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir', type=Path)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--allow-partial', action='store_true')
    args = parser.parse_args()
    regenerate(args.results_dir, args.output_dir, args.allow_partial)
