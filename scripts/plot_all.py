"""Regenerate every completed distillation sweep figure."""
from plotting.common import COMPLETED_METHODS, make_plots

if __name__ == "__main__":
    for method in COMPLETED_METHODS:
        make_plots(method)
