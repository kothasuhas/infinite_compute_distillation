"""CPU-only plotting from checked-in measured runs; no checkpoints, HF, or W&B required."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.optimize import curve_fit
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import NullFormatter
from experiments.true_target.lr_interpolation import interpolate_lr, evaluate_lr_curve
from experiments.true_target.spec import HORIZONS, MODEL_SIZE_STUDENTS
from settings import REPO

COLORS = ["#5178D5", "#45BFC6", "#55A630", "#7030A0", "#F8961E"]
RED = "#e74c3c"
PURPLE = "#7030A0"
METHODS = {
    "adamw_seed123": "AdamW, batch 4096, seed 123",
    "adamw_random_target": "Frozen random d8 target; AdamW, batch 4096, seed 123",
    "adamh": "AdamH, batch 4096, seed 123",
    "adamw_bs1024": "AdamW, batch 1024, seed 123",
    "muonh": "MuonH, batch 4096, seed 123",
    "adamw_seed42": "AdamW, batch 4096, seed 42",
    "adamw_logits_seed42": "AdamW logit distillation, batch 4096, seed 42",
    "adamw_logits_from_teacher": "AdamW logit distillation from trained teacher, batch 4096",
    "adamw_logits_dclm_seed42": "AdamW logit distillation on DCLM, batch 4096, seed 42",
    "adamw_wmse_scheduled_seed42": "KL + scheduled whitened MSE; AdamW, batch 4096, seed 42",
    "adamw_wmse_only_seed42": "Whitened MSE only; AdamW, batch 4096, seed 42",
    "adamw_wmse_fixed_seed42": "KL + fixed 4x whitened MSE; AdamW, batch 4096, seed 42",
    "adamw_wce_seed42": "Whitened-logit cross-entropy; AdamW, batch 4096, seed 42",
}
METHODS.update({f'adamw_{model}_seed123': 'AdamW sample training, batch 4096, seed 123'
                for model in MODEL_SIZE_STUDENTS})
PLOT_TITLES = {
    'adamw_seed123': 'AdamW',
    'muonh': 'MuonH',
    'adamw_logits_seed42': 'AdamW with logits',
}
COMPLETED_METHODS = [method for method in METHODS
                     if method not in {'adamw_logits_from_teacher', 'adamw_logits_dclm_seed42', 'adamw_random_target'}
                     and not method.startswith(('adamw_wmse_', 'adamw_wce_', 'adamw_d'))]


def setup_style():
    available = {font.name for font in font_manager.fontManager.ttflist}
    font = next((name for name in ["P052", "Palatino", "Palatino Linotype", "DejaVu Serif"] if name in available), "serif")
    plt.rcParams.update({"font.family": font, "font.size": 11,
                         "mathtext.fontset": "custom", "mathtext.rm": font,
                         "mathtext.it": font+":italic", "mathtext.bf": font+":bold"})


class PowerScalingLaw:
    def __init__(self, floor=0.0, free_floor=True):
        self.floor = floor
        self.free_floor = free_floor

    def fit(self, tokens, losses):
        x = np.asarray(tokens) / 1e8
        y = np.asarray(losses) - self.floor
        if self.free_floor:
            self.parameters, _ = curve_fit(lambda x, a, b, c: a / x ** b + c,
                                           x, y, p0=[max(y[0], 0.01), .5, 0.],
                                           bounds=([0, .001, 0], [100, 5, max(y.max(), .001)]), maxfev=50000)
        else:
            ab, _ = curve_fit(lambda x, a, b: a / x ** b, x, y,
                              p0=[max(y[0], 0.01), .5], bounds=([0, .001], [100, 5]), maxfev=50000)
            self.parameters = np.r_[ab, 0.]
        return self

    def evaluate(self, tokens):
        a, b, c = self.parameters
        return a / (np.asarray(tokens) / 1e8) ** b + c + self.floor

    @property
    def asymptote(self):
        return self.parameters[2] + self.floor

    def __str__(self):
        a, b, c = self.parameters
        return f"$L_\\infty={self.asymptote:.4f},\\ \\beta={b:.2f}$"

def plot_lr_sweeps(ax, results, interpolated, training_label="Fresh target tokens", metric="tune_nll"):
    """Draw the same LR estimates used for the held-out KL stars and scaling fit."""
    if metric not in {"tune_nll", "conditional_kl"}:
        raise ValueError(f"Unsupported LR plot metric: {metric}")
    show_kl = metric == "conditional_kl"
    estimates_by_tokens = {r["predicted_tokens"]: r for r in interpolated}
    for color, tokens in zip(COLORS, HORIZONS):
        group = sorted([r for r in results if r["predicted_tokens"] == tokens], key=lambda r: r["lr"])
        if group:
            estimate = estimates_by_tokens[tokens]
            values = ([r["test"]["conditional_kl"]["mean"] for r in group] if show_kl
                      else [r["final_validation_nll"] for r in group])
            ax.plot([r["lr"] for r in group], values, "o:",
                    color=color, alpha=.55, lw=1,
                    label=f"{tokens / 1e6:.1f}M" +
                          (" (leftmost 3)" if estimate.get("fit_selection") == "leftmost_three" else ""),
                    zorder=3)
            if estimate["status"] == "interpolated":
                grid = np.geomspace(min(estimate["source_lrs"]), max(estimate["source_lrs"]), 200)
                ax.plot(grid, evaluate_lr_curve(estimate, grid, metric=metric), "--", color=color, lw=1.5, zorder=4)
                ax.scatter(estimate["lr"], estimate[metric], marker="*", color=RED,
                           edgecolors=RED, s=135, zorder=6)
    ax.scatter([], [], marker="*", color=RED, s=100,
               label="Tune-selected LR" if show_kl else "Interpolated minimum")
    ax.set_xscale("log")
    observed_lrs = sorted({r["lr"] for r in results})
    ax.set_xticks(observed_lrs, [f"{lr:g}" for lr in observed_lrs])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Peak learning rate")
    ax.set_ylabel("Conditional KL to true target (nats / token)" if show_kl
                  else "Target-sample validation loss (nats / token)")
    if show_kl:
        ax.set_ylim(bottom=0)
    ax.grid(True, ls=":", alpha=.3)
    ax.legend(title=training_label, fontsize=9)
    ax.set_title("Tuning learning rate per token budget" if show_kl
                 else "Local quadratic fits in log learning rate")


def load_results(method, results_dir=None, allow_partial=False):
    path = Path(results_dir or REPO / 'results') / f'{method}.json'
    bundle = json.loads(path.read_text())
    rows = [r for r in bundle['runs'] if r.get('complete') and 'test' in r and not r.get('divergent')]
    expected = set(map(tuple, bundle.get('required', [])))
    finished = {(r['predicted_tokens'], r['lr']) for r in bundle['runs'] if r.get('complete')}
    missing_horizons = set(HORIZONS) - {r['predicted_tokens'] for r in rows}
    if not allow_partial and (expected - finished or missing_horizons):
        raise RuntimeError(f'{method} is incomplete; use --allow-partial for a labeled partial figure')
    if not rows:
        raise RuntimeError(f'No evaluated finite runs for {method}')
    hashes = [r['target_sha256'] for r in rows]
    assert len({r.get('student_model', 'd8') for r in rows}) == 1, 'Mixed student architectures'
    assert all(h == hashes[0] for h in hashes), 'Mixed teacher checkpoints'
    assert all(r['test']['distribution'] == 'true_target_samples' for r in rows), 'KL must use held-out teacher samples'
    if method == 'adamw_logits_dclm_seed42':
        assert all(r.get('training_source') == 'dclm' for r in rows), 'Mixed training input sources'
    if method == 'adamw_random_target':
        assert all(r.get('target_kind') == 'random' for r in rows), 'Expected the frozen random target'
    estimates = [interpolate_lr([r for r in rows if r['predicted_tokens'] == horizon])
                 for horizon in HORIZONS if any(r['predicted_tokens'] == horizon for r in rows)]
    return bundle, rows, estimates


def make_plots(method, results_dir=None, output_dir=None, allow_partial=False):
    setup_style()
    bundle, rows, estimates = load_results(method, results_dir, allow_partial)
    teacher_start = method.endswith('from_teacher')
    dclm_inputs = method == 'adamw_logits_dclm_seed42'
    lr_metric = 'conditional_kl' if method in PLOT_TITLES else 'tune_nll'
    training_label = 'DCLM training-token presentations' if dclm_inputs else 'Fresh target tokens'
    partial = len(estimates) != len(HORIZONS) or bool(set(map(tuple, bundle.get('required', []))) -
        {(r['predicted_tokens'], r['lr']) for r in bundle['runs'] if r.get('complete')})
    xs = np.asarray([r['predicted_tokens'] for r in estimates])
    kl = np.asarray([r['conditional_kl'] for r in estimates])
    fit = PowerScalingLaw().fit(xs, kl) if len(xs) >= 4 and not teacher_start else None
    output = Path(output_dir or REPO / 'plots') / method
    output.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.3))
    plot_lr_sweeps(axes[0], rows, estimates, training_label, metric=lr_metric)
    ax = axes[1]
    ax.scatter([r['predicted_tokens'] for r in rows], [r['test']['conditional_kl']['mean'] for r in rows],
               color=PURPLE, alpha=.18, s=35, label='All measured LRs')
    ax.scatter(xs, kl, color=RED, marker='*', s=135, zorder=6,
               label='Tune-selected LR; interpolated when bracketed')
    ticks = list(HORIZONS)
    if fit:
        grid = np.geomspace(xs.min(), xs.max() * 4, 300)
        ax.plot(grid, fit.evaluate(grid), '--', color=PURPLE, label=str(fit))
        ticks += [4 * max(HORIZONS)]
    ax.set_xscale('log')
    ax.set_xticks(ticks, [f'{t/1e6:.1f}M' if t < 1e9 else f'{t/1e9:.2f}B' for t in ticks])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(bottom=0)
    ax.set_xlabel('DCLM training-token presentations, $D$' if dclm_inputs
                  else 'Fresh target-sample training tokens, $D$')
    ax.set_ylabel('Conditional KL to true target (nats / token)')
    ax.set_title('KL vs. token budget' if method in PLOT_TITLES
                 else 'KL after teacher initialization' if teacher_start
                 else 'Conditional KL vs. training tokens')
    ax.grid(True, linestyle=':', alpha=.3)
    ax.legend(fontsize=8, loc='best')
    title = PLOT_TITLES.get(method, rows[0].get('student_model', 'd8')+', context 16: '+METHODS[method])
    fig.suptitle(title+(' — partial' if partial else ''))
    if teacher_start:
        fig.text(.5, .01, 'Unchanged-teacher KL = 0. Positive-LR drift; no asymptotic recovery fit.', ha='center', fontsize=9)
    if dclm_inputs:
        fig.text(.5, .01, 'Train: original DCLM (cycled beyond 614.4M tokens). Evaluate: independent teacher samples.',
                 ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .04 if teacher_start or dclm_inputs else 0, 1, 1))
    fig.savefig(output / 'scaling.png', dpi=300, bbox_inches='tight')
    plt.close(fig)
    if not method.startswith(('adamw_wmse_', 'adamw_wce_', 'adamw_d')):
        fig, ax = plt.subplots(figsize=(6, 4.7))
        plot_lr_sweeps(ax, rows, estimates, training_label, metric=lr_metric)
        fig.tight_layout()
        fig.savefig(output / 'lr_sweep.png', dpi=300, bbox_inches='tight')
        plt.close(fig)
    print(f'{method}: {len(rows)} finite measured cells -> {output}', flush=True)
    return estimates, fit


def main(method):
    parser = argparse.ArgumentParser(description=METHODS[method])
    parser.add_argument('--results-dir', type=Path, default=REPO / 'results')
    parser.add_argument('--output-dir', type=Path, default=REPO / 'plots')
    parser.add_argument('--allow-partial', action='store_true')
    args = parser.parse_args()
    make_plots(method, args.results_dir, args.output_dir, args.allow_partial)
