"""Held-out conditional KL comparison against the original KL-only baseline."""
from pathlib import Path

import numpy as np
from experiments.true_target.spec import HORIZONS
from plotting.common import load_results, setup_style, PowerScalingLaw
from matplotlib import pyplot as plt
from matplotlib.ticker import NullFormatter
from settings import REPO

METHODS = {
    'adamw_logits_seed42': ('KL only', '#e74c3c', 'o'),
    'adamw_wmse_scheduled_seed42': ('KL + scheduled whitened MSE', '#7030A0', 's'),
    'adamw_wmse_only_seed42': ('Whitened MSE only', '#55A630', '^'),
    'adamw_wmse_fixed_seed42': ('KL + fixed 4× whitened MSE', '#5178D5', 'D'),
}


def make_comparison(results_dir=None, output_dir=None, allow_partial=False):
    setup_style()
    fig, ax = plt.subplots(figsize=(7.6, 5.2))
    partial = False
    hashes = []
    estimates = {}
    for method, (label, color, marker) in METHODS.items():
        path = Path(results_dir or REPO / 'results') / f'{method}.json'
        if not path.exists() and allow_partial:
            partial = True
            continue
        bundle, rows, points = load_results(method, results_dir, allow_partial)
        hashes.append(rows[0]['target_sha256'])
        finished = {(r['predicted_tokens'], r['lr']) for r in bundle['runs'] if r.get('complete')}
        partial |= bool(set(map(tuple, bundle['required']))-finished) or len(points) != len(HORIZONS)
        # Only show bracketed interpolation estimates in the comparison. The
        # per-method figures expose raw LR coverage and boundary selections.
        points = [p for p in points if p['status'] == 'interpolated']
        if not points:
            continue
        xs = np.array([p['predicted_tokens'] for p in points])
        ys = np.array([p['conditional_kl'] for p in points])
        estimates[method] = points
        ax.plot(xs, ys, marker=marker, color=color, label=label, lw=1.5, zorder=5)
        if len(points) >= 4:
            fit = PowerScalingLaw().fit(xs, ys)
            grid = np.geomspace(xs.min(), xs.max()*4, 200)
            ax.plot(grid, fit.evaluate(grid), '--', color=color, alpha=.65, lw=1)
    if hashes and not all(h == hashes[0] for h in hashes):
        raise RuntimeError('Comparison mixes different frozen teachers')
    ticks = list(HORIZONS)+[4*max(HORIZONS)]
    ax.set_xscale('log')
    ax.set_xticks(ticks, [f'{t/1e6:.1f}M' if t < 1e9 else f'{t/1e9:.2f}B' for t in ticks])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(bottom=0)
    ax.set_xlabel('Fresh target-sample training tokens, $D$')
    ax.set_ylabel('Conditional KL to true target (nats / token)')
    ax.set_title('Whitened MSE ablations'+(' — partial' if partial else ''))
    ax.grid(True, ls=':', alpha=.3)
    ax.legend(fontsize=9)
    fig.text(.5, .01, 'LRs selected by independent tune sample NLL; test KL interpolated at that LR.',
             ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .04, 1, 1))
    output = Path(output_dir or REPO / 'plots') / 'whitened_mse'
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / 'comparison.png', dpi=300, bbox_inches='tight')
    plt.close(fig)
    return estimates
