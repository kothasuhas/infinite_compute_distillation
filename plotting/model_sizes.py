"""Default sample-NLL AdamW scaling across model sizes; the target stays d8."""
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import NullFormatter

from experiments.model_sizes.spec import ALL_MODELS, architecture_for, method_for, parameter_count
from experiments.true_target.spec import HORIZONS, ROOT
from plotting.common import load_results, make_plots, setup_style, PowerScalingLaw

COLORS = ('#5178D5', '#45BFC6', '#e74c3c', '#55A630', '#7030A0', '#F8961E', '#C7A020')
MARKERS = ('o', '^', 'D', 's', 'v', 'P', 'X')


def make_comparison(results_dir=None, output_dir=None, allow_partial=False):
    setup_style()
    fig, ax = plt.subplots(figsize=(8, 5.3))
    import json
    teacher = json.loads((ROOT / 'assets/d8_config.json').read_text())
    reference_hash, estimates, partial = None, {}, False
    for model, color, marker in zip(ALL_MODELS, COLORS, MARKERS):
        method = method_for(model)
        path = Path(results_dir or ROOT / 'results') / f'{method}.json'
        if not path.exists() and allow_partial:
            partial = True
            continue
        bundle, rows, points = load_results(method, results_dir, allow_partial)
        sha = rows[0]['target_sha256']
        if reference_hash is not None and sha != reference_hash:
            raise RuntimeError('Model-size comparison mixes frozen teachers')
        reference_hash = sha
        finished = {(r['predicted_tokens'], r['lr']) for r in bundle['runs'] if r.get('complete')}
        partial |= bool(set(map(tuple, bundle['required']))-finished)
        points = [p for p in points if p['status'] == 'interpolated']
        partial |= len(points) != len(HORIZONS)
        if not points:
            continue
        xs = np.asarray([p['predicted_tokens'] for p in points])
        ys = np.asarray([p['conditional_kl'] for p in points])
        count = parameter_count(architecture_for(teacher, model))
        ax.plot(xs, ys, color=color, marker=marker, lw=1.5,
                label=f'{model} ({count/1e6:.1f}M)', zorder=5)
        if len(points) >= 4:
            fit = PowerScalingLaw().fit(xs, ys)
            grid = np.geomspace(xs.min(), xs.max()*4, 200)
            ax.plot(grid, fit.evaluate(grid), '--', color=color, alpha=.65, lw=1)
        estimates[model] = points
    ticks = list(HORIZONS)+[4*max(HORIZONS)]
    ax.set_xscale('log')
    ax.set_xticks(ticks, [f'{v/1e6:.1f}M' if v < 1e9 else f'{v/1e9:.2f}B' for v in ticks])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(bottom=0)
    ax.set_xlabel('Fresh target-sample training tokens, $D$')
    ax.set_ylabel('Conditional KL to frozen d8 target (nats / token)')
    ax.set_title('Default AdamW sample training by model size'+(' — partial' if partial else ''))
    ax.grid(True, ls=':', alpha=.3)
    ax.legend(title='Student parameters', fontsize=9)
    fig.text(.5, .01, 'Same target and data; LR selected by tune NLL. Bracketed interpolations only.',
             ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .04, 1, 1))
    output = Path(output_dir or ROOT / 'plots') / 'model_sizes'
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / 'comparison.png', dpi=300, bbox_inches='tight')
    plt.close(fig)
    return estimates


def regenerate(results_dir=None, output_dir=None, allow_partial=False):
    for model in ALL_MODELS:
        method = method_for(model)
        path = Path(results_dir or ROOT / 'results') / f'{method}.json'
        if path.exists() or not allow_partial:
            make_plots(method, results_dir, output_dir, allow_partial)
    return make_comparison(results_dir, output_dir, allow_partial)
