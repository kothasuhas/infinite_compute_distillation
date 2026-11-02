"""Whitened-MSE sweeps on jag/sc-loprio, with GPU gate and recovery."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import json
import math
import subprocess
import time

from experiments.true_target.launch import CPUS, MEM, ENV, GPUS
from experiments.true_target.spec import (
    BATCH, CONTEXT, DATA, HORIZONS, LEARNING_RATES, PAYLOAD, RESULTS, TARGET_SEED,
    WHITENED_OBJECTIVES, frozen_manifest, student_id, write_json,
)
from scripts.train_one import METHODS
from slurm_launch import launch_job, launch_job_array, QUEUE_PARTITIONS, update_array_policy

QUEUE = 'jag_sc_loprio'
MAX_CONCURRENT = None
GPU_PARTITIONS = QUEUE_PARTITIONS[QUEUE]
OUTPUT = RESULTS / 'whitened_mse_pipeline'
METHOD_NAMES = tuple(WHITENED_OBJECTIVES.values())
GPU_ENV = dict(ENV, ICD_SLURM_PARTITIONS=GPU_PARTITIONS)


def gpu_options():
    """Persist evidence-based node exclusions for this sweep and its retries."""
    path = OUTPUT / 'node_exclusions.json'
    if not path.exists():
        return {}
    return dict(exclude=','.join(json.loads(path.read_text())['nodes']))


@contextmanager
def plot_lock():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / 'plot.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def train_student(method, tokens, lr):
    from experiments.true_target.train import train_model
    if method not in METHOD_NAMES:
        raise ValueError(method)
    return train_model('student', tokens=tokens, lr=lr, **METHODS[method])


def debug():
    from experiments.true_target.initialization import validate_initialization_record
    from experiments.true_target.train import train_model
    start = time.time()
    before = frozen_manifest()['sha256']
    verified = {}
    for method in METHOD_NAMES:
        result = train_model('student', tokens=HORIZONS[0], lr=.001, debug=True, **METHODS[method])
        assert result['outcome']['completed_steps'] == result['outcome']['total_steps'] == 8
        assert math.isfinite(result['final_validation_nll'])
        validate_initialization_record(result['initialization'])
        assert result['model_seed'] == TARGET_SEED and result['batch_size'] == BATCH
        assert result['training_source'] == 'teacher_samples'
        diag = result['distillation_training']
        assert diag['teacher_frozen']
        assert diag['supervised_positions'] == 8 * BATCH * PAYLOAD
        assert diag['teacher_forward_calls'] == 8 * 4
        assert diag['last_optimizer_step'] == 7 and diag['total_steps'] == 8
        assert diag['whitening']['provenance']['fit_positions'] == BATCH * PAYLOAD
        expected = 0.0 if 'scheduled' in method else (1.0 if 'only' in method else 4.0)
        assert diag['last_mse_multiplier'] == expected
        verified[method] = dict(final_tune_nll=result['final_validation_nll'],
                                initialization=result['initialization'], diagnostics=diag)
    assert len({r['diagnostics']['whitening']['sha256'] for r in verified.values()}) == 1
    assert frozen_manifest()['sha256'] == before
    record = dict(passed=True, methods=verified, target_sha256=before,
                  batch_size=BATCH, student_seed=TARGET_SEED, context=CONTEXT,
                  elapsed_seconds=time.time()-start)
    write_json(OUTPUT / 'verification.json', record)
    print('WHITENED_MSE_GPU_PASS='+json.dumps(record), flush=True)
    return record


def calls_for(cells):
    # Across all three methods: longest-running horizons first.
    return [f'train_student(method={method!r}, tokens={tokens}, lr={lr!r})'
            for method, tokens, lr in sorted(cells, key=lambda c: (-c[1], c[0], c[2]))]


def submit_cells(cells, dependency=None):
    print(f'Whitened MSE: {len(cells)} cells on {QUEUE}, no concurrency cap', flush=True)
    return launch_job_array(calls_for(cells), QUEUE, GPUS, cpus=CPUS, mem=MEM,
                            max_concurrent=MAX_CONCURRENT, dependency=dependency,
                            extra_env=GPU_ENV, **gpu_options(), time_limit='24:00:00')


def submit_finalizer(job, round_number=0, retry_round=0):
    return launch_job(f'finalize(round_number={round_number}, retry_round={retry_round})',
                      'cpu', 0, cpus=4, mem=32, dependency=f'afterany:{job}',
                      extra_env=GPU_ENV, time_limit='01:00:00')


def required_cells():
    return [(method, tokens, lr) for method in METHOD_NAMES
            for tokens, lr in json.loads((RESULTS / method / 'required.json').read_text())]


def result_row(method, tokens, lr):
    path = RESULTS / method / f'{student_id(tokens, lr, TARGET_SEED)}.json'
    return json.loads(path.read_text()) if path.exists() else {}


def watch_debug(debug_job):
    path = OUTPUT / 'pipeline.json'
    record = json.loads(path.read_text())
    if str(record['debug']) != str(debug_job):
        return
    verification = OUTPUT / 'verification.json'
    if verification.exists() and json.loads(verification.read_text()).get('passed'):
        return
    if record.get('debug_attempt', 0) >= 2:
        write_json(OUTPUT / 'attention_required.json', dict(stage='debug', job=debug_job))
        raise RuntimeError('Whitened-MSE GPU gate repeatedly failed; inspect logs')
    states = subprocess.run(['squeue', '-r', '-h', '-j', str(record['sweep']), '-o', '%T'],
                            text=True, capture_output=True, check=True).stdout.splitlines()
    if not states or any(state.strip() != 'PENDING' for state in states):
        raise RuntimeError('Refusing to replace the gate of a sweep already running')
    replacement = launch_job('debug()', QUEUE, GPUS, cpus=CPUS, mem=MEM,
                             extra_env=GPU_ENV, **gpu_options(), time_limit='00:45:00')
    subprocess.run(['scontrol', 'update', f'JobId={record["sweep"]}',
                    f'Dependency=afterok:{replacement}'], check=True)
    watcher = launch_job(f'watch_debug(debug_job={replacement!r})', 'cpu', 0,
                         cpus=1, mem=8, dependency=f'afterany:{replacement}',
                         extra_env=GPU_ENV, time_limit='00:10:00')
    record.update(debug=replacement, debug_watch=watcher,
                  debug_attempt=record.get('debug_attempt', 0)+1)
    write_json(path, record)


def finalize(round_number=0, retry_round=0):
    with plot_lock():
        return _finalize(round_number, retry_round)


def _finalize(round_number=0, retry_round=0):
    cells = required_cells()
    missing = []
    for method, tokens, lr in cells:
        row = result_row(method, tokens, lr)
        if not (row.get('complete') and ('test' in row or row.get('divergent'))):
            missing.append((method, tokens, lr))
    if missing:
        if retry_round >= 2:
            write_json(OUTPUT / 'attention_required.json', dict(stage='training', missing=missing))
            raise RuntimeError(f'Whitened-MSE cells incomplete after retries: {missing}')
        job = submit_cells(missing)
        followup = submit_finalizer(job, round_number, retry_round+1)
        write_json(OUTPUT / f'retry_{round_number}_{retry_round}.json',
                   dict(job=job, finalize=followup, cells=missing))
        return
    from experiments.true_target.analyze import analyze
    from scripts.export_results import export
    extra, analyses = [], {}
    for method in METHOD_NAMES:
        analysis = analyze(**METHODS[method])
        export(method)
        analyses[method] = analysis
        for best in analysis['best']:
            tokens = best['predicted_tokens']
            if tokens not in analysis['boundaries'] or round_number >= 2:
                continue
            tried = [lr for m, t, lr in cells if m == method and t == tokens]
            lr = best['lr']/3 if best['lr'] == min(tried) else best['lr']*1.5
            extra.append((method, tokens, lr))
    if extra:
        for method in METHOD_NAMES:
            path = RESULTS / method / 'required.json'
            old = json.loads(path.read_text())
            write_json(path, old+[[t, lr] for m, t, lr in extra if m == method])
        job = submit_cells(extra)
        followup = submit_finalizer(job, round_number+1)
        write_json(OUTPUT / f'lr_expansion_{round_number}.json',
                   dict(job=job, finalize=followup, cells=extra))
        return
    from plotting.whitened_mse import make_comparison
    make_comparison()
    boundaries = {m: a['boundaries'] for m, a in analyses.items() if a['boundaries']}
    summary = dict(complete=not boundaries, completed_cells=len(cells), boundary_optima=boundaries,
                   methods={m: dict(interpolated=a['interpolated'], fits=a['fits'])
                            for m, a in analyses.items()})
    write_json(OUTPUT / 'finalized.json', summary)
    if boundaries:
        write_json(OUTPUT / 'attention_required.json', dict(stage='lr_coverage', horizons=boundaries))
        raise RuntimeError('Some LR optima remain unbracketed after two expansions')


def monitor():
    """Keep durable progress and partial figures current while the GPU array runs."""
    from scripts.export_results import export
    from plotting.common import make_plots
    from plotting.whitened_mse import make_comparison
    previous = None
    deadline = time.monotonic() + 6 * 24 * 3600
    while time.monotonic() < deadline:
        cells = required_cells()
        counts = {m: dict(complete=0, divergent=0, required=0) for m in METHOD_NAMES}
        for method, tokens, lr in cells:
            count = counts[method]
            count['required'] += 1
            row = result_row(method, tokens, lr)
            if row.get('complete') and ('test' in row or row.get('divergent')):
                count['complete'] += 1
                count['divergent'] += bool(row.get('divergent'))
        if counts != previous:
            print('WHITENED_MSE_PROGRESS='+json.dumps(counts), flush=True)
            write_json(OUTPUT / 'progress.json', counts)
            with plot_lock():
                for method, count in counts.items():
                    if count['complete'] > count['divergent']:
                        export(method)
                        make_plots(method, allow_partial=True)
                if all(c['complete'] > c['divergent'] for c in counts.values()):
                    make_comparison(allow_partial=True)
            previous = counts
        for marker in ('attention_required.json', 'finalized.json'):
            path = OUTPUT / marker
            if path.exists():
                print(marker+'='+path.read_text(), flush=True)
                return
        time.sleep(60)
    raise RuntimeError('Whitened-MSE monitor reached its six-day limit')


def pipeline(submit=False):
    cells = [(method, tokens, lr) for method in METHOD_NAMES
             for tokens in HORIZONS for lr in LEARNING_RATES]
    print(f'{GPU_PARTITIONS}, uncapped: 3 objectives x 5 horizons x 5 LRs = {len(cells)} cells; submit={submit}')
    for call in calls_for(cells):
        print(call)
    if not submit:
        return
    path = OUTPUT / 'pipeline.json'
    if path.exists():
        print('Whitened-MSE pipeline already submitted; preserving jobs', flush=True)
        return json.loads(path.read_text())
    manifest = frozen_manifest()
    for split in ('train', 'tune', 'test'):
        metadata = json.loads((DATA / f'samples_{split}/metadata.json').read_text())
        assert metadata['target_sha256'] == manifest['sha256']
    from experiments.true_target.initialization import audit_initialization
    audit_initialization()
    for key in ('TMPDIR', 'TORCHINDUCTOR_CACHE_DIR', 'TRITON_CACHE_DIR', 'WANDB_DIR'):
        from pathlib import Path
        Path(ENV[key]).mkdir(parents=True, exist_ok=True)
    for method in METHOD_NAMES:
        write_json(RESULTS / method / 'required.json', [[t, lr] for m, t, lr in cells if m == method])
    gpu_debug = launch_job('debug()', QUEUE, GPUS, cpus=CPUS, mem=MEM,
                           extra_env=GPU_ENV, **gpu_options(), time_limit='00:45:00')
    sweep = submit_cells(cells, dependency=f'afterok:{gpu_debug}')
    finalizer = submit_finalizer(sweep)
    record = dict(debug=gpu_debug, sweep=sweep, finalize=finalizer, methods=METHOD_NAMES,
                  gpu_queue=QUEUE, gpu_partitions=GPU_PARTITIONS, max_concurrent=MAX_CONCURRENT,
                  batch_size=BATCH, student_seed=TARGET_SEED, horizons=HORIZONS,
                  learning_rates=LEARNING_RATES, target_sha256=manifest['sha256'])
    write_json(path, record)
    record['debug_watch'] = launch_job(f'watch_debug(debug_job={gpu_debug!r})', 'cpu', 0,
                                     cpus=1, mem=8, dependency=f'afterany:{gpu_debug}',
                                     extra_env=GPU_ENV, time_limit='00:10:00')
    record['monitor'] = launch_job('monitor()', 'cpu', 0, cpus=2, mem=8,
                                 extra_env=GPU_ENV, time_limit='168:00:00')
    write_json(path, record)
    return record


def update_queue(submit=False):
    """Apply the current queue/cap settings to already-submitted pending arrays."""
    path = OUTPUT / 'pipeline.json'
    record = json.loads(path.read_text())
    arrays = {str(record['sweep'])}
    for pattern in ('retry_*.json', 'lr_expansion_*.json'):
        for receipt in OUTPUT.glob(pattern):
            value = json.loads(receipt.read_text())
            if value.get('job'):
                arrays.add(str(value['job']))
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    updates = [update_array_policy(array, QUEUE, max_concurrent=MAX_CONCURRENT,
                                  exclude=gpu_options().get('exclude'),
                                  submit=submit, audit_path=OUTPUT / f'queue_update_{stamp}_{array}.json')
               for array in sorted(arrays)]
    if submit:
        record.update(gpu_queue=QUEUE, gpu_partitions=GPU_PARTITIONS,
                      max_concurrent=MAX_CONCURRENT, scheduling_updated_utc=stamp)
        write_json(path, record)
    return updates


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--submit', action='store_true')
    parser.add_argument('--update-queue', action='store_true', help='Update pending arrays; preserve running cells')
    args = parser.parse_args()
    (update_queue if args.update_queue else pipeline)(args.submit)
