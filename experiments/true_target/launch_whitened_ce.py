"""One whitened-logit CE objective: five token horizons x five initial LRs."""
import argparse
from contextlib import contextmanager
import fcntl
import json
import math
from pathlib import Path
import subprocess
import time

from experiments.true_target.launch import CPUS, MEM, GPUS
from experiments.true_target.launch_whitened_mse import (
    QUEUE, GPU_ENV, GPU_PARTITIONS, gpu_options as inherited_gpu_options,
)
from experiments.true_target.spec import (
    BATCH, DATA, HORIZONS, LEARNING_RATES, PAYLOAD, RESULTS, TARGET_SEED,
    WHITENED_CE_OBJECTIVE, frozen_manifest, student_id, write_json,
)
from scripts.train_one import METHODS
from slurm_launch import launch_job, launch_job_array

METHOD = 'adamw_wce_seed42'
OPTIONS = METHODS[METHOD]
OUTPUT = RESULTS / 'whitened_ce_pipeline'
RUNS = RESULTS / METHOD


def gpu_options():
    inherited = inherited_gpu_options().get('exclude', '')
    local = OUTPUT / 'node_exclusions.json'
    extra = json.loads(local.read_text())['nodes'] if local.exists() else []
    nodes = sorted(set(filter(None, inherited.split(','))) | set(extra))
    return dict(exclude=','.join(nodes)) if nodes else {}


@contextmanager
def plot_lock():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / 'plot.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def train_student(tokens, lr):
    from experiments.true_target.train import train_model
    return train_model('student', tokens=tokens, lr=lr, **OPTIONS)


def debug():
    from experiments.true_target.initialization import validate_initialization_record
    from experiments.true_target.train import train_model
    from experiments.true_target.whitened_mse import BASIS_DIR
    before = frozen_manifest()['sha256']
    result = train_model('student', tokens=HORIZONS[0], lr=.001, debug=True, **OPTIONS)
    assert result['outcome']['completed_steps'] == result['outcome']['total_steps'] == 8
    assert math.isfinite(result['final_validation_nll'])
    validate_initialization_record(result['initialization'])
    assert result['training_objective'] == WHITENED_CE_OBJECTIVE
    assert result['model_seed'] == TARGET_SEED and result['batch_size'] == BATCH
    assert result['training_source'] == 'teacher_samples'
    diag = result['distillation_training']
    assert diag['teacher_frozen'] and diag['teacher_forward_calls'] == 8*4
    assert diag['supervised_positions'] == 8*BATCH*PAYLOAD
    assert diag['coefficient'] == 1.0 and diag['unwhitened_kl_weight'] == diag['mse_weight'] == 0.0
    assert diag['whitening']['provenance']['fit_positions'] == BATCH*PAYLOAD
    assert diag['whitening']['sha256'] == json.loads((BASIS_DIR / 'basis.json').read_text())['sha256']
    assert frozen_manifest()['sha256'] == before
    verification = dict(passed=True, objective=WHITENED_CE_OBJECTIVE, batch_size=BATCH,
                        student_seed=TARGET_SEED, target_sha256=before,
                        initialization=result['initialization'], diagnostics=diag,
                        final_target_sample_tune_nll=result['final_validation_nll'])
    write_json(OUTPUT / 'verification.json', verification)
    print('WHITENED_CE_GPU_PASS='+json.dumps(verification), flush=True)


def submit_cells(cells, dependency=None):
    calls = [f'train_student(tokens={tokens}, lr={lr!r})'
             for tokens, lr in sorted(cells, key=lambda cell: (-cell[0], cell[1]))]
    print(f'Whitened CE: {len(calls)} cells on {GPU_PARTITIONS}, no concurrency cap', flush=True)
    return launch_job_array(calls, QUEUE, GPUS, cpus=CPUS, mem=MEM, dependency=dependency,
                            extra_env=GPU_ENV, **gpu_options(), time_limit='24:00:00')


def submit_finalizer(job, round_number=0, retry_round=0):
    return launch_job(f'finalize(round_number={round_number}, retry_round={retry_round})',
                      'cpu', 0, cpus=4, mem=32, dependency=f'afterany:{job}',
                      extra_env=GPU_ENV, time_limit='01:00:00')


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
        raise RuntimeError('Whitened-CE GPU gate repeatedly failed; inspect logs')
    states = subprocess.run(['squeue', '-r', '-h', '-j', str(record['sweep']), '-o', '%T'],
                            capture_output=True, text=True, check=True).stdout.splitlines()
    if not states or any(state.strip() != 'PENDING' for state in states):
        raise RuntimeError('Refusing to change a gate after student jobs started')
    replacement = launch_job('debug()', QUEUE, GPUS, cpus=CPUS, mem=MEM,
                             extra_env=GPU_ENV, **gpu_options(), time_limit='00:30:00')
    subprocess.run(['scontrol', 'update', f'JobId={record["sweep"]}',
                    f'Dependency=afterok:{replacement}'], check=True)
    record.update(debug=replacement, debug_attempt=record.get('debug_attempt', 0)+1)
    record['debug_watch'] = launch_job(f'watch_debug(debug_job={replacement!r})', 'cpu', 0,
        cpus=1, mem=8, dependency=f'afterany:{replacement}', extra_env=GPU_ENV, time_limit='00:10:00')
    write_json(path, record)


def result_rows():
    return [json.loads(path.read_text()) for path in RUNS.glob('d8-t*-lr*-seed42.json')]


def finalize(round_number=0, retry_round=0):
    with plot_lock():
        required = json.loads((RUNS / 'required.json').read_text())
        finished = {(r['predicted_tokens'], r['lr']) for r in result_rows()
                    if r.get('complete') and ('test' in r or r.get('divergent'))}
        missing = [cell for cell in required if tuple(cell) not in finished]
        if missing:
            if retry_round >= 2:
                write_json(OUTPUT / 'attention_required.json', dict(stage='training', missing=missing))
                raise RuntimeError(f'Whitened-CE cells repeatedly incomplete: {missing}')
            job = submit_cells(missing)
            followup = submit_finalizer(job, round_number, retry_round+1)
            write_json(OUTPUT / f'retry_{round_number}_{retry_round}.json',
                       dict(job=job, finalize=followup, cells=missing))
            return
        from experiments.true_target.analyze import analyze
        from scripts.export_results import export
        analysis = analyze(**OPTIONS)
        export(METHOD)
        extra = []
        if round_number < 2:
            for best in analysis['best']:
                tokens = best['predicted_tokens']
                if tokens in analysis['boundaries']:
                    tried = [lr for horizon, lr in required if horizon == tokens]
                    extra.append([tokens, best['lr']/3 if best['lr'] == min(tried) else best['lr']*1.5])
        if extra:
            write_json(RUNS / 'required.json', required+extra)
            job = submit_cells(extra)
            followup = submit_finalizer(job, round_number+1)
            write_json(OUTPUT / f'lr_expansion_{round_number}.json',
                       dict(job=job, finalize=followup, cells=extra))
            return
        write_json(OUTPUT / 'finalized.json', dict(complete=not analysis['boundaries'], method=METHOD,
                   completed_cells=len(required), boundary_optima=analysis['boundaries'],
                   interpolated=analysis['interpolated'], fits=analysis['fits'],
                   evaluation_metric='ordinary conditional KL to original teacher on held-out teacher samples'))
        if analysis['boundaries']:
            write_json(OUTPUT / 'attention_required.json', dict(stage='lr_coverage', horizons=analysis['boundaries']))
            raise RuntimeError('Some whitened-CE LR optima remain on grid boundaries')


def monitor():
    from plotting.common import make_plots
    from scripts.export_results import export
    previous = None
    deadline = time.monotonic()+6*24*3600
    while time.monotonic() < deadline:
        rows = [r for r in result_rows() if r.get('complete') and ('test' in r or r.get('divergent'))]
        counts = dict(complete=len(rows), divergent=sum(bool(r.get('divergent')) for r in rows),
                      required=len(json.loads((RUNS / 'required.json').read_text())))
        if counts != previous:
            write_json(OUTPUT / 'progress.json', counts)
            print('WHITENED_CE_PROGRESS='+json.dumps(counts), flush=True)
            if counts['complete'] > counts['divergent']:
                with plot_lock():
                    export(METHOD)
                    make_plots(METHOD, allow_partial=True)
            previous = counts
        for marker in ('attention_required.json', 'finalized.json'):
            if (OUTPUT / marker).exists():
                print(marker+'='+(OUTPUT / marker).read_text(), flush=True)
                return
        time.sleep(60)
    raise RuntimeError('Whitened-CE monitor reached its six-day limit')


def pipeline(submit=False):
    required = [(tokens, lr) for tokens in HORIZONS for lr in LEARNING_RATES]
    print(f'One whitened-logit CE objective: 5 horizons x 5 LRs = 25 cells; submit={submit}')
    print(f'AdamW, batch {BATCH}, seed {TARGET_SEED}; {GPU_PARTITIONS}; no concurrency cap')
    for tokens, lr in sorted(required, key=lambda cell: (-cell[0], cell[1])):
        print(f'train_student(tokens={tokens}, lr={lr!r})')
    if not submit:
        return
    path = OUTPUT / 'pipeline.json'
    if path.exists():
        print('Whitened-CE pipeline already submitted; preserving existing jobs', flush=True)
        return json.loads(path.read_text())
    manifest = frozen_manifest()
    for split in ('train', 'tune', 'test'):
        metadata = json.loads((DATA / f'samples_{split}/metadata.json').read_text())
        assert metadata['target_sha256'] == manifest['sha256']
    from experiments.true_target.initialization import audit_initialization
    audit_initialization()
    for key in ('TMPDIR', 'TORCHINDUCTOR_CACHE_DIR', 'TRITON_CACHE_DIR', 'WANDB_DIR'):
        Path(GPU_ENV[key]).mkdir(parents=True, exist_ok=True)
    write_json(RUNS / 'required.json', required)
    gpu_debug = launch_job('debug()', QUEUE, GPUS, cpus=CPUS, mem=MEM,
                           extra_env=GPU_ENV, **gpu_options(), time_limit='00:30:00')
    sweep = submit_cells(required, dependency=f'afterok:{gpu_debug}')
    finalizer = submit_finalizer(sweep)
    record = dict(method=METHOD, objective=WHITENED_CE_OBJECTIVE, debug=gpu_debug, sweep=sweep,
                  finalize=finalizer, gpu_partitions=GPU_PARTITIONS, max_concurrent=None,
                  batch_size=BATCH, student_seed=TARGET_SEED, learning_rates=LEARNING_RATES,
                  horizons=HORIZONS, target_sha256=manifest['sha256'], exclusions=gpu_options())
    write_json(path, record)
    record['debug_watch'] = launch_job(f'watch_debug(debug_job={gpu_debug!r})', 'cpu', 0,
        cpus=1, mem=8, dependency=f'afterany:{gpu_debug}', extra_env=GPU_ENV, time_limit='00:10:00')
    record['monitor'] = launch_job('monitor()', 'cpu', 0, cpus=2, mem=8,
        extra_env=GPU_ENV, time_limit='168:00:00')
    write_json(path, record)
    return record


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--submit', action='store_true')
    args = parser.parse_args()
    pipeline(args.submit)
