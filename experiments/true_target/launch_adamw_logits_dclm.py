"""DCLM-input logit distillation; fixed teacher-sample validation and test KL.

Five horizons x five LRs, with the original LR expansion/interpolation procedure.
The 1.006B horizon cycles the exact 614.4M-token teacher-training set. No hard
DCLM labels enter the objective, LR selection, or reported test metric.
"""
import argparse
import json
import math
import shutil
import subprocess
from pathlib import Path

from experiments.true_target.launch import CPUS, MEM, ENV, GPUS, MAX_CONCURRENT
from experiments.true_target.queue_policy import QUEUE, GPU_LAUNCH_OPTIONS
from experiments.true_target.spec import (
    BATCH, CONTEXT, DATA, FROZEN, HORIZONS, LEARNING_RATES, PAYLOAD, PLOTS,
    RESULTS, SCRATCH, TARGET_SEED, digest, frozen_manifest, student_id, write_json,
)
from scripts.train_one import METHODS
from slurm_launch import launch_job, launch_job_array

METHOD = 'adamw_logits_dclm_seed42'
OPTIONS = METHODS[METHOD]
OUTPUT = RESULTS / METHOD


def train_student(tokens, lr):
    from experiments.true_target.train import train_model
    return train_model('student', tokens=tokens, lr=lr, **OPTIONS)


def debug_inputs():
    from experiments.true_target.initialization import validate_initialization_record
    from experiments.true_target.train import train_model
    before = frozen_manifest()['sha256']
    result = train_model('student', tokens=HORIZONS[0], lr=.001, debug=True, **OPTIONS)
    assert result['outcome']['completed_steps'] == result['outcome']['total_steps'] == 8
    assert result['training_source'] == 'dclm'
    assert result['training_data']['split'] == 'dclm_train'
    assert result['training_data']['sha256'] == frozen_manifest()['dclm_train_sha256']
    assert result['validation_distribution'] == 'true_target_samples'
    assert math.isfinite(result['final_validation_nll'])
    assert result['model_seed'] == TARGET_SEED
    validate_initialization_record(result['initialization'])
    assert result['batch_size'] == BATCH and result['num_micro_batches'] == 4
    assert result['predicted_tokens'] == 8 * BATCH * PAYLOAD
    diagnostics = result['distillation_training']
    assert diagnostics['teacher_frozen']
    assert diagnostics['teacher_forward_calls'] == 32
    assert diagnostics['supervised_positions'] == 8 * BATCH * PAYLOAD
    assert frozen_manifest()['sha256'] == before
    assert all(row['validation_distribution'] == 'true_target_samples' for row in result['history'])
    verification = dict(passed=True, training_source='dclm', training_data=result['training_data'],
                        target_sha256=before, validation_distribution='true_target_samples',
                        initialization=result['initialization'], distillation_training=diagnostics,
                        completed_updates=8, batch_size=BATCH,
                        input_tokens_per_update=BATCH * CONTEXT,
                        predicted_tokens_per_update=BATCH * PAYLOAD)
    write_json(OUTPUT / 'verification.json', verification)
    print('DCLM_LOGITS_DEBUG_PASS='+json.dumps(verification), flush=True)
    return verification


def calls_for(cells):
    return [f'train_student(tokens={tokens}, lr={lr!r})' for tokens, lr in sorted(cells, reverse=True)]


def submit_cells(cells, dependency=None):
    calls = calls_for(cells)
    print(f'{METHOD}: {len(calls)} cells, longest horizons first, concurrency={MAX_CONCURRENT}', flush=True)
    return launch_job_array(calls, QUEUE, GPUS, cpus=CPUS, mem=MEM,
                            max_concurrent=MAX_CONCURRENT, dependency=dependency,
                            extra_env=ENV, **GPU_LAUNCH_OPTIONS, time_limit='12:00:00')


def submit_finalizer(job, round_number=0, retry_round=0):
    return launch_job(f'finalize(round_number={round_number}, retry_round={retry_round})',
                      'cpu', 0, cpus=4, mem=32, dependency=f'afterany:{job}',
                      extra_env=ENV, time_limit='01:00:00')


def ensure_debug_watch(record):
    if not record.get('debug_watch'):
        record['debug_watch'] = launch_job(f'watch_debug(debug={record["debug"]!r})',
            'cpu', 0, cpus=1, mem=8, dependency=f'afterany:{record["debug"]}',
            extra_env=ENV, time_limit='00:10:00')
        write_json(OUTPUT / 'pipeline.json', record)
    return record


def watch_debug(debug):
    """Repair a failed GPU gate without duplicating the queued production array."""
    record = json.loads((OUTPUT / 'pipeline.json').read_text())
    if str(record['debug']) != str(debug):
        return
    path = OUTPUT / 'verification.json'
    if path.exists() and json.loads(path.read_text()).get('passed'):
        return
    if record.get('debug_attempt', 0) >= 2:
        write_json(OUTPUT / 'attention_required.json', dict(stage='debug', job=debug))
        raise RuntimeError('DCLM-input GPU check failed after three attempts')
    states = subprocess.run(['squeue', '-r', '-h', '-j', str(record['sweep']), '-o', '%T'],
                            text=True, capture_output=True, check=True).stdout.splitlines()
    if not states or any(state.strip() != 'PENDING' for state in states):
        raise RuntimeError('Refusing to change the gate of an array that is no longer entirely pending')
    replacement = launch_job('debug_inputs()', QUEUE, GPUS, cpus=CPUS, mem=MEM,
        extra_env=ENV, **GPU_LAUNCH_OPTIONS, time_limit='00:15:00')
    subprocess.run(['scontrol', 'update', f'JobId={record["sweep"]}',
                    f'Dependency=afterok:{replacement}'], check=True)
    record.update(debug=replacement, debug_attempt=record.get('debug_attempt', 0)+1, debug_watch=None)
    write_json(OUTPUT / 'pipeline.json', record)
    return ensure_debug_watch(record)


def finalize(round_number=0, retry_round=0):
    required = json.loads((OUTPUT / 'required.json').read_text())
    missing = []
    for tokens, lr in required:
        path = OUTPUT / f'{student_id(tokens, lr, TARGET_SEED)}.json'
        row = json.loads(path.read_text()) if path.exists() else {}
        if not (row.get('complete') and ('test' in row or row.get('divergent'))):
            missing.append((tokens, lr))
    if missing:
        if retry_round >= 2:
            write_json(OUTPUT / 'attention_required.json', dict(stage='training', missing=missing))
            raise RuntimeError(f'DCLM-input cells still incomplete: {missing}')
        job = submit_cells(missing)
        followup = submit_finalizer(job, round_number, retry_round + 1)
        write_json(OUTPUT / f'retry_{round_number}_{retry_round}.json',
                   dict(job=job, finalize=followup, cells=missing))
        return
    from scripts.export_results import export
    from experiments.true_target.analyze import analyze
    analysis = analyze(**OPTIONS)
    export(METHOD)
    extra, boundaries = [], analysis['boundaries']
    for best in analysis['best']:
        horizon = best['predicted_tokens']
        if horizon not in boundaries:
            continue
        tried = [lr for tokens, lr in required if tokens == horizon]
        if round_number < 2:
            extra.append((horizon, best['lr']/3 if best['lr'] == min(tried) else best['lr']*1.5))
    if extra:
        write_json(OUTPUT / 'required.json', required + extra)
        job = submit_cells(extra)
        followup = submit_finalizer(job, round_number + 1)
        write_json(OUTPUT / f'lr_expansion_{round_number}.json', dict(job=job, finalize=followup, cells=extra))
        return
    write_json(OUTPUT / 'finalized.json', dict(complete=not boundaries, training_source='dclm',
               validation_distribution='true_target_samples', test_distribution='true_target_samples',
               metric='conditional_kl', interpolated=analysis['interpolated'], boundary_optima=boundaries,
               fits=analysis['fits'],
               figure=str(PLOTS / METHOD / 'scaling.png')))
    if boundaries:
        write_json(OUTPUT / 'attention_required.json', dict(stage='lr_coverage', horizons=boundaries))
        raise RuntimeError('DCLM-input LR optima remain on grid boundaries after two expansions')


def pipeline(submit=False):
    required = [(tokens, lr) for tokens in HORIZONS for lr in LEARNING_RATES]
    print(f'{METHOD}: 5 horizons x 5 LRs = {len(required)} cells; submit={submit}', flush=True)
    print('Inputs: exact original DCLM, cycled beyond 614.4M tokens. Tune/test: unchanged teacher samples.')
    for call in calls_for(required):
        print(call)
    if not submit:
        return
    if (OUTPUT / 'pipeline.json').exists():
        print('Pipeline already submitted; preserving existing jobs', flush=True)
        return ensure_debug_watch(json.loads((OUTPUT / 'pipeline.json').read_text()))
    if shutil.disk_usage(SCRATCH).free < 5 * 1024**3:
        raise RuntimeError('At least 5 GiB is required for the sweep checkpoints')
    manifest = frozen_manifest()
    from experiments.true_target.training_data import student_training_data
    _, inputs = student_training_data(max(HORIZONS)//PAYLOAD, 'dclm', manifest)
    assert digest(DATA / 'dclm_train/tokens.bin') == inputs['sha256']
    for split in ('tune', 'test'):
        metadata = json.loads((DATA / f'samples_{split}/metadata.json').read_text())
        assert metadata['target_sha256'] == manifest['sha256']
    from experiments.true_target.initialization import audit_initialization
    assert audit_initialization()['target_sha256'] == manifest['sha256']
    for key in ('TMPDIR', 'TORCHINDUCTOR_CACHE_DIR', 'TRITON_CACHE_DIR', 'WANDB_DIR'):
        Path(ENV[key]).mkdir(parents=True, exist_ok=True)
    write_json(OUTPUT / 'required.json', required)
    debug = launch_job('debug_inputs()', QUEUE, GPUS, cpus=CPUS, mem=MEM,
                       extra_env=ENV, **GPU_LAUNCH_OPTIONS, time_limit='00:15:00')
    sweep = submit_cells(required, dependency=f'afterok:{debug}')
    finalizer = submit_finalizer(sweep)
    record = dict(method=METHOD, debug=debug, sweep=sweep, finalize=finalizer, required=required,
                  training_source='dclm', training_data=inputs, training_objective='teacher_cross_entropy',
                  student_seed=TARGET_SEED, batch_size=BATCH, learning_rates=LEARNING_RATES,
                  validation_distribution='true_target_samples', test_distribution='true_target_samples',
                  target_sha256=manifest['sha256'])
    write_json(OUTPUT / 'pipeline.json', record)
    return ensure_debug_watch(record)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--submit', action='store_true')
    args = parser.parse_args()
    pipeline(args.submit)
