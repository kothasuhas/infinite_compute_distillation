"""Default AdamW sample-training sweep against a frozen, untrained d8 target.

The CLI creates an isolated child work directory before loading any experiment
paths. Sampling, training, test KL, LR interpolation, and finalization reuse the
original baseline implementation.
"""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from settings import WORKDIR
from experiments.true_target.spec import (
    BATCH, CONTEXT, DATA, FROZEN, HORIZONS, LEARNING_RATES, PAYLOAD,
    RESULTS, ROOT, SAMPLE_SEEDS, STUDENT_SEED, TARGET_SEED, TUNE_ROWS, TEST_ROWS,
    write_json, student_id,
)
from experiments.true_target.launch import CPUS, MEM, ENV, GPUS, MAX_CONCURRENT
from experiments.true_target.queue_policy import QUEUE, GPU_LAUNCH_OPTIONS
from experiments.random_target.target import freeze_random_target, verify_target
from slurm_launch import launch_job, launch_job_array, queue_info

METHOD = 'adamw_random_target'
SCOPE_ENV = 'ICD_RANDOM_TARGET_WORKER'
JOB_ENV = dict(ENV, ICD_RANDOM_TARGET_WORKER='1')


def sample_random_target():
    verify_target(FROZEN)
    from experiments.true_target.sample import sample_all
    sample_all()
    verify_target(FROZEN)


def debug_student():
    import gc
    import math
    import torch
    from configs import all_configs
    from distribution import LMDistribution
    from experiments.true_target.data import TokenRows
    from experiments.true_target.native import Decoder, load_decoder
    from experiments.true_target.train import train_model

    target = verify_target(FROZEN)
    assert target['model_seed'] == TARGET_SEED != STUDENT_SEED
    all_configs['d8'] = type(all_configs['d8']).from_dict(target['architecture'])
    initial = LMDistribution('d8', qk_norm=False)
    initial.distribution_init(device='cpu', seed=STUDENT_SEED, precision='mp', init_style='std')
    teacher = load_decoder(FROZEN)
    student = Decoder(target['architecture'])
    student.load_state_dict(initial.model.state_dict(), strict=True)
    student.requires_grad_(False).eval().cuda()
    assert any(not torch.equal(value.cpu(), initial.model.state_dict()[name])
               for name, value in teacher.state_dict().items())
    rows = TokenRows(DATA / 'samples_tune', 512)
    ids = torch.as_tensor(rows[:]['input_ids'], device='cuda', dtype=torch.long)
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        p_logits, _ = teacher(ids[:, :-1])
        q_logits, _ = student(ids[:, :-1])
    log_p, log_q = p_logits.float().log_softmax(-1), q_logits.float().log_softmax(-1)
    initial_kl = float((log_p.exp() * (log_p-log_q)).sum(-1).mean())
    assert math.isfinite(initial_kl) and initial_kl > 1e-5
    del teacher, student, initial, p_logits, q_logits, log_p, log_q, ids
    gc.collect()
    torch.cuda.empty_cache()
    result = train_model('student', tokens=HORIZONS[0], lr=.003, debug=True)
    assert result['outcome']['completed_steps'] == result['outcome']['total_steps'] == 8
    assert result['model_seed'] == STUDENT_SEED and result['target_kind'] == 'random'
    assert result['training_objective'] == 'sample_nll'
    assert result['batch_size'] == BATCH and result['num_micro_batches'] == 4
    assert result['predicted_tokens'] == 8 * BATCH * PAYLOAD
    assert result['validation_distribution'] == 'true_target_samples'
    assert math.isfinite(result['final_validation_nll'])
    assert verify_target(FROZEN)['sha256'] == target['sha256']
    verification = dict(passed=True, target_kind='random', target_training_updates=0,
        target_sha256=target['sha256'], target_seed=TARGET_SEED, student_seed=STUDENT_SEED,
        initial_student_conditional_kl=initial_kl, completed_updates=8,
        batch_size=BATCH, num_micro_batches=4, training_objective='sample_nll',
        final_target_sample_validation_nll=result['final_validation_nll'])
    write_json(RESULTS / 'random_target_verification.json', verification)
    print('RANDOM_TARGET_DEBUG_PASS='+json.dumps(verification), flush=True)
    return verification


def train_student(tokens, lr):
    verify_target(FROZEN)
    from experiments.true_target.train import train_model
    return train_model('student', tokens=tokens, lr=lr)


def finalize(round_number=0, retry_round=0):
    verify_target(FROZEN)
    from experiments.true_target.launch import finalize as baseline_finalize
    return baseline_finalize(round_number, retry_round)


def stage_ready(stage):
    target = verify_target(FROZEN)
    if stage == 'samples':
        for split, count in [('train', max(HORIZONS)//PAYLOAD), ('tune', TUNE_ROWS), ('test', TEST_ROWS)]:
            path = DATA / f'samples_{split}'
            if not (path / 'metadata.json').exists():
                return False
            metadata = json.loads((path / 'metadata.json').read_text())
            if (metadata['target_sha256'] != target['sha256'] or metadata['num_sequences'] != count
                    or (path / 'tokens.bin').stat().st_size != count * CONTEXT * 2):
                return False
        return True
    path = RESULTS / 'random_target_verification.json'
    if not path.exists():
        return False
    record = json.loads(path.read_text())
    return record.get('passed') and record.get('target_sha256') == target['sha256']


def submit_stage(stage):
    call = 'sample_random_target()' if stage == 'samples' else 'debug_student()'
    return launch_job(call, QUEUE, GPUS, cpus=CPUS, mem=MEM,
        extra_env=JOB_ENV, **GPU_LAUNCH_OPTIONS,
        time_limit='12:00:00' if stage == 'samples' else '00:15:00')


def submit_watch(stage, job):
    return launch_job(f'watch_stage(stage={stage!r}, job={job!r})', 'cpu', 0,
        cpus=1, mem=8, dependency=f'afterany:{job}', extra_env=JOB_ENV, time_limit='00:10:00')


def watch_stage(stage, job):
    path = RESULTS / 'random_target_pipeline.json'
    record = json.loads(path.read_text())
    if str(record[stage]) != str(job) or stage_ready(stage):
        return
    attempt = record.get(stage+'_attempt', 0)
    if attempt >= 2:
        write_json(RESULTS / 'attention_required.json', dict(stage=stage, job=job,
            reason='Random-target upstream stage failed after three attempts'))
        raise RuntimeError(f'Repeated random-target {stage} failure')
    downstream = record['debug' if stage == 'samples' else 'sweep']
    states = subprocess.run(['squeue', '-r', '-h', '-j', str(downstream), '-o', '%T'],
        text=True, capture_output=True, check=True).stdout.splitlines()
    if not states or any(state.strip() != 'PENDING' for state in states):
        raise RuntimeError('Refusing to change a dependency after downstream work has started')
    replacement = submit_stage(stage)
    subprocess.run(['scontrol', 'update', f'JobId={downstream}', f'Dependency=afterok:{replacement}'], check=True)
    record[stage], record[stage+'_attempt'] = replacement, attempt+1
    write_json(path, record)
    record[stage+'_watch'] = submit_watch(stage, replacement)
    write_json(path, record)


def pipeline(submit=False, prepare_only=False):
    if os.environ.get(SCOPE_ENV) != '1':
        child = WORKDIR / 'random_target_seed42_v1'
        print('Isolated random-target work directory:', child, flush=True)
        command = [sys.executable, '-m', 'experiments.random_target.launch']
        if submit:
            command.append('--submit')
        if prepare_only:
            command.append('--prepare-only')
        return subprocess.run(command, env={**os.environ, 'ICD_WORKDIR':str(child), SCOPE_ENV:'1'}, check=True)
    cells = [(tokens, lr) for tokens in reversed(HORIZONS) for lr in LEARNING_RATES]
    calls = [f'train_student(tokens={tokens}, lr={lr!r})' for tokens, lr in cells]
    print(f'Random target seed {TARGET_SEED}; default AdamW student seed {STUDENT_SEED}, batch {BATCH}')
    print(f'5 horizons x 5 LRs = {len(cells)} cells, longest horizons first; submit={submit}')
    for call in calls:
        print(call)
    if not submit and not prepare_only:
        return
    manifest = freeze_random_target(FROZEN)
    write_json(ROOT / 'assets/random_target_manifest.json', manifest)
    if prepare_only:
        print('Frozen zero-update random target:', FROZEN, flush=True)
        return manifest
    path = RESULTS / 'random_target_pipeline.json'
    if path.exists():
        print('Random-target pipeline already submitted; preserving its jobs', flush=True)
        return json.loads(path.read_text())
    for key in ('TMPDIR', 'TORCHINDUCTOR_CACHE_DIR', 'TRITON_CACHE_DIR', 'WANDB_DIR'):
        Path(JOB_ENV[key]).mkdir(parents=True, exist_ok=True)
    write_json(RESULTS / 'required.json', cells)
    samples = submit_stage('samples')
    debug = launch_job('debug_student()', QUEUE, GPUS, cpus=CPUS, mem=MEM,
        dependency=f'afterok:{samples}', extra_env=JOB_ENV, **GPU_LAUNCH_OPTIONS, time_limit='00:15:00')
    sweep = launch_job_array(calls, QUEUE, GPUS, cpus=CPUS, mem=MEM, max_concurrent=MAX_CONCURRENT,
        dependency=f'afterok:{debug}', extra_env=JOB_ENV, **GPU_LAUNCH_OPTIONS, time_limit='12:00:00')
    finalizer = launch_job('finalize()', 'cpu', 0, cpus=4, mem=32,
        dependency=f'afterany:{sweep}', extra_env=JOB_ENV, time_limit='01:00:00')
    record = dict(method=METHOD, samples=samples, debug=debug, sweep=sweep, finalize=finalizer,
        target_kind='random', target_sha256=manifest['sha256'], target_training_updates=0,
        target_seed=TARGET_SEED, student_seed=STUDENT_SEED, batch_size=BATCH,
        training_objective='sample_nll', learning_rates=LEARNING_RATES, required=cells,
        generated_train_tokens=max(HORIZONS), sample_seeds=SAMPLE_SEEDS)
    write_json(path, record)
    for stage, job in [('samples', samples), ('debug', debug)]:
        record[stage+'_watch'] = submit_watch(stage, job)
        write_json(path, record)
    return record


def fill_largest_horizon(submit=False, lr=None):
    """Add a longest-horizon LR point, defaulting to the sweep's smallest LR."""
    if lr is not None and (not math.isfinite(lr) or lr <= 0):
        raise ValueError('Learning rate must be finite and positive')
    if os.environ.get(SCOPE_ENV) != '1':
        child = WORKDIR / 'random_target_seed42_v1'
        command = [sys.executable, '-m', 'experiments.random_target.launch']
        command += ['--fill-smallest-largest'] if lr is None else ['--largest-horizon-lr', repr(lr)]
        if submit:
            command.append('--submit')
        return subprocess.run(command, env={**os.environ, 'ICD_WORKDIR': str(child), SCOPE_ENV: '1'}, check=True)
    required_path = RESULTS / 'required.json'
    required = json.loads(required_path.read_text())
    suffix = 'smallest_largest' if lr is None else f'largest_lr_{lr:.12g}'
    tokens, lr = max(HORIZONS), min(rate for _, rate in required) if lr is None else lr
    result_path = RESULTS / f'{student_id(tokens, lr)}.json'
    row = json.loads(result_path.read_text()) if result_path.exists() else {}
    finished = row.get('complete') and 'test' in row and not row.get('divergent')
    call = f"train_model(kind='student', tokens={tokens}, lr={lr!r})"
    print(json.dumps(dict(method=METHOD, tokens=tokens, lr=lr, finished=bool(finished), submit=submit)), flush=True)
    if not submit:
        print(f'train_student(tokens={tokens}, lr={lr!r})', flush=True)
        return
    manifest = verify_target(FROZEN)
    if not stage_ready('samples') or not stage_ready('debug'):
        raise RuntimeError('The original random-target corpus and GPU verification must be ready')
    record_path = RESULTS / f'fill_{suffix}.json'
    if record_path.exists() and not finished:
        print('The missing-cell follow-up is already submitted; preserving its jobs', flush=True)
        return json.loads(record_path.read_text())
    expansion_path = RESULTS / f'lr_expansion_user_{suffix}.json'
    write_json(expansion_path, dict(calls=[call], requested_cell=[tokens, lr], reason='Requested largest-horizon LR point'))
    if [tokens, lr] not in required:
        required.append([tokens, lr])
        write_json(required_path, sorted(required))
    if not finished:
        # Keep follow-up retries in the user's expanded pool, including known
        # failed-node exclusions, without changing the random-target workdir.
        from settings import SLURM_EXCLUDE
        policy = WORKDIR.parent / 'cache/true_target/whitened_mse_pipeline/node_exclusions.json'
        extra = json.loads(policy.read_text())['nodes'] if policy.exists() else []
        exclude = ','.join(filter(None, [SLURM_EXCLUDE, ','.join(extra)]))
        followup_env = dict(JOB_ENV, ICD_SLURM_PARTITIONS=queue_info('jag_sc_loprio')[1],
                            ICD_SLURM_EXCLUDE=exclude)
        for key in ('TMPDIR', 'TORCHINDUCTOR_CACHE_DIR', 'TRITON_CACHE_DIR', 'WANDB_DIR'):
            Path(followup_env[key]).mkdir(parents=True, exist_ok=True)
        # Share a pending finalizer with earlier requested cells. Otherwise an
        # earlier finalizer could mistake this queued point for a failed run.
        prior_records = [(path, json.loads(path.read_text())) for path in RESULTS.glob('fill_*.json')]
        queued = subprocess.run(['squeue', '-u', os.environ['USER'], '-r', '-h', '-o', '%i|%T'],
                                capture_output=True, text=True, check=True)
        states = dict(line.split('|', 1) for line in queued.stdout.splitlines())
        pending_finalizers = {record['finalize'] for _, record in prior_records
                              if states.get(record['finalize']) == 'PENDING'}
        if len(pending_finalizers) > 1:
            raise RuntimeError('Multiple pending follow-up finalizers need reconciliation before submission')
        job = launch_job(f'train_student(tokens={tokens}, lr={lr!r})', 'jag_sc_loprio', GPUS,
                         cpus=CPUS, mem=MEM, extra_env=followup_env, exclude=exclude,
                         use_default_exclusions=False, time_limit='24:00:00')
        write_json(expansion_path, dict(calls=[call], job=job, requested_cell=[tokens, lr]))
        dependencies = sorted({job} | {record['job'] for _, record in prior_records
                                      if record['job'] in states}, key=int)
        dependency = 'afterany:' + ':'.join(dependencies)
        if pending_finalizers:
            finalizer = pending_finalizers.pop()
            command = ['scontrol', 'update', f'JobId={finalizer}', f'Dependency={dependency}']
            subprocess.run(command, capture_output=True, text=True, check=True)
            print(f'Reusing finalizer {finalizer}; dependency={dependency}', flush=True)
            for path, previous in prior_records:
                if previous['finalize'] == finalizer:
                    write_json(path, dict(previous, finalizer_dependency=dependency))
        else:
            finalizer = launch_job('finalize()', 'cpu', 0, cpus=4, mem=32,
                                  dependency=dependency, extra_env=followup_env, time_limit='01:00:00')
        record = dict(job=job, finalize=finalizer, tokens=tokens, lr=lr,
                      finalizer_dependency=dependency,
                      target_sha256=manifest['sha256'], target_kind='random',
                      student_seed=STUDENT_SEED, batch_size=BATCH)
        write_json(record_path, record)
        pending_cells = []
        for count, rate in required:
            path = RESULTS / f'{student_id(count, rate)}.json'
            previous = json.loads(path.read_text()) if path.exists() else {}
            if not (previous.get('complete') and ('test' in previous or previous.get('divergent'))):
                pending_cells.append([count, rate])
        write_json(RESULTS / 'finalized.json', dict(complete=False, pending_cells=pending_cells,
                   reason='Requested largest-horizon LR points are pending', job=job, finalize=finalizer))
    from experiments.true_target.analyze import analyze
    from scripts.export_results import export
    analysis = analyze(require_complete=False)
    export(METHOD)
    print(f'Random-target plot rebuilt: {analysis["completed"]}/{len(required)} evaluated cells', flush=True)
    return analysis


def fill_smallest_largest(submit=False):
    return fill_largest_horizon(submit=submit)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--submit', action='store_true')
    parser.add_argument('--prepare-only', action='store_true')
    followup = parser.add_mutually_exclusive_group()
    followup.add_argument('--fill-smallest-largest', action='store_true')
    followup.add_argument('--largest-horizon-lr', type=float)
    args = parser.parse_args()
    if args.fill_smallest_largest:
        fill_smallest_largest(args.submit)
    elif args.largest_horizon_lr is not None:
        fill_largest_horizon(submit=args.submit, lr=args.largest_horizon_lr)
    else:
        pipeline(args.submit, args.prepare_only)
