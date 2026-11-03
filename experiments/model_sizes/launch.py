"""Six student sizes x five horizons x five LRs; one fixed d8 teacher corpus."""
import argparse
from contextlib import contextmanager
import fcntl
import json
import math
from pathlib import Path
import subprocess
import time

from experiments.true_target.spec import (
    BATCH, CONTEXT, DATA, FROZEN, HORIZONS, LEARNING_RATES, PAYLOAD, RESULTS,
    STUDENT_SEED, frozen_manifest, write_json,
)
from experiments.true_target.launch import ENV, GPUS, CPUS, MEM
from experiments.true_target.launch_whitened_mse import gpu_options as inherited_gpu_options
from experiments.model_sizes.spec import (
    MODELS, OUTPUT, architecture_for, finished, method_for, parameter_count, result_row,
)
from slurm_launch import launch_job, launch_job_array, queue_info, QUEUE_PARTITIONS, update_array_policy

QUEUE = 'jag_sc_loprio'
MAX_CONCURRENT = None
GPU_ENV = dict(ENV, ICD_SLURM_PARTITIONS=QUEUE_PARTITIONS[QUEUE])
TIME_LIMIT = '72:00:00'


def gpu_options():
    nodes = set(filter(None, inherited_gpu_options().get('exclude', '').split(',')))
    path = OUTPUT / 'node_exclusions.json'
    if path.exists():
        nodes.update(json.loads(path.read_text())['nodes'])
    return dict(exclude=','.join(sorted(nodes))) if nodes else {}


def prepare_resources():
    """Keep the unchanged 1024-sequence microbatch on suitable GPU memory.

    Stanford advertises per-GPU memory as node features (11G, 24G, ...).
    Other clusters should configure equivalent resource exclusions themselves.
    Blackwell is incompatible with this repository's pinned PyTorch 2.6 build.
    """
    import re
    raw = subprocess.check_output(['sinfo', '-N', '-p', queue_info(QUEUE)[1],
                                   '-h', '-o', '%N|%f'], text=True)
    nodes, evidence = set(), {}
    for line in raw.splitlines():
        node, features = line.split('|', 1)
        memory = [int(v[:-1]) for v in features.split(',') if re.fullmatch(r'\d+G', v)]
        if (memory and min(memory) < 24) or 'blackwell' in features.split(','):
            nodes.add(node)
            evidence[node] = features
    write_json(OUTPUT / 'node_exclusions.json', dict(nodes=sorted(nodes),
        node_features=evidence, minimum_gpu_memory_gb=24,
        reason='d12 exceeded 12GB at the baseline microbatch; pinned torch lacks Blackwell kernels'))
    return gpu_options()


@contextmanager
def plot_lock():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / 'plot.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def train_student(model, tokens, lr, debug=False):
    from experiments.true_target.train import train_model
    if model not in MODELS:
        raise ValueError(model)
    return train_model('student', tokens=tokens, lr=lr, debug=debug, student_model=model)


def debug():
    """Train all six actual architectures and check native/HF inference on a GPU."""
    import gc
    import torch
    from transformers import AutoModelForCausalLM
    from experiments.true_target.data import TokenRows
    from experiments.true_target.native import load_decoder
    before = frozen_manifest()
    ids = torch.as_tensor(TokenRows(DATA / 'samples_tune', 8)[:]['input_ids'],
                          device='cuda', dtype=torch.long)[:, :-1]
    verification = {}
    for model in MODELS:
        result = train_student(model, HORIZONS[0], .003, debug=True)
        assert result['outcome']['completed_steps'] == result['outcome']['total_steps'] == 8
        assert result['predicted_tokens'] == 8*BATCH*PAYLOAD
        assert result['training_objective'] == 'sample_nll' and result['model_seed'] == STUDENT_SEED
        assert result['batch_size'] == BATCH and result['num_micro_batches'] == 4
        assert result['training_data']['repeated_sequences'] == 0
        assert math.isfinite(result['final_validation_nll'])
        expected = architecture_for(before['architecture'], model)
        assert result['student_architecture'] == expected
        assert result['student_parameter_count'] == parameter_count(expected)
        native = load_decoder(result['model_path'])
        reference = AutoModelForCausalLM.from_pretrained(result['model_path'], local_files_only=True,
                    torch_dtype=torch.float32, attn_implementation='sdpa').eval().cuda()
        with torch.inference_mode():
            actual, _ = native(ids)
            wanted = reference(ids).logits
            torch.testing.assert_close(actual, wanted, rtol=2e-4, atol=2e-4)
        verification[model] = dict(passed=True, parameters=parameter_count(expected),
            completed_updates=8, tune_nll=result['final_validation_nll'],
            native_hf_max_error=float((actual-wanted).abs().max()), gpu=torch.cuda.get_device_name())
        del native, reference, actual, wanted
        gc.collect()
        torch.cuda.empty_cache()
    assert frozen_manifest()['sha256'] == before['sha256']
    record = dict(passed=True, models=verification, target_sha256=before['sha256'],
                  batch_size=BATCH, student_seed=STUDENT_SEED, training_objective='sample_nll')
    write_json(OUTPUT / 'verification.json', record)
    print('MODEL_SIZES_GPU_PASS='+json.dumps(record), flush=True)
    return record


def required_cells():
    return [(model, tokens, lr) for model in MODELS for tokens, lr in json.loads(
        (RESULTS / method_for(model) / 'required.json').read_text())]


def calls_for(cells):
    teacher = json.loads((FROZEN / 'manifest.json').read_text())['architecture']
    sizes = {m: parameter_count(architecture_for(teacher, m)) for m in MODELS}
    return [f'train_student(model={m!r}, tokens={t}, lr={lr!r})'
            for m, t, lr in sorted(cells, key=lambda c: (-c[1]*sizes[c[0]], c[0], c[2]))]


def submit_cells(cells, dependency=None):
    calls = calls_for(cells)
    print(f'Model-size sweep: {len(calls)} cells, uncapped, longest estimated work first', flush=True)
    return launch_job_array(calls, QUEUE, GPUS, cpus=CPUS, mem=MEM,
        max_concurrent=MAX_CONCURRENT, dependency=dependency, extra_env=GPU_ENV,
        **gpu_options(), time_limit=TIME_LIMIT)


def submit_finalizer(job, round_number=0, retry_round=0):
    return launch_job(f'finalize(round_number={round_number}, retry_round={retry_round})',
        'cpu', 0, cpus=4, mem=32, dependency=f'afterany:{job}', extra_env=GPU_ENV, time_limit='01:00:00')


def watch_debug(debug_job):
    with plot_lock():
        return _watch_debug(debug_job)


def _watch_debug(debug_job):
    path = OUTPUT / 'pipeline.json'
    record = json.loads(path.read_text())
    passed = OUTPUT / 'verification.json'
    if str(record['debug']) != str(debug_job) or (passed.exists() and json.loads(passed.read_text()).get('passed')):
        return
    if record.get('debug_attempt', 0) >= 2:
        write_json(OUTPUT / 'attention_required.json', dict(stage='debug', job=debug_job,
            reason='All-size GPU check failed three times'))
        raise RuntimeError('Repeated model-size GPU gate failure')
    queued = subprocess.run(['squeue', '-j', str(record['sweep']), '-r', '-h', '-o', '%T'],
                            check=True, text=True, capture_output=True).stdout.splitlines()
    if not queued or any(state.strip() != 'PENDING' for state in queued):
        raise RuntimeError('Cannot replace the GPU gate after any sweep task has started')
    replacement = launch_job('debug()', QUEUE, GPUS, cpus=CPUS, mem=MEM,
        extra_env=GPU_ENV, **gpu_options(), time_limit='01:00:00')
    subprocess.run(['scontrol', 'update', f'JobId={record["sweep"]}',
                    f'Dependency=afterok:{replacement}'], check=True)
    record.update(debug=replacement, debug_attempt=record.get('debug_attempt', 0)+1)
    record['debug_watch'] = launch_job(f'watch_debug(debug_job={replacement!r})', 'cpu', 0,
        cpus=1, mem=8, dependency=f'afterany:{replacement}', extra_env=GPU_ENV, time_limit='00:10:00')
    write_json(path, record)


def finalize(round_number=0, retry_round=0):
    from experiments.model_sizes.analyze import analyze
    with plot_lock():
        cells = required_cells()
        missing = [c for c in cells if not finished(result_row(*c))]
        if missing:
            if retry_round >= 2:
                write_json(OUTPUT / 'attention_required.json', dict(stage='training', missing=missing))
                raise RuntimeError('Model-size cells remain incomplete after three attempts')
            job = submit_cells(missing)
            finalizer = submit_finalizer(job, round_number, retry_round+1)
            write_json(OUTPUT / f'retry_{round_number}_{retry_round}.json',
                       dict(cells=missing, job=job, finalize=finalizer))
            return
        analyses = analyze()
        extra = []
        if round_number < 2:
            for model, analysis in analyses.items():
                for best in analysis['best']:
                    tokens = best['predicted_tokens']
                    if tokens not in analysis['boundaries']:
                        continue
                    tried = [rate for m, t, rate in cells if m == model and t == tokens]
                    rate = best['lr']/3 if best['lr'] == min(tried) else best['lr']*1.5
                    extra.append((model, tokens, rate))
        if extra:
            for model in MODELS:
                path = RESULTS / method_for(model) / 'required.json'
                required = json.loads(path.read_text())
                required += [[t, lr] for m, t, lr in extra if m == model]
                write_json(path, required)
            job = submit_cells(extra)
            finalizer = submit_finalizer(job, round_number+1)
            write_json(OUTPUT / f'lr_expansion_{round_number}.json',
                       dict(cells=extra, job=job, finalize=finalizer))
            return
        boundaries = {m:a['boundaries'] for m,a in analyses.items() if a['boundaries']}
        write_json(OUTPUT / 'finalized.json', dict(complete=not boundaries,
            completed_cells=len(cells), boundary_optima=boundaries, analyses=analyses))
        if boundaries:
            write_json(OUTPUT / 'attention_required.json', dict(stage='lr_coverage', horizons=boundaries))
            raise RuntimeError('Some model-size LR optima remain unbracketed after two expansions')


def monitor():
    from experiments.model_sizes.analyze import analyze
    previous = None
    deadline = time.monotonic()+6*24*3600
    while time.monotonic() < deadline:
        counts = {m:dict(complete=0, divergent=0, required=0) for m in MODELS}
        for model, tokens, lr in required_cells():
            counts[model]['required'] += 1
            row = result_row(model, tokens, lr)
            if finished(row):
                counts[model]['complete'] += 1
                counts[model]['divergent'] += bool(row.get('divergent'))
        if counts != previous:
            write_json(OUTPUT / 'progress.json', counts)
            print('MODEL_SIZES_PROGRESS='+json.dumps(counts), flush=True)
            if any(c['complete'] > c['divergent'] for c in counts.values()):
                with plot_lock():
                    analyze(allow_partial=True)
            previous = counts
        for marker in ('attention_required.json', 'finalized.json'):
            if (OUTPUT / marker).exists():
                print(marker+'='+(OUTPUT / marker).read_text(), flush=True)
                return
        time.sleep(60)
    job = launch_job('monitor()', 'cpu', 0, cpus=2, mem=8, extra_env=GPU_ENV, time_limit='168:00:00')
    write_json(OUTPUT / 'monitor_continuation.json', dict(job=job))


def pipeline(submit=False):
    cells = [(m,t,lr) for m in MODELS for t in HORIZONS for lr in LEARNING_RATES]
    teacher = frozen_manifest()
    print(f'{len(MODELS)} sizes x {len(HORIZONS)} horizons x {len(LEARNING_RATES)} LRs = {len(cells)} cells; submit={submit}')
    print(f'Frozen d8 teacher; sample NLL, AdamW, batch {BATCH}, student seed {STUDENT_SEED}; uncapped {QUEUE}')
    for model in MODELS:
        cfg = architecture_for(teacher['architecture'], model)
        print(f'{model}: {parameter_count(cfg):,} parameters, width {cfg["hidden_size"]}, layers {cfg["num_hidden_layers"]}')
    for call in calls_for(cells):
        print(call)
    if not submit:
        return
    if (OUTPUT / 'pipeline.json').exists():
        print('Model-size pipeline already submitted; preserving jobs', flush=True)
        return json.loads((OUTPUT / 'pipeline.json').read_text())
    if teacher.get('target_kind', 'trained') != 'trained':
        raise ValueError('This sweep uses the original trained d8 target, not the random-target control')
    prepare_resources()
    data_hashes = {}
    for split in ('train', 'tune', 'test'):
        folder = DATA / f'samples_{split}'
        metadata = json.loads((folder / 'metadata.json').read_text())
        assert metadata['target_sha256'] == teacher['sha256']
        assert metadata['context_length'] == CONTEXT
        assert (folder/'tokens.bin').stat().st_size == metadata['num_sequences']*CONTEXT*2
        data_hashes[split] = metadata['sha256']
    for key in ('TMPDIR','TORCHINDUCTOR_CACHE_DIR','TRITON_CACHE_DIR','WANDB_DIR'):
        Path(GPU_ENV[key]).mkdir(parents=True, exist_ok=True)
    for model in MODELS:
        write_json(RESULTS / method_for(model) / 'required.json', [[t,lr] for m,t,lr in cells if m == model])
    gate = launch_job('debug()', QUEUE, GPUS, cpus=CPUS, mem=MEM,
        extra_env=GPU_ENV, **gpu_options(), time_limit='01:00:00')
    sweep = submit_cells(cells, dependency=f'afterok:{gate}')
    finalizer = submit_finalizer(sweep)
    record = dict(debug=gate, sweep=sweep, finalize=finalizer, models=list(MODELS), required_cells=len(cells),
        target_sha256=teacher['sha256'], data_sha256=data_hashes, batch_size=BATCH,
        student_seed=STUDENT_SEED, objective='sample_nll', optimizer='adamw', max_concurrent=None,
        horizons=HORIZONS, learning_rates=LEARNING_RATES,
        architectures={m:architecture_for(teacher['architecture'],m) for m in MODELS},
        parameter_counts={m:parameter_count(architecture_for(teacher['architecture'],m)) for m in MODELS},
        gpu_partitions=queue_info(QUEUE)[1], time_limit=TIME_LIMIT)
    write_json(OUTPUT / 'pipeline.json', record)
    record['debug_watch'] = launch_job(f'watch_debug(debug_job={gate!r})', 'cpu', 0,
        cpus=1, mem=8, dependency=f'afterany:{gate}', extra_env=GPU_ENV, time_limit='00:10:00')
    record['monitor'] = launch_job('monitor()', 'cpu', 0, cpus=2, mem=8,
        extra_env=GPU_ENV, time_limit='168:00:00')
    write_json(OUTPUT / 'pipeline.json', record)
    return record


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--submit', action='store_true')
    parser.add_argument('--debug', action='store_true')
    parser.add_argument('--analyze', action='store_true')
    args = parser.parse_args()
    if args.debug:
        debug()
    elif args.analyze:
        from experiments.model_sizes.analyze import analyze
        analyze(allow_partial=True)
    else:
        pipeline(args.submit)
