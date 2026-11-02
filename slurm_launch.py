"""Persistent, inspectable Slurm scripts for callable-based experiment launchers."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import re
import shlex
import subprocess

import settings
from utils import extract_import_statement

QUEUE_PARTITIONS = {'jag': 'jag-standard', 'jag_sc_loprio': 'jag-standard,sc-loprio'}


def exclude_directive(extra_exclude=None, use_default_exclusions=True):
    exclusions = ','.join(filter(None, [settings.SLURM_EXCLUDE if use_default_exclusions else '', extra_exclude]))
    return f'#SBATCH --exclude={exclusions}' if exclusions else ''


def queue_info(queue):
    cpu = queue in {'cpu', 'john'}
    account = settings.SLURM_CPU_ACCOUNT if cpu else settings.SLURM_ACCOUNT
    partitions = settings.SLURM_CPU_PARTITION if cpu else settings.SLURM_PARTITIONS
    partitions = QUEUE_PARTITIONS.get(queue, partitions)
    if not account or not partitions:
        kind = 'CPU' if cpu else 'GPU'
        raise ValueError(f'{kind} Slurm configuration is missing. Set ICD_SLURM_ACCOUNT and '
                         'ICD_SLURM_PARTITIONS; CPU jobs also need ICD_SLURM_CPU_PARTITION. '
                         'See .env.example. Local training does not need Slurm.')
    return account, partitions


def render_script(calls, import_statement, queue, gpus, *, mem=None, cpus=2, dependency=None,
                  exclude=None, extra_env=None, use_default_exclusions=True,
                  time_limit='24:00:00', max_concurrent=None, array=False):
    if not calls:
        raise ValueError('At least one function call is required')
    if not re.fullmatch(r'\d+:[0-5]\d:[0-5]\d', time_limit):
        raise ValueError('time_limit must have HH:MM:SS format')
    if max_concurrent is not None and max_concurrent <= 0:
        raise ValueError('max_concurrent must be positive')
    account, partitions = queue_info(queue)
    for value in (account, partitions, dependency, exclude):
        if value and ('\n' in value or '\r' in value):
            raise ValueError('Newlines are not allowed in Slurm directives')
    for path in [settings.SCRIPT_DIR, settings.LOG_DIR, settings.RUNTIME_DIR]:
        path.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
    digest = hashlib.sha256(json.dumps(calls).encode()).hexdigest()[:10]
    source = settings.SCRIPT_DIR / f'{stamp}_{digest}.py'
    source.write_text('import os\n'+import_statement+'\nCALLS = '+repr(list(calls))+"\n"
                      "if __name__ == '__main__':\n"
                      "    index = int(os.environ.get('SLURM_ARRAY_TASK_ID', '0'))\n"
                      "    print('Running:', CALLS[index], flush=True)\n"
                      "    eval(CALLS[index], globals())\n")
    header = ['#!/bin/bash', '#SBATCH --nodes=1', '#SBATCH --ntasks=1',
              f'#SBATCH --account={account}', f'#SBATCH --partition={partitions}',
              f'#SBATCH --cpus-per-task={cpus}', f'#SBATCH --mem={mem or (32 if gpus else 16)}G',
              f'#SBATCH --time={time_limit}']
    if gpus:
        header.append(f'#SBATCH --gpus-per-task={gpus}')
    if array:
        limit = f'%{max_concurrent}' if max_concurrent else ''
        header.append(f'#SBATCH --array=0-{len(calls)-1}{limit}')
    log = settings.LOG_DIR / ('%A_%a.out' if array else '%j.out')
    header.append('#SBATCH --output='+shlex.quote(str(log)))
    if dependency:
        header.append(f'#SBATCH --dependency={dependency}')
    exclusions = ','.join(filter(None, [settings.SLURM_EXCLUDE if use_default_exclusions else '', exclude]))
    if exclusions:
        header.append(f'#SBATCH --exclude={exclusions}')
    env = dict(ICD_WORKDIR=str(settings.WORKDIR), UV_PROJECT_ENVIRONMENT=str(settings.UV_ENV),
               UV_CACHE_DIR=str(settings.UV_CACHE), PYTHONUNBUFFERED='1',
               HARD_DL_RUNTIME_DIR=str(settings.RUNTIME_DIR),
               ICD_SLURM_ACCOUNT=settings.SLURM_ACCOUNT, ICD_SLURM_PARTITIONS=settings.SLURM_PARTITIONS,
               ICD_SLURM_CPU_ACCOUNT=settings.SLURM_CPU_ACCOUNT,
               ICD_SLURM_CPU_PARTITION=settings.SLURM_CPU_PARTITION,
               ICD_SLURM_EXCLUDE=settings.SLURM_EXCLUDE,
               ICD_WANDB='1' if settings.WANDB_ENABLED else '0')
    env.update(extra_env or {})
    lines = header+['', 'set -euo pipefail']
    for key, value in env.items():
        if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', key):
            raise ValueError(f'Invalid environment variable: {key}')
        lines.append(f'export {key}={shlex.quote(str(value))}')
    lines += ['cd '+shlex.quote(str(settings.REPO)),
              'export PYTHONPATH='+shlex.quote(str(settings.REPO))+':"${PYTHONPATH:-}"',
              shlex.quote(settings.UV)+' run --frozen --extra train python '+shlex.quote(str(source))]
    return '\n'.join(lines)+'\n'


def submit_script(script):
    folder = settings.SCRIPT_DIR / 'slurm'
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
    path = folder / f'{stamp}_{hashlib.sha256(script.encode()).hexdigest()[:10]}.sbatch'
    path.write_text(script)
    print('Slurm script:', path, flush=True)
    result = subprocess.run(['sbatch', str(path)], capture_output=True, text=True, check=True)
    print(result.stdout.strip(), flush=True)
    match = re.search(r'Submitted batch job (\d+)', result.stdout)
    if not match:
        raise RuntimeError(f'Cannot read job ID from sbatch output: {result.stdout}')
    return match.group(1)


def launch_job(function_call, queue, gpus, mem=None, cpus=2, dependency=None, exclude=None,
               extra_env=None, use_default_exclusions=True, time_limit='24:00:00'):
    script = render_script([function_call], extract_import_statement(), queue, gpus,
                           mem=mem, cpus=cpus, dependency=dependency, exclude=exclude,
                           extra_env=extra_env, use_default_exclusions=use_default_exclusions,
                           time_limit=time_limit)
    return submit_script(script)


def launch_job_array(function_calls, queue, gpus, mem=None, cpus=2, max_concurrent=None,
                     dependency=None, exclude=None, extra_env=None,
                     use_default_exclusions=True, time_limit='24:00:00'):
    script = render_script(list(function_calls), extract_import_statement(), queue, gpus,
                           mem=mem, cpus=cpus, dependency=dependency, exclude=exclude,
                           extra_env=extra_env, use_default_exclusions=use_default_exclusions,
                           time_limit=time_limit, max_concurrent=max_concurrent, array=True)
    return submit_script(script)


def update_array_policy(job_id, queue, *, max_concurrent=None, exclude=None, submit=False, audit_path=None):
    """Broaden pending GPU cells and change an array throttle, preserving running cells."""
    if not re.fullmatch(r'\d+', str(job_id)):
        raise ValueError('Expected a Slurm array ID')
    if max_concurrent is not None and max_concurrent <= 0:
        raise ValueError('Use None for no array concurrency limit')
    account, partitions = queue_info(queue)

    def details(task):
        output = subprocess.check_output(['scontrol', 'show', 'job', '-o', str(task)], text=True)
        return dict(re.findall(r'(?:^|\s)(\w+)=([^\s]+)', output))

    queued = subprocess.run(['squeue', '-r', '-h', '-j', str(job_id), '-o', '%i|%T'],
                            capture_output=True, text=True)
    if not queued.stdout.strip():
        return dict(array=str(job_id), active=False, changes=[])
    queued.check_returncode()
    pending = [line.split('|')[0] for line in queued.stdout.splitlines()
               if line.split('|')[1] == 'PENDING']
    changes = []
    for task in pending:
        before = details(task)
        if (before.get('ArrayJobId') != str(job_id)
                or not before.get('UserId', '').startswith(settings.USER+'(')
                or 'gres/gpu=' not in before.get('ReqTRES', '')):
            raise RuntimeError(f'Refusing to update unrecognized GPU array cell {task}')
        command = ['scontrol', 'update', f'JobId={task}',
                   f'Account={account}', f'Partition={partitions}']
        if exclude:
            existing = before.get('ExcNodeList', '')
            existing = '' if existing == '(null)' else existing
            exclusions = ','.join(dict.fromkeys(filter(None, (existing+','+exclude).split(','))))
            command.append(f'ExcNodeList={exclusions}')
        changes.append(dict(task=task, before=before, command=command))
    throttle = ['scontrol', 'update', f'JobId={job_id}',
                f'ArrayTaskThrottle={max_concurrent or 0}']
    receipt = dict(array=str(job_id), active=True, queue=queue, account=account,
                   partitions=partitions, max_concurrent=max_concurrent, exclude=exclude,
                   changes=changes, throttle_command=throttle, submitted=submit)

    def save():
        if audit_path is not None:
            Path(audit_path).parent.mkdir(parents=True, exist_ok=True)
            Path(audit_path).write_text(json.dumps(receipt, indent=2, sort_keys=True)+'\n')

    save()
    print(f'Array {job_id}: {len(changes)} pending cells -> {partitions}; '
          f'concurrency={max_concurrent or "unlimited"}; submit={submit}', flush=True)
    if not submit:
        return receipt
    # Keep the old throttle until pending cells have their expanded eligibility.
    for change in changes:
        current = details(change['task'])
        if current['JobState'] != 'PENDING':
            change['skipped_state'] = current['JobState']
            continue
        if (current.get('Account') == account
                and set(current.get('Partition', '').split(',')) == set(partitions.split(','))
                and (not exclude or set(exclude.split(',')) <= set(current.get('ExcNodeList', '').split(',')))):
            change['unchanged'] = True
            continue
        result = subprocess.run(change['command'], capture_output=True, text=True)
        if result.returncode:
            after = details(change['task'])
            if after['JobState'] == 'PENDING':
                receipt['error'] = result.stderr
                save()
                result.check_returncode()
            change['skipped_state'] = after['JobState']
        else:
            change['applied'] = True
    save()
    result = subprocess.run(throttle, capture_output=True, text=True)
    if result.returncode:
        # Slurm can apply this to all live tasks yet return nonzero because
        # other tasks in the array have already completed. Verify live state.
        state = subprocess.check_output(['scontrol', 'show', 'job', '-o', str(job_id)], text=True)
        caps = [int(n) for n in re.findall(r'ArrayTaskThrottle=(\d+)', state)]
        task_ids = re.findall(r'ArrayTaskId=([^\s]+)', state)
        verified_unlimited = (max_concurrent is None and not any(caps)
                              and not any('%' in value for value in task_ids))
        if not verified_unlimited:
            receipt['error'] = result.stderr
            save()
            result.check_returncode()
        receipt['throttle_response'] = result.stderr
        receipt['verified_unlimited'] = True
    receipt['throttle_applied'] = True
    save()
    return receipt
