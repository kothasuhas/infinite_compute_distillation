import json
import os
import random
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch


CHECKPOINT_VERSION = 1


def _to_cpu_snapshot(obj):
    if torch.is_tensor(obj):
        return obj.detach().cpu().clone()
    if isinstance(obj, dict):
        return {key: _to_cpu_snapshot(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [_to_cpu_snapshot(value) for value in obj]
    if isinstance(obj, tuple):
        return tuple(_to_cpu_snapshot(value) for value in obj)
    return obj


def capture_rng_state():
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state):
    if not state:
        return
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch" in state:
        torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        cuda_states = state["cuda"]
        for device_idx, device_state in enumerate(cuda_states[: torch.cuda.device_count()]):
            torch.cuda.set_rng_state(device_state, device=device_idx)


def _atomic_torch_save(payload, tmp_path, final_path):
    torch.save(payload, tmp_path)
    os.replace(tmp_path, final_path)


def _atomic_json_write(payload, tmp_path, final_path):
    with open(tmp_path, "w") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.write("\n")
    os.replace(tmp_path, final_path)


class AsyncCheckpointManager:
    def __init__(self, run_dir, enabled=True):
        self.run_dir = Path(run_dir)
        self.enabled = enabled
        self.latest_path = self.run_dir / "latest.pt"
        self.run_state_path = self.run_dir / "run_state.json"
        self._executor = ThreadPoolExecutor(max_workers=1) if enabled else None
        self._pending_future = None

    def close(self):
        self.wait()
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None

    def wait(self):
        if self._pending_future is not None:
            self._pending_future.result()
            self._pending_future = None

    def has_pending_write(self):
        if self._pending_future is None:
            return False
        if self._pending_future.done():
            self.wait()
            return False
        return True

    def cleanup_stale_temp_files(self):
        if not self.run_dir.exists():
            return
        for path in self.run_dir.glob("latest.tmp.*.pt"):
            try:
                path.unlink()
            except FileNotFoundError:
                pass

    def load_latest(self, max_attempts=5, sleep_seconds=2.0):
        if not self.enabled or not self.latest_path.exists():
            return None
        print(f"Loading latest training checkpoint from {self.latest_path}")
        for attempt in range(1, max_attempts + 1):
            try:
                return torch.load(self.latest_path, map_location="cpu", weights_only=False)
            except (OSError, RuntimeError) as exc:
                if attempt == max_attempts:
                    raise
                print(
                    f"Checkpoint load failed on attempt {attempt}/{max_attempts}: "
                    f"{exc}. Retrying in {sleep_seconds}s."
                )
                time.sleep(sleep_seconds)

    def load_run_state(self):
        if not self.run_state_path.exists():
            return {}
        with open(self.run_state_path) as f:
            return json.load(f)

    def write_run_state(self, state):
        self.run_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = self.run_dir / f"run_state.tmp.{os.getpid()}.{uuid.uuid4().hex}.json"
        _atomic_json_write(state, tmp_path, self.run_state_path)

    def save_latest_async(self, payload, force=False):
        if not self.enabled:
            return False
        self.run_dir.mkdir(parents=True, exist_ok=True)
        if self.has_pending_write():
            completed_steps = payload.get("completed_steps", "unknown")
            if not force:
                print(
                    f"Skipping async checkpoint for step {completed_steps} "
                    "because the previous checkpoint write is still pending."
                )
                return False
            self.wait()
        snapshot = _to_cpu_snapshot(payload)
        tmp_path = self.run_dir / f"latest.tmp.{os.getpid()}.{uuid.uuid4().hex}.pt"
        print(
            f"Saving async checkpoint for step {snapshot['completed_steps']} "
            f"to {self.latest_path}"
        )
        self._pending_future = self._executor.submit(
            _atomic_torch_save,
            snapshot,
            tmp_path,
            self.latest_path,
        )
        return True
