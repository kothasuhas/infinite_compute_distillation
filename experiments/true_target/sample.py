"""Unconditional ancestral sampling: BOS, then exactly 15 categorical draws.

Only PyTorch inference is used. EOS is an ordinary draw; no filtering,
temperature modification, prompt, or early stopping changes the distribution.
"""
import json
import hashlib
import os
import time

import numpy as np
import torch
from experiments.true_target.native import load_decoder
from experiments.true_target.spec import *

SAMPLE_BATCH = 4096
SHARD_ROWS = 1_048_576


@torch.inference_mode()
def decode_batch(model, size, generator):
    ids = torch.full((size, 1), BOS, device="cuda", dtype=torch.long)
    rows = [ids]
    past = None
    for position in range(PAYLOAD):
        logits, past = model(ids, past=past, last_only=True)
        probabilities = torch.softmax(logits[:, -1].float(), dim=-1)
        ids = torch.multinomial(probabilities, 1, generator=generator)
        rows.append(ids)
    return torch.cat(rows, dim=1)


def sample_split(model, split, rows, batch_size=SAMPLE_BATCH):
    manifest = frozen_manifest()
    path = DATA / f"samples_{split}"
    path.mkdir(parents=True, exist_ok=True)
    metadata = path / "metadata.json"
    if metadata.exists():
        meta = json.loads(metadata.read_text())
        assert meta["num_sequences"] == rows and meta["target_sha256"] == manifest["sha256"]
        assert digest(path / "tokens.bin") == meta["sha256"]
        return meta
    progress_file = path / "progress.json"
    progress = json.loads(progress_file.read_text()) if progress_file.exists() else None
    if progress:
        assert progress["target_sha256"] == manifest["sha256"]
        assert progress["num_sequences"] == rows and progress["batch_size"] == batch_size
        if progress["completed_rows"] == rows and not (path / "tokens.bin.tmp").exists() and (path / "tokens.bin").exists():
            # Recover an interruption between final file rename and metadata commit.
            os.replace(path / "tokens.bin", path / "tokens.bin.tmp")
    out = np.memmap(path / "tokens.bin.tmp", mode="r+" if progress else "w+",
                    dtype=np.uint16, shape=(rows, CONTEXT))
    start_row = 0 if progress is None else progress["completed_rows"]
    # Independent seed per large shard makes resume exact without serializing RNG state.
    start_time = time.time()
    for shard_start in range(start_row, rows, SHARD_ROWS):
        shard_end = min(shard_start + SHARD_ROWS, rows)
        seed_key = f"{split}:{SAMPLE_SEEDS[split]}:{shard_start // SHARD_ROWS}"
        shard_seed = int.from_bytes(hashlib.sha256(seed_key.encode()).digest()[:8], "little") % (2 ** 63 - 1)
        generator = torch.Generator(device="cuda").manual_seed(shard_seed)
        for start in range(shard_start, shard_end, batch_size):
            size = min(batch_size, shard_end - start)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                batch = decode_batch(model, size, generator)
            out[start:start + size] = batch.cpu().numpy().astype(np.uint16)
        out.flush()
        write_json(progress_file, dict(completed_rows=shard_end, num_sequences=rows, batch_size=batch_size,
                                        target_sha256=manifest["sha256"]))
        elapsed = time.time() - start_time
        print(f"sample {split}: {shard_end:,}/{rows:,} rows; "
              f"{(shard_end - start_row) * PAYLOAD / elapsed:,.0f} generated tokens/s", flush=True)
    out.flush()
    del out
    os.replace(path / "tokens.bin.tmp", path / "tokens.bin")
    meta = dict(num_sequences=rows, context_length=CONTEXT, generated_tokens=rows * PAYLOAD,
                input_tokens=rows * CONTEXT, bos_id=BOS, seed=SAMPLE_SEEDS[split],
                target_sha256=manifest["sha256"], sha256=digest(path / "tokens.bin"),
                sampler="native PyTorch categorical, KV cache, BOS + 15 draws, T=1, full support",
                batch_size=batch_size, shard_rows=SHARD_ROWS)
    write_json(metadata, meta)
    return meta


def sample_all():
    frozen_manifest()
    model = load_decoder(FROZEN)
    # Measure numerical agreement on this trained target before the large draw.
    generator = torch.Generator(device="cuda").manual_seed(1791)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        check_rows = decode_batch(model, 128, generator)
        full, _ = model(check_rows)
        past, parts = None, []
        for position in range(CONTEXT):
            value, past = model(check_rows[:, position:position + 1], past=past)
            parts.append(value)
        incremental = torch.cat(parts, 1)
    log_p, log_q = torch.log_softmax(incremental.float(), -1), torch.log_softmax(full.float(), -1)
    rounding_kl = (log_p.exp() * (log_p - log_q)).sum(-1).mean().item()
    assert rounding_kl < 1e-4, f"Full/cached numerical discrepancy: {rounding_kl}"
    verification = dict(cached_full_bf16_kl=rounding_kl, device=torch.cuda.get_device_name(),
                        contexts_checked=128, target_sha256=frozen_manifest()["sha256"])
    write_json(RESULTS / "target_sampling_verification.json", verification)
    print(f"SAMPLER_CHECK={json.dumps(verification)}", flush=True)
    # Validation first permits a short student smoke run while the corpus grows.
    for split, rows in [("tune", TUNE_ROWS), ("test", TEST_ROWS), ("train", max(HORIZONS) // PAYLOAD)]:
        sample_split(model, split, rows)


if __name__ == "__main__":
    sample_all()
