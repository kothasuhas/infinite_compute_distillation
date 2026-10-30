"""Draw the teacher-sample splits from the installed teacher, in shards, on any device.

The splits of experiments/true_target/sample.py (BOS, then exactly 15 unconditional
temperature-one draws; KV cache; BF16 autocast, FP32 softmax) with its per-shard seeds
(sha256 of "<split>:<split seed>:<shard>"), drawn by Gumbel-max from the device's own
generator (an exact categorical draw that needs no CUDA generator). A shard is
SHARD_ROWS rows of one split (tune and test are one shard each). Each shard's uint16 rows
and a small record go to <out>/<split>/shard-<n>.{bin,json}; a shard whose record exists
is skipped, so reruns resume.

  python -m experiments.true_target.sample_shards --out gs://... --tasks train:0 train:1 ...
  python -m experiments.true_target.sample_shards --assemble DIR --split train ...  (CPU)
"""
import argparse
import hashlib
import json
import math
import time

import numpy as np
import torch

import accelerator
from experiments.true_target.native import load_decoder
from experiments.true_target.spec import (
    BOS, CONTEXT, FROZEN, PAYLOAD, SAMPLE_SEEDS, TEST_ROWS, TUNE_ROWS, HORIZONS, frozen_manifest,
)

SHARD_ROWS = 1_048_576
BATCH = 8192
ROWS = {"tune": TUNE_ROWS, "test": TEST_ROWS, "train": max(HORIZONS) // PAYLOAD}


def shard_rows(split, shard):
    return min(SHARD_ROWS, ROWS[split] - shard * SHARD_ROWS)


def shard_seed(split, shard):
    key = f"{split}:{SAMPLE_SEEDS[split]}:{shard}"
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little") % (2 ** 63 - 1)


@torch.inference_mode()
def decode_batch(model, size, stats=False):
    device = accelerator.device()
    ids = torch.full((size, 1), BOS, device=device, dtype=torch.long)
    rows, past, nll, entropy = [ids], None, [], []
    tiny = torch.finfo(torch.float32).tiny
    for _ in range(PAYLOAD):
        with accelerator.autocast_bf16():
            logits, past = model(ids, past=past, last_only=True)
        log_p = torch.log_softmax(logits[:, -1].float(), dim=-1)
        # Gumbel-max: argmax(log p - log(-log u)) is a draw from p.
        u = torch.rand(log_p.shape, device=device).clamp_(min=tiny)
        ids = (log_p - torch.log(-torch.log(u))).argmax(-1, keepdim=True)
        if stats:
            nll.append(-log_p.gather(-1, ids).squeeze(-1))
            entropy.append(-(log_p.exp() * log_p).sum(-1))
        rows.append(ids)
        # One small graph per position (an unrolled 15-step graph exhausts host memory
        # when it compiles); the cache keeps one compiled graph per position and shape.
        accelerator.sync()
    if not stats:
        return torch.cat(rows, dim=1), None, None
    return torch.cat(rows, dim=1), torch.stack(nll, 1), torch.stack(entropy, 1)


@torch.inference_mode()
def cache_check(model):
    """Cached and full forwards of the same rows agree (KL), as sample.py checks."""
    accelerator.manual_seed(1791)
    rows, _, _ = decode_batch(model, 128)
    with accelerator.autocast_bf16():
        full, _ = model(rows)
        accelerator.sync()
        past, parts = None, []
        for position in range(CONTEXT):
            value, past = model(rows[:, position:position + 1], past=past)
            parts.append(value)
            accelerator.sync()
    incremental = torch.cat(parts, 1)
    log_p, log_q = torch.log_softmax(incremental.float(), -1), torch.log_softmax(full.float(), -1)
    return float((log_p.exp() * (log_p - log_q)).sum(-1).mean())


def sample(out, tasks):
    import gcsfs

    fs = gcsfs.GCSFileSystem()
    out = out.removeprefix("gs://")
    manifest = frozen_manifest()
    model = load_decoder(FROZEN)
    check = cache_check(model)
    print(f"cache check KL {check:.2e}", flush=True)
    if check > 1e-3:
        raise RuntimeError(f"cached and full forwards disagree: KL {check}")
    for task in tasks:
        split, shard = task.split(":")
        shard = int(shard)
        base = f"{out}/{split}/shard-{shard:05d}"
        if fs.exists(base + ".json"):
            print(f"{task} done before", flush=True)
            continue
        rows = shard_rows(split, shard)
        seed = shard_seed(split, shard)
        accelerator.manual_seed(seed)
        tokens = np.empty((rows, CONTEXT), dtype=np.uint16)
        start, stats = time.time(), None
        for begin in range(0, rows, BATCH):
            size = min(BATCH, rows - begin)
            batch, nll, entropy = decode_batch(model, size, stats=stats is None)
            if stats is None:  # unbiased draws: the drawn tokens' NLL matches the entropy
                n = nll.float().cpu().numpy()
                stats = {"first_batch_nll": float(n.mean()),
                         "first_batch_entropy": float(entropy.float().cpu().numpy().mean()),
                         "first_batch_nll_se": float(n.mean(1).std() / math.sqrt(len(n)))}
            tokens[begin:begin + size] = batch.cpu().numpy().astype(np.uint16)
        local = f"/tmp/{split}-{shard:05d}.bin"
        tokens.tofile(local)
        fs.put(local, base + ".bin")
        record = {"split": split, "shard": shard, "rows": rows, "seed": seed,
                  "target_sha256": manifest["sha256"], "cache_check_kl": check,
                  "sha256": hashlib.sha256(tokens.tobytes()).hexdigest(),
                  "seconds": time.time() - start, "device": accelerator.device_name(), **stats}
        fs.pipe(base + ".json", json.dumps(record).encode())
        print(f"{task}: {rows:,} rows in {record['seconds']:.0f}s; nll {stats['first_batch_nll']:.4f}"
              f" entropy {stats['first_batch_entropy']:.4f}", flush=True)


def assemble(source, split, destination):
    """Concatenate one split's shards into the samples_<split> layout (CPU)."""
    from pathlib import Path

    import gcsfs

    fs = gcsfs.GCSFileSystem()
    source = source.removeprefix("gs://")
    count = math.ceil(ROWS[split] / SHARD_ROWS)
    records = [json.loads(fs.cat(f"{source}/{split}/shard-{i:05d}.json")) for i in range(count)]
    path = Path(destination) / f"samples_{split}"
    path.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with (path / "tokens.bin").open("wb") as handle:
        for i, record in enumerate(records):
            data = fs.cat(f"{source}/{split}/shard-{i:05d}.bin")
            if hashlib.sha256(data).hexdigest() != record["sha256"] or len(data) != record["rows"] * CONTEXT * 2:
                raise RuntimeError(f"{split} shard {i} is not the recorded shard")
            handle.write(data)
            digest.update(data)
    targets = {json.dumps(r["target_sha256"], sort_keys=True) for r in records}
    if len(targets) != 1:
        raise RuntimeError(f"{split} shards come from different teachers")
    metadata = dict(
        num_sequences=ROWS[split], context_length=CONTEXT, generated_tokens=ROWS[split] * PAYLOAD,
        input_tokens=ROWS[split] * CONTEXT, bos_id=BOS, seed=SAMPLE_SEEDS[split],
        target_sha256=records[0]["target_sha256"], sha256=digest.hexdigest(),
        sampler="Gumbel-max categorical on the device generator, KV cache, BOS + 15 draws, "
                "T=1, full support (experiments/true_target/sample_shards.py)",
        batch_size=BATCH, shard_rows=SHARD_ROWS, device=records[0]["device"],
        cache_check_kl=max(r["cache_check_kl"] for r in records),
        first_batch_nll=[r["first_batch_nll"] for r in records],
        first_batch_entropy=[r["first_batch_entropy"] for r in records],
    )
    (path / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    print(split, metadata["sha256"], flush=True)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="gs:// prefix of the shards")
    parser.add_argument("--tasks", nargs="*", default=[])
    parser.add_argument("--assemble", help="assemble the --split shards into this directory")
    parser.add_argument("--split")
    args = parser.parse_args()
    if args.assemble:
        assemble(args.out, args.split, args.assemble)
    else:
        sample(args.out, args.tasks)


if __name__ == "__main__":
    main()
