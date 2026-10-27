"""Scientific checks: native inference parity, KV cache, and disjoint packing."""
import tempfile
from pathlib import Path

import numpy as np
import torch
from experiments.true_target.native import Decoder


@torch.inference_mode()
def verify_native(device="cpu"):
    from distribution import LMDistribution
    from configs import all_configs
    old = torch.get_num_threads()
    torch.set_num_threads(4)
    checks = []
    for qk in [False, True]:
        distribution = LMDistribution("d8", qk_norm=qk)
        distribution.distribution_init(device=device, seed=179, precision="fp32")
        reference = distribution.model
        config = reference.config.to_dict()
        native = Decoder(config).to(device).eval()
        native.load_state_dict(reference.state_dict(), strict=True)
        ids = torch.randint(0, config["vocab_size"], (2, 16), device=device)
        expected = reference(input_ids=ids, use_cache=False).logits.float()
        actual, _ = native(ids)
        torch.testing.assert_close(actual.float(), expected, atol=3e-5, rtol=3e-5)
        past = None
        logits = []
        for position in range(ids.shape[1]):
            value, past = native(ids[:, position:position + 1], past=past)
            logits.append(value)
        incremental = torch.cat(logits, 1).float()
        torch.testing.assert_close(incremental, expected, atol=3e-5, rtol=3e-5)
        checks.append(dict(qk_norm=qk, full_max_abs_error=(actual - expected).abs().max().item(),
                           cache_max_abs_error=(incremental - expected).abs().max().item()))
        del distribution, reference, native
    torch.set_num_threads(old)
    print(f"NATIVE_PARITY_PASS={checks}", flush=True)
    return checks


def verify_data():
    from experiments.true_target.data import TokenRows, source_files
    from experiments.true_target.spec import DATA, BOS, CONTEXT, PAYLOAD, TARGET_ROWS
    from datasets import Dataset
    train, val = TokenRows(DATA / "dclm_train"), TokenRows(DATA / "dclm_validation")
    assert len(train) == TARGET_ROWS
    assert len(val) == 65536
    assert set(train.metadata["source_files"]).isdisjoint(val.metadata["source_files"])
    source = Dataset.from_file(str(source_files("train")[0])).with_format("arrow")
    raw = source[:10]["input_ids"].combine_chunks().flatten().to_numpy().reshape(-1, 1024)[:, 1:].reshape(-1)
    packed = train[:600]["input_ids"]
    assert packed.shape == (600, CONTEXT) and np.all(packed[:, 0] == BOS)
    np.testing.assert_array_equal(packed[:, 1:].reshape(-1), raw[:600 * PAYLOAD])
    for rows in [train, val]:
        assert rows.metadata["predicted_tokens"] == len(rows) * PAYLOAD
        for start in [0, len(rows) // 2, len(rows) - 4096]:
            chunk = rows[start:start + 4096]["input_ids"]
            assert np.all(chunk[:, 0] == BOS) and chunk.max() < 4096
    print("DCLM_PACKING_PASS=1", flush=True)


if __name__ == "__main__":
    verify_native()
    from experiments.true_target.spec import DATA
    if (DATA / "dclm_train" / "metadata.json").exists():
        verify_data()


def verify_student_pipeline():
    """GPU integration check in a disposable namespace, never the real corpus."""
    import gc
    import json
    import os
    import time
    from experiments.true_target.spec import RESULTS, CONTEXT, PAYLOAD, BATCH, write_json, digest
    import experiments.true_target.train as worker
    import experiments.true_target.evaluate as evaluation
    import train as trainer
    from experiments.true_target.native import load_decoder
    from experiments.true_target.sample import decode_batch
    start = time.time()
    debug = json.loads((RESULTS / "target-debug.json").read_text())
    checkpoint = Path(debug["model_path"])
    fixture_manifest = dict(architecture=json.loads((checkpoint / "config.json").read_text()),
                            sha256={f: digest(checkpoint / f) for f in ("config.json", "model.safetensors")})
    with tempfile.TemporaryDirectory(prefix="student_pipeline_", dir=RESULTS) as directory:
        root = Path(directory)
        model = load_decoder(checkpoint)
        for split, count, seed in [("train", BATCH * 8, 1794), ("tune", 4096, 1795), ("test", 512, 1796)]:
            path = root / "data" / f"samples_{split}"
            path.mkdir(parents=True)
            tokens = np.memmap(path / "tokens.bin", dtype=np.uint16, mode="w+", shape=(count, CONTEXT))
            generator = torch.Generator(device="cuda").manual_seed(seed)
            for offset in range(0, count, 1024):
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                    rows = decode_batch(model, min(1024, count - offset), generator)
                tokens[offset:offset + len(rows)] = rows.cpu().numpy().astype(np.uint16)
            tokens.flush()
            del tokens
            write_json(path / "metadata.json", dict(num_sequences=count, target_sha256=fixture_manifest["sha256"]))
        del model
        gc.collect()
        torch.cuda.empty_cache()
        trainer.MODEL_DIR = str(root / "checkpoints")
        worker.DATA = evaluation.DATA = root / "data"
        worker.RESULTS = root / "results"
        evaluation.FROZEN = checkpoint
        worker.frozen_manifest = evaluation.frozen_manifest = lambda: fixture_manifest
        evaluation.TEST_ROWS, evaluation.KL_ROWS = 512, 256
        worker.HORIZONS = [BATCH * 8 * PAYLOAD]
        original_train = worker.train

        def local_train(*args, **kwargs):
            kwargs["wandb_online"] = False
            return original_train(*args, **kwargs)

        worker.train = local_train
        result = worker.train_model("student", tokens=BATCH * 8 * PAYLOAD, lr=.003)
        result_path = worker.RESULTS / f"{result['name']}.json"
        measured = json.loads(result_path.read_text())
        assert measured["test"]["conditional_kl"]["mean"] >= -1e-5
        assert np.isfinite(measured["test"]["nll"]["mean"])
        summary = dict(passed=True, elapsed_seconds=time.time() - start, test=measured["test"],
                        note="Disposable debug-target fixture; no canonical data or results were used or written")
        write_json(RESULTS / "student_pipeline_verification.json", summary)
        print(f"STUDENT_PIPELINE_PASS={json.dumps(summary)}", flush=True)
