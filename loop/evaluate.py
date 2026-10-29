"""The fixed evaluation of a loop cell's student, and where its KL comes from.

Both models run the native decoder with BF16 autocast and FP32 softmax. Tune NLL
(all 65,536 tune rows) is the only number that selects a learning rate. Test NLL uses
all 262,144 test rows; KL(teacher || student) integrates the whole vocabulary on the
first 65,536 test prefixes at all 15 positions. Standard errors cluster by sequence.
"""

import math

import numpy as np
import torch
from torch.nn import functional as F

import accelerator

from experiments.true_target.data import TokenRows
from experiments.true_target.native import load_decoder
from experiments.true_target.spec import DATA, FROZEN, KL_ROWS, TEST_ROWS, TUNE_ROWS, frozen_manifest

BATCH = 256
ARCHITECTURE = (
    "hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads",
    "num_key_value_heads", "head_dim", "vocab_size", "rope_theta", "rope_scaling",
    "rms_norm_eps", "hidden_act", "tie_word_embeddings",
)
ENTROPY_EDGES = (0.0, 0.25, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, math.inf)
TOKEN_EDGES = (0, 32, 128, 512, 2048, 4096)
WORST = 64


def _summary(values):
    values = np.concatenate(values).astype(np.float64)
    return {"mean": float(values.mean()), "se": float(values.std(ddof=1) / math.sqrt(len(values))),
            "sequences": len(values)}


def _log_probs(model, ids):
    with accelerator.autocast_bf16():
        raw, _ = model(ids[:, :-1])
    return F.log_softmax(raw.float(), -1)


def _rows(split, count, manifest):
    rows = TokenRows(DATA / split)
    if rows.metadata["target_sha256"] != manifest["sha256"] or len(rows) != count:
        raise RuntimeError(f"{split} is not the frozen teacher's {count}-row split")
    return rows


def _pieces(ids):
    try:
        import sentencepiece

        model = next(FROZEN.glob("*.model"))
        processor = sentencepiece.SentencePieceProcessor(model_file=str(model))
        return [[processor.id_to_piece(int(i)) for i in row] for row in ids]
    except Exception:
        return None


@torch.inference_mode()
def evaluate(model_path):
    """Return (metrics, breakdown) for the student saved at model_path."""
    manifest = frozen_manifest()
    device = accelerator.device()
    teacher = load_decoder(FROZEN)
    student = load_decoder(model_path)
    for key in ARCHITECTURE:
        if student.config[key] != teacher.config[key]:
            raise RuntimeError(f"The student must keep the teacher's architecture: {key}")
    if bool(student.config.get("qk_norm", False)) != bool(teacher.config.get("qk_norm", False)):
        raise RuntimeError("The student must keep the teacher's architecture: qk_norm")

    tune = _rows("samples_tune", TUNE_ROWS, manifest)
    tune_nll = []
    for start in range(0, len(tune), BATCH):
        ids = torch.as_tensor(tune[start:start + BATCH]["input_ids"], dtype=torch.long, device=device)
        log_q = _log_probs(student, ids)
        tune_nll.append((-log_q.gather(-1, ids[:, 1:, None]).squeeze(-1).mean(-1)).cpu().numpy())

    test = _rows("samples_test", TEST_ROWS, manifest)
    nll, kl_rows, entropy_rows, teacher_nll = [], [], [], []
    position_kl, position_entropy, position_agree = [], [], []
    entropy_bins = np.zeros((len(ENTROPY_EDGES) - 1, 2))  # count, KL sum
    token_bins = np.zeros((len(TOKEN_EDGES) - 1, 3))  # count, KL sum, NLL excess sum
    worst = []  # (sequence KL, row index)
    for start in range(0, len(test), BATCH):
        ids = torch.as_tensor(test[start:start + BATCH]["input_ids"], dtype=torch.long, device=device)
        log_q = _log_probs(student, ids)
        target = ids[:, 1:, None]
        token_nll = -log_q.gather(-1, target).squeeze(-1)
        if start >= KL_ROWS:
            nll.append(token_nll.mean(-1).cpu().numpy())
            continue
        log_p = _log_probs(teacher, ids)
        p = log_p.exp()
        entropy = -(p * log_p).sum(-1)
        kl = (p * (log_p - log_q)).sum(-1)
        teacher_token_nll = -log_p.gather(-1, target).squeeze(-1)
        agree = (log_p.argmax(-1) == log_q.argmax(-1)).float()
        # One XLA graph per batch; the transfers below then read materialized tensors.
        accelerator.sync()
        nll.append(token_nll.mean(-1).cpu().numpy())
        kl_rows.append(kl.mean(-1).cpu().numpy())
        entropy_rows.append(entropy.mean(-1).cpu().numpy())
        teacher_nll.append(teacher_token_nll.mean(-1).cpu().numpy())
        position_kl.append(kl.sum(0).cpu().numpy())
        position_entropy.append(entropy.sum(0).cpu().numpy())
        position_agree.append(agree.sum(0).cpu().numpy())
        flat_kl, flat_entropy = kl.flatten().cpu().numpy(), entropy.flatten().cpu().numpy()
        bins = np.digitize(flat_entropy, ENTROPY_EDGES[1:-1])
        np.add.at(entropy_bins[:, 0], bins, 1)
        np.add.at(entropy_bins[:, 1], bins, flat_kl)
        tokens = target.squeeze(-1).flatten().cpu().numpy()
        excess = (token_nll - teacher_token_nll).flatten().cpu().numpy()
        bins = np.digitize(tokens, TOKEN_EDGES[1:-1])
        np.add.at(token_bins[:, 0], bins, 1)
        np.add.at(token_bins[:, 1], bins, flat_kl)
        np.add.at(token_bins[:, 2], bins, excess)
        sequence_kl = kl.mean(-1).cpu().numpy()
        for offset in np.argsort(sequence_kl)[-WORST:]:
            worst.append((float(sequence_kl[offset]), start + int(offset)))
        worst = sorted(worst)[-WORST:]

    metrics = {
        "tune_nll": _summary(tune_nll)["mean"],
        "test_nll": _summary(nll)["mean"],
        "test_nll_se": _summary(nll)["se"],
        "kl": _summary(kl_rows)["mean"],
        "kl_se": _summary(kl_rows)["se"],
        "teacher_entropy": _summary(entropy_rows)["mean"],
        "teacher_nll_on_kl_prefixes": _summary(teacher_nll)["mean"],
    }
    rows = KL_ROWS
    total_kl = float(entropy_bins[:, 1].sum())
    worst_ids = [test[index:index + 1]["input_ids"][0].tolist() for _, index in reversed(worst)]
    worst_rows = []
    for (value, index), ids in zip(reversed(worst), worst_ids, strict=True):
        tensor = torch.as_tensor([ids], dtype=torch.long, device=device)
        log_p, log_q = _log_probs(teacher, tensor), _log_probs(student, tensor)
        p = log_p.exp()
        row_kl, row_entropy = (p * (log_p - log_q)).sum(-1)[0], (-(p * log_p).sum(-1))[0]
        accelerator.sync()
        worst_rows.append({
            "row": index,
            "sequence_kl": value,
            "ids": ids,
            "position_kl": row_kl.tolist(),
            "teacher_entropy": row_entropy.tolist(),
        })
    pieces = _pieces([row["ids"] for row in worst_rows])
    if pieces is not None:
        for row, text in zip(worst_rows, pieces, strict=True):
            row["pieces"] = text
    breakdown = {
        "metrics": metrics,
        "kl_rows": rows,
        "per_position": {
            "kl": (np.sum(position_kl, 0) / rows).tolist(),
            "teacher_entropy": (np.sum(position_entropy, 0) / rows).tolist(),
            "top1_agreement": (np.sum(position_agree, 0) / rows).tolist(),
        },
        "by_teacher_entropy": [
            {"low": ENTROPY_EDGES[i], "high": ENTROPY_EDGES[i + 1], "positions": int(count),
             "mean_kl": float(total / count) if count else None,
             "kl_share": float(total / total_kl) if total_kl else None}
            for i, (count, total) in enumerate(entropy_bins)
        ],
        "by_next_token_id": [
            {"low": TOKEN_EDGES[i], "high": TOKEN_EDGES[i + 1], "positions": int(count),
             "mean_kl": float(total / count) if count else None,
             "mean_nll_excess": float(excess / count) if count else None}
            for i, (count, total, excess) in enumerate(token_bins)
        ],
        "worst_sequences": worst_rows,
    }
    return metrics, breakdown
