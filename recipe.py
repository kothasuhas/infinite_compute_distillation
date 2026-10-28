"""The training recipe a loop cell runs (see loop/cell.py for the contract).

Baseline: MuonH logit distillation on stored teacher samples from the teacher's seed-42
initialization recipe. This is campaign icd-dclm-001's b4 recipe with its inputs switched
from DCLM rows to samples_train: the student reads teacher-sampled prefixes and matches
the teacher's full-vocabulary temperature-one distribution at all 15 positions (the
sampled next tokens are not labels), with the repository's MuonH optimizer: MuonH
(momentum 0.95, Nesterov, five Newton-Schulz steps, norm-preserving Hyperball updates)
for hidden linear weights, AdamH for the output head, Adam for embeddings and norms at
0.000656/0.00630 x the LR, no weight decay. Batch ROWS rows per update (screen t003:
1024 rows, i.e. 4x the baseline's 1024 updates at batch 4096, same tokens and teacher
forwards), clipping 1, 1% warmup then cosine decay. The budget fixes the number of updates.
Screen t015: the loss adds AUX_LAMBDA0 * T^2 * KL at T=2 on the same logits, held for the
first 50% of updates and annealed linearly to zero by 80%.
"""

import json

import numpy as np

from configs import all_configs
from distribution import LMDistribution
from experiments.true_target.data import TokenRows
from experiments.true_target.aux_temperature import AuxTemperatureDistillationLoss
from experiments.true_target.muonh import build_optimizer
from experiments.true_target.spec import BOS, DATA, EOS, PAYLOAD, QK_NORM, frozen_manifest
from experiments.true_target.training_data import student_training_data
from train import train

TRAIN_FLOPS, FORWARD_FLOPS = 6, 2
# Rows per update. The baseline used 4096; smaller batches spend the same tokens
# and teacher forwards on proportionally more updates.
ROWS = 1024
MICRO_ROWS = 1024
# Row order: "all" draws the rows uniformly without replacement from all of samples_train,
# "prefix" permutes the baseline's contiguous prefix; None keeps the stored order.
ROW_ORDER = "all"
# Task t015: auxiliary T=2 KL weight, held for 50% of updates, linearly to 0 by 80%.
AUX_LAMBDA0 = 1.0
AUX_TEMPERATURE = 2.0


def train_cell(*, budget_flops, lr, seed, budget_index, params, output):
    # Every update trains the student on, and labels with the teacher, ROWS x 15 positions.
    per_update = ROWS * PAYLOAD * (TRAIN_FLOPS + FORWARD_FLOPS) * params
    updates = int(budget_flops // per_update)
    target = frozen_manifest()
    dataset, _ = student_training_data(updates * ROWS, "teacher_samples", target)
    if ROW_ORDER is not None:
        rng = np.random.default_rng(seed)
        available = dataset.metadata["num_sequences"]
        order = rng.permutation(available if ROW_ORDER == "all" else len(dataset))[:len(dataset)]
        dataset = TokenRows(dataset.path, len(dataset), order.astype(np.int64))
    validation = TokenRows(DATA / "samples_tune", 4096)
    all_configs["d8"] = type(all_configs["d8"]).from_dict(target["architecture"])
    all_configs["d8"].bos_token_id = BOS
    all_configs["d8"].eos_token_id = EOS
    assert MICRO_ROWS == ROWS, "the aux schedule counts one loss call per update"
    loss = AuxTemperatureDistillationLoss(updates, AUX_LAMBDA0, AUX_TEMPERATURE)
    output.mkdir(parents=True, exist_ok=True)
    log = (output / "train-log.jsonl").open("a")

    def record(_model, step, value):
        if step % 50 == 0 or step == updates:
            log.write(json.dumps({"step": step, "train_loss": float(value)}) + "\n")
            log.flush()

    def evaluated(_model, step, stats):
        log.write(json.dumps({"step": step, **stats}) + "\n")
        log.flush()

    model = train(
        LMDistribution("d8"), dataset, validation, learning_rate=lr, num_epochs=1.0,
        batch_size=ROWS, num_micro_batches=max(1, ROWS // MICRO_ROWS), num_evals=30, weight_decay=0.0,
        grad_norm=1.0, data_seed=None, model_seed=seed,
        dataset_name=f"ctx16-loop-samples-muonh-r{ROWS}-b{budget_index}", optimizer_name="muonh",
        optimizer_factory=build_optimizer,
        wandb_tags=["infinite_compute_distillation", "distill_loop", "d8", "ctx16"],
        wandb_online=True, save_model=True, force_run=True, qk_norm=QK_NORM,
        eval_batch_size=512, torch_compile=False, async_checkpointing=False,
        post_backward_callback=record, post_eval_callback=evaluated,
        training_loss_fn=loss, training_objective="teacher_cross_entropy",
    )
    log.close()
    outcome = model.training_outcome
    return {
        "model_path": str(model.path),
        "student_train_tokens": loss.positions,
        "forward_tokens": loss.positions,
        "divergent": bool(outcome.get("nonfinite")),
        "updates": updates,
        "completed_steps": outcome.get("completed_steps"),
    }
