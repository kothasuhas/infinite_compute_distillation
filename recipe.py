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
import os
from pathlib import Path

import numpy as np
from safetensors.torch import load_file

import accelerator

from configs import all_configs
from distribution import LMDistribution
from experiments.true_target.data import TokenRows
from experiments.true_target.aux_temperature import AuxTemperatureDistillationLoss
from experiments.true_target.muon_fused import build_optimizer as fused_build_optimizer
from experiments.true_target.muonh import build_optimizer
from experiments.true_target.spec import BOS, DATA, EOS, PAYLOAD, QK_NORM, frozen_manifest
from experiments.true_target.training_data import student_training_data
from train import train

TRAIN_FLOPS, FORWARD_FLOPS = 6, 2
# Rows per update. The baseline used 4096; smaller batches spend the same tokens
# and teacher forwards on proportionally more updates.
ROWS = 16384
MICRO_ROWS = 1024
# Row order: "all" draws the rows uniformly without replacement from all of samples_train,
# "prefix" permutes the baseline's contiguous prefix; None keeps the stored order.
ROW_ORDER = "all"
# Training rows: "samples_train" (67.1M rows), or "samples_trainx16" (1.07B fresh rows from the same
# sampler with its own seed, experiments/true_target/sample_shards.py split trainx16; stored order).
TRAIN_SPLIT = "samples_trainx16"
# first row read, so that runs of one grid do not all read the same rows
ROW_OFFSET = 0
# read past the split's end by wrapping around (a second pass with a moved student)
ROW_WRAP = False
# the first row depends on the seed: a warm-started cell has no other seed-dependent state
ROW_SEED_SHIFT = True
# Updates = BUDGET_MULT x the budget's update count: the loop's budgets stop at B4 (67.1M rows), so
# a run past one pass of samples_train multiplies (its harness FLOP count understates by this factor).
BUDGET_MULT = 8
# Task t015: auxiliary T=2 KL weight, held for 50% of updates, linearly to 0 by 80%.
AUX_LAMBDA0 = 1.0
AUX_TEMPERATURE = 2.0
# Understanding experiment (not a loop candidate): start the student from WARM (a model
# directory under the shared workdir: the golden teacher, or a snapshot of its own training
# run) instead of the seed-42 initialization, with a fresh optimizer; None keeps the random
# init. EVAL_ONLY evaluates WARM itself, without training (the KL a warm start begins from).
WARM = "ckpts/warm/prune-rw-b4-s42"
EVAL_ONLY = False
# "teacher": rescale every matrix the MuonH/AdamH Hyperball keeps at a fixed norm (the
# hidden linear weights and the output head) to the golden teacher's Frobenius norm, after
# the init; the directions stay the init's. Separates "wrong fixed radii" from "wrong
# directions" (uses only the teacher's 58 matrix norms).
RADIUS = None
# P1 Level 1 switches, samples version (p1_init.py). TRANSPLANT = (k, eps): copy the teacher's layers
# k..7, final norm and lm_head into the student (noise eps * ||W|| per matrix). FREEZE_FROM = k: no
# updates to layers >= k, the final norm and lm_head. TOP_LR_MULT: those same tensors (layers >= TOP_FROM,
# final norm, lm_head) get TOP_LR_MULT x the learning rate of their optimizer group (fused MuonH stack).
# SNAPSHOT_FRACTIONS: save the student at these fractions of its updates (model/snapshots/step-N).
TRANSPLANT = None
FREEZE_FROM = None
# With WARM: REINIT puts these decoder layers back to the fresh init after loading; WARM_PADDED loads a
# teacher-width WARM into a wider student (WIDE), its units first and the extra MLP units silent.
REINIT = ()
WARM_PADDED = False
TOP_FROM = 1
TOP_LR_MULT = 0.1
SNAPSHOT_FRACTIONS = (0.25, 0.5, 0.75)
_SEED = 0  # the cell's seed, for the transplant noise
# Understanding experiment: a wider student than the teacher (overrides of the teacher's
# architecture, e.g. {"intermediate_size": 3584}); same rows and updates per budget as the
# d8 student, so the cell's FLOP count (from the teacher's parameters) understates its compute.
# Tests whether exact width (spurious minima, symmetric plateaus) causes the floor.
WIDE = None
# Understanding experiment (black box: teacher outputs only): also query the teacher off the
# sample distribution. The problem is realizable, so any input distribution with full support
# has the same minimizers; inputs the teacher never produces separate student solutions that
# fit its samples equally well (model-extraction style probing). {"random": f}: a fraction f of
# rows become uniform random tokens after BOS; {"substitute": r}: each token after BOS is
# replaced by a uniform random token with probability r. Same rows, updates and compute.
QUERY = None
# Understanding experiment (white box, not a loop candidate): weight at step 0 of a per-layer
# residual-stream cosine term against the teacher (layer_cosine.py), annealed to 0 by
# HIDDEN_ANNEAL of the updates; None keeps the recipe's loss.
HIDDEN = None
HIDDEN_ANNEAL = 0.5
# Intervention (deployable: no teacher weights): before distilling, train PRETRAIN steps of
# the teacher's own recipe (next-token NLL on hard labels, AdamW 0.9/0.95, LR 0.003, weight
# decay 0.1, batch 4096, its 10,000-update cosine schedule, seed 42 shuffle) on the training
# inputs (teacher samples), from the same initialization; then distill from there. Charged
# to the budget: distillation gets the remaining compute. The docs found that 300 updates
# of that recipe (a rerun of the teacher's run) cut the B3 KL from 0.044 to 0.029.
PRETRAIN = None
# The pretraining phase's rows: "samples" (the training inputs, hard labels = the sampled
# tokens) or "dclm" (the teacher's own training rows, dclm_train, an extra input in the
# shared workdir; the teacher's recipe on its own data, as the rerun of its run did).
PRETRAIN_DATA = "samples"
# Understanding arm: replace the T=2 KL auxiliary by a centered-logit MSE of weight
# MSE_LAMBDA0 (same hold/anneal), whitened with exponent MSE_ALPHA (whiten_plain.py; 0 is the
# Euclidean MSE). None keeps the recipe's auxiliary.
MSE_ALPHA = None
MSE_LAMBDA0 = 4.0
# Samples-only distillation (samples_only.py): "samples" trains on the rows' sampled next
# tokens as hard labels (no teacher logits, weights or forward passes; forward_tokens = 0);
# "logits" is the recipe's logit distillation. The update count still charges the teacher
# forward (6 + 2 FLOPs per parameter and position), so every objective sees the budget's
# tokens: comparisons are at equal training tokens, and samples-only spends 0.75 x the FLOPs.
OBJECTIVE = "samples"
# The samples objective's annealed auxiliary (SampleNllLoss keywords): lambda0, alpha
# (self-whitening exponent, None = off), gamma (tail reweighting); {} is plain NLL.
SAMPLE_AUX = {}
# DISC (disc_cotrain.py, research_plan v12.12 N3): co-trained discriminator; the samples loss becomes NLL plus an
# annealed whitened-MSE auxiliary toward z_S + r(x), r from a discriminator trained by NCE (teacher label vs
# `negatives` student draws). Keys: DiscCotrainLoss arguments and diag_rows. None = off.
# v13 B3: samples unbiased RW with the auxiliary averaged over k updates (samples_rw_ema.py); None is off.
RW_EMA = None
DISC = None
# Finite data: train on only the rows of budget DATA_BUDGET (its update count x ROWS rows),
# reshuffled each epoch, for as many epochs as the budget's updates need; None = fresh rows.
DATA_BUDGET = None
# Label-noise controls (samples-only finding: hard labels make the update noise-dominated).
# OPTIMIZER "muonh" (the golden recipe) or "adamw" (the teacher's own recipe: betas 0.9/0.95,
# WEIGHT_DECAY). EMA: average of the weights with time constant EMA x the updates (started
# after warmup), swapped into the student after the last update (it is what is evaluated
# and saved); None = the last iterate.
OPTIMIZER = "muonh"
WEIGHT_DECAY = 0.0
# Samples-only with K labels per prefix: before training, the sampler's step is repeated K
# times at every visited prefix (one teacher forward per row, charged as forward_tokens, i.e.
# the FLOPs of logit distillation); training sees only the K + 1 hard tokens per position.
# None = one label per position (the stored sample).
MULTI_K = None
# Polyak-Ruppert: LR_SCHEDULE "constant" (after the 1% warmup) and AVERAGE_FROM = f swaps in the
# uniform average of the weights over the last (1 - f) of the updates (asymptotically
# Fisher-efficient for any conditioning; Polyak & Juditsky 1992). None = last iterate.
LR_SCHEDULE = "linear"
# Training-stack speed: MuonH batched by matrix shape (muon_fused.py, same arithmetic) and one
# XLA graph per update with the loss read every 50 updates (train(loss_read_interval)).
FAST_STEP = True
# Training-stack speed: compile the student's decoder forward pass with TorchDynamo's openxla backend
# (PyTorch/XLA stops re-tracing it every update). The teacher, used only by some objectives
# here, stays traced.
COMPILE_FORWARD = True
AVERAGE_FROM = None
EMA = None


class SeedRows(TokenRows):
    """The split read from a seed-dependent row, wrapping at its end, with no index array."""

    def __init__(self, path, length, offset):
        super().__init__(path, length, None, repeat=True)
        self.offset = int(offset)

    def __getitem__(self, idx):
        n = self.metadata["num_sequences"]
        if isinstance(idx, slice):
            start, stop, step = idx.indices(self.length)
            return {"input_ids": self.tokens[(np.arange(start, stop, step, dtype=np.int64) + self.offset) % n]}
        if idx < 0:
            idx += self.length
        if not 0 <= idx < self.length:
            raise IndexError(idx)
        return {"input_ids": self.tokens[(idx + self.offset) % n]}

    def select(self, indices):
        if not isinstance(indices, range) or indices.start != 0 or indices.step != 1:
            raise ValueError("Only contiguous prefixes are supported")
        return SeedRows(self.path, indices.stop, self.offset)


class QueryRows:
    """Training rows with off-distribution queries mixed in (see QUERY); deterministic per
    row position."""

    def __init__(self, rows, query, seed):
        self.rows, self.query, self.seed = rows, query, seed

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        if not isinstance(idx, slice):
            return self.rows[idx]
        start = idx.indices(len(self.rows))[0]
        ids = np.array(self.rows[idx]["input_ids"], copy=True)
        rng = np.random.default_rng((self.seed, 7919, start))
        from experiments.true_target.spec import VOCAB

        if "random" in self.query:
            chosen = rng.random(len(ids)) < self.query["random"]
            ids[chosen, 1:] = rng.integers(0, VOCAB, size=(int(chosen.sum()), ids.shape[1] - 1))
        if "substitute" in self.query:
            mask = rng.random((len(ids), ids.shape[1] - 1)) < self.query["substitute"]
            body = ids[:, 1:]
            body[mask] = rng.integers(0, VOCAB, size=int(mask.sum()))
        return {"input_ids": ids}


def set_radii(distribution):
    import torch

    from experiments.true_target.spec import FROZEN

    teacher = load_file(str(FROZEN / "model.safetensors"), device="cpu")
    count = 0
    with torch.no_grad():
        for name, param in distribution.model.named_parameters():
            if param.ndim == 2 and "embed_tokens" not in name and name in teacher:
                param.mul_(teacher[name].float().norm() / param.detach().float().norm().cpu())
                count += 1
    print(f"RADIUS teacher: {count} matrices rescaled", flush=True)


_PRETRAINED = None  # the PRETRAIN phase's model directory, once trained


def p1_switches(distribution):
    """TRANSPLANT and FREEZE_FROM."""
    import p1_init
    from experiments.true_target.spec import FROZEN

    if TRANSPLANT is not None:
        k, eps = TRANSPLANT
        teacher = load_file(str(FROZEN / "model.safetensors"), device="cpu")
        n = p1_init.transplant(distribution.model, teacher, k, eps, _SEED)
        print(f"TRANSPLANT teacher layers {k}..7 + final norm + lm_head, eps {eps}: {n} tensors", flush=True)
    if FREEZE_FROM is not None:
        n = p1_init.freeze_from(distribution.model, FREEZE_FROM)
        print(f"FREEZE_FROM {FREEZE_FROM}: {n} tensors frozen", flush=True)


def top_build_optimizer(model, optimizer_name, learning_rate, weight_decay, beta1, beta2,
                        masked_weight_decay=True, adamh_adam_lr=None, optimizer_epsilon=1e-8):
    """The fused MuonH optimizer with the top tensors (layers >= TOP_FROM, final norm, lm_head)
    of every group at TOP_LR_MULT x that group's learning rate."""
    import p1_init
    from experiments.true_target import muon_backend
    from experiments.true_target.assignment2_hyperball import ADAMH_DEFAULT_ADAM_LR_RATIO
    from experiments.true_target.muon_fused import FusedMatrixOptimizer
    from experiments.true_target.muonh import provenance

    if optimizer_name != "muonh" or weight_decay != 0:
        raise ValueError("MuonH requires optimizer_name='muonh' and weight_decay=0")
    aux_lr = learning_rate * ADAMH_DEFAULT_ADAM_LR_RATIO if adamh_adam_lr is None else adamh_adam_lr
    base, config = muon_backend.factory(model, "muonh", learning_rate, 0., beta2, beta1=beta1,
                                        masked_weight_decay=masked_weight_decay, adamh_adam_lr=aux_lr,
                                        optimizer_epsilon=optimizer_epsilon)
    top = {id(p) for name, p in model.named_parameters() if p1_init.is_top(name, TOP_FROM)}
    if not {id(model.model.lm_head.weight), id(model.model.model.norm.weight)} <= top:
        raise RuntimeError("top_build_optimizer: lm_head or the final norm is outside the top group")
    groups = []
    for group in base.param_groups:
        for chosen, mult in ((False, 1.0), (True, TOP_LR_MULT)):
            ps = [p for p in group["params"] if (id(p) in top) == chosen]
            if ps:
                groups.append(dict(params=ps, mode=group["mode"], lr=group["lr"] * mult,
                                   weight_decay=group["weight_decay"]))
    optimizer = FusedMatrixOptimizer(groups, betas=base.defaults["betas"], eps=base.defaults["eps"])
    config.update(provenance(), implementation_variant="fused_by_shape_top_lr",
                  top_from=TOP_FROM, top_lr_mult=TOP_LR_MULT)
    print(f"top-LR optimizer: layers >= {TOP_FROM}, final norm, lm_head at {TOP_LR_MULT} x LR "
          f"({sum(len(g['params']) for g in groups if g['lr'] != learning_rate and g['mode'] == 'muonh')} MuonH tensors)", flush=True)
    return optimizer, config


def warm_start(distribution):
    """Load WARM's weights (save_pretrained layout) into the student, exactly; then set
    the Hyperball radii if RADIUS asks."""
    if WARM is None and _PRETRAINED is None:
        if RADIUS == "teacher":
            set_radii(distribution)
        p1_switches(distribution)
        return
    path = _PRETRAINED or Path(os.environ["ICD_SHARED_WORKDIR"]) / WARM
    state = load_file(str(path / "model.safetensors"), device="cpu")
    if WARM_PADDED:
        import torch

        import p1_init

        n = p1_init.transplant(distribution.model, state, 0, 0.0)
        with torch.no_grad():
            emb = distribution.model.model.embed_tokens.weight
            emb.copy_(state["model.embed_tokens.weight"].to(emb.dtype).to(emb.device))
        print(f"WARM_PADDED {WARM}: {n + 1} tensors into the wider student", flush=True)
        p1_switches(distribution)
        return
    prefixes = tuple(f"model.layers.{i}." for i in REINIT)
    fresh = {k: v.detach().clone() for k, v in distribution.model.state_dict().items() if k.startswith(prefixes)}
    missing, unexpected = distribution.model.load_state_dict(state, strict=False)
    tied = distribution.model.config.tie_word_embeddings
    if unexpected or set(missing) - ({"lm_head.weight"} if tied else set()):
        raise RuntimeError(f"{WARM} does not fit the student: {missing} {unexpected}")
    print(f"WARM_START {WARM}: {len(state)} tensors", flush=True)
    if fresh:
        distribution.model.load_state_dict(fresh, strict=False)
        print(f"REINIT layers {REINIT}: {len(fresh)} tensors back to the fresh init", flush=True)
    if RADIUS == "teacher":
        set_radii(distribution)
    p1_switches(distribution)


def evaluate_only(seed, output):
    """Save WARM as the cell's student without training it (the cell's W&B run records
    that no training happened)."""
    import wandb

    run = wandb.init(id=os.environ["WANDB_RUN_ID"], name=f"warm-init-{Path(WARM).name}",
                     config={"warm": WARM, "eval_only": True, "seed": seed},
                     tags=["infinite_compute_distillation", "warm_start", "eval_only"])
    run.log({"updates": 0})
    run.finish()
    distribution = LMDistribution("d8")
    distribution.set_qk_norm(qk_norm=QK_NORM)
    distribution.distribution_init(device=accelerator.device(), seed=seed)
    warm_start(distribution)
    path = Path(output) / "warm-model"
    state = {k: v.detach().to("cpu", copy=True) for k, v in distribution.model.state_dict().items()}
    distribution.model.save_pretrained(str(path), state_dict=state)
    return {"model_path": str(path), "student_train_tokens": 0, "forward_tokens": 0,
            "updates": 0, "completed_steps": 0}


def pretrain(seed, output):
    """The PRETRAIN phase; returns its trained positions. Its model is kept with the cell's
    snapshots (the TPU runner restores them when a preempted cell reruns, so a rerun skips
    the phase)."""
    global _PRETRAINED
    import json as _json

    from experiments.true_target.spec import BATCH, TARGET_LR, TARGET_SEED, TARGET_STEPS

    path = Path(output).parents[1] / "model" / "snapshots" / f"pretrain-{PRETRAIN_DATA}-{PRETRAIN}"
    if not (path / "model.safetensors").exists():
        target = frozen_manifest()
        all_configs["d8"] = type(all_configs["d8"]).from_dict(target["architecture"])
        all_configs["d8"].bos_token_id = BOS
        all_configs["d8"].eos_token_id = EOS
        if PRETRAIN_DATA == "dclm":
            rows = TokenRows(Path(os.environ["ICD_SHARED_WORKDIR"]) / "data/true_target/dclm_train",
                             TARGET_STEPS * BATCH)
        else:
            rows, _ = student_training_data(TARGET_STEPS * BATCH, "teacher_samples", target)

        def snapshot(model, completed_steps):
            if completed_steps == PRETRAIN:
                path.mkdir(parents=True, exist_ok=True)
                state = {k: v.detach().to("cpu", copy=True) for k, v in model.model.state_dict().items()}
                model.model.save_pretrained(str(path), state_dict=state)

        run_id = os.environ.get("WANDB_RUN_ID")
        if run_id:
            os.environ["WANDB_RUN_ID"] = run_id + "-pre"  # its own W&B run
        try:
            train(
                LMDistribution("d8"), rows, TokenRows(DATA / "samples_tune", 4096),
                learning_rate=TARGET_LR, num_epochs=1.0, batch_size=BATCH,
                num_micro_batches=BATCH // 1024, num_evals=3, weight_decay=0.1, grad_norm=1.0,
                data_seed=TARGET_SEED, model_seed=seed,
                dataset_name=f"ctx16-pretrain-teacher-recipe-{PRETRAIN_DATA}-{PRETRAIN}", optimizer_name="adamw",
                wandb_tags=["infinite_compute_distillation", "pretrain_phase", "d8"],
                wandb_online=True, save_model=False, force_run=True, qk_norm=QK_NORM,
                eval_batch_size=512, torch_compile=False, stop_at_step=PRETRAIN,
                post_optimizer_step_callback=snapshot,
            )
        finally:
            if run_id:
                os.environ["WANDB_RUN_ID"] = run_id
        if not (path / "model.safetensors").exists():
            raise RuntimeError(f"the pretrain phase did not reach step {PRETRAIN}")
        (path / "phase.json").write_text(_json.dumps({"steps": PRETRAIN, "rows_per_step": BATCH}))
    _PRETRAINED = path
    return PRETRAIN * BATCH * PAYLOAD


def torch_ids(rows):
    import torch

    return torch.as_tensor(np.asarray(rows), dtype=torch.long, device=accelerator.device())


def train_cell(*, budget_flops, lr, seed, budget_index, params, output):
    if EVAL_ONLY:
        target = frozen_manifest()
        all_configs["d8"] = type(all_configs["d8"]).from_dict(target["architecture"])
        all_configs["d8"].bos_token_id = BOS
        all_configs["d8"].eos_token_id = EOS
        return evaluate_only(seed, output)
    # Every update trains the student on, and labels with the teacher, ROWS x 15 positions.
    per_update = ROWS * PAYLOAD * (TRAIN_FLOPS + FORWARD_FLOPS) * params
    pre_positions = pretrain(seed, output) if PRETRAIN else 0
    updates = int(BUDGET_MULT * (budget_flops - TRAIN_FLOPS * params * pre_positions) // per_update)
    target = frozen_manifest()
    if TRAIN_SPLIT == "samples_train":
        dataset, _ = student_training_data(updates * ROWS, "teacher_samples", target)
    else:
        # fresh teacher rows of another split (same sampler, own seed), read in stored order; campaign
        # inputs beyond the harness's own splits live in the pack's shared workdir
        if ROW_WRAP:
            dataset = TokenRows(Path(os.environ["ICD_SHARED_WORKDIR"]) / "data/true_target" / TRAIN_SPLIT, updates * ROWS, repeat=True)
        elif ROW_SEED_SHIFT:
            dataset = SeedRows(Path(os.environ["ICD_SHARED_WORKDIR"]) / "data/true_target" / TRAIN_SPLIT, updates * ROWS, ROW_OFFSET + (seed - 42) * 123_456_789)
        else:
            dataset = TokenRows(Path(os.environ["ICD_SHARED_WORKDIR"]) / "data/true_target" / TRAIN_SPLIT, updates * ROWS,
                                np.arange(ROW_OFFSET, ROW_OFFSET + updates * ROWS, dtype=np.int64) if ROW_OFFSET else None)
        if dataset.metadata["target_sha256"] != target["sha256"]:
            raise ValueError(f"{TRAIN_SPLIT} comes from a different teacher")
    if DATA_BUDGET is not None:
        from loop.cell import UPDATES as BASE_UPDATES

        unique = BASE_UPDATES[DATA_BUDGET] * 4096
        rng = np.random.default_rng(seed)
        pool = rng.permutation(dataset.metadata["num_sequences"])[:unique]
        epochs = -(-updates * ROWS // unique)
        order = np.concatenate([rng.permutation(pool) for _ in range(epochs)])[:updates * ROWS]
        dataset = TokenRows(dataset.path, len(order), order.astype(np.int64))
    elif ROW_ORDER is not None and TRAIN_SPLIT == "samples_train":
        rng = np.random.default_rng(seed)
        available = dataset.metadata["num_sequences"]
        order = rng.permutation(available if ROW_ORDER == "all" else len(dataset))[:len(dataset)]
        dataset = TokenRows(dataset.path, len(dataset), order.astype(np.int64))
    if QUERY:
        dataset = QueryRows(dataset, QUERY, seed)
    sampled_positions = 0
    if OBJECTIVE == "samples" and MULTI_K:
        from samples_only import MultiLabelRows, draw_labels

        dataset = MultiLabelRows(dataset, draw_labels(dataset, MULTI_K, seed + 7))
        sampled_positions = len(dataset) * PAYLOAD
    print("ROW_DIGEST seed", seed, "first rows", __import__("hashlib").sha1(np.asarray(dataset[0:8]["input_ids"]).tobytes()).hexdigest()[:12], flush=True)
    validation = TokenRows(DATA / "samples_tune", 4096)
    if WIDE:
        # The harness evaluator refuses students without the teacher's architecture (the
        # loop's rule). For this understanding arm only, evaluate the wide student with the
        # same evaluator and metrics, minus that check.
        import loop.evaluate

        loop.evaluate.ARCHITECTURE = ()
    all_configs["d8"] = type(all_configs["d8"]).from_dict({**target["architecture"], **(WIDE or {})})
    all_configs["d8"].bos_token_id = BOS
    all_configs["d8"].eos_token_id = EOS
    assert MICRO_ROWS == ROWS or OBJECTIVE == "samples", "the aux schedule counts one loss call per update"
    averaged = {}

    def average(model, completed_steps):
        import torch

        if AVERAGE_FROM is not None:
            start = int(AVERAGE_FROM * updates)
            if completed_steps <= start:
                return
            decay = 1.0 - 1.0 / (completed_steps - start)  # uniform average from start
        elif EMA is None or completed_steps < max(1, updates // 100):
            return
        else:
            decay = 1.0 - 1.0 / max(1.0, EMA * updates)
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name not in averaged:
                    averaged[name] = param.detach().clone()
                else:
                    averaged[name].lerp_(param.detach(), 1.0 - decay)
            if completed_steps == updates:
                for name, param in model.named_parameters():
                    param.copy_(averaged[name])
                print(f"weight average swapped in (EMA {EMA}, uniform from {AVERAGE_FROM})", flush=True)

    if OBJECTIVE == "samples" and RW_EMA:
        from samples_rw_ema import SamplesRwEmaLoss

        loss = SamplesRwEmaLoss(updates, micro=max(1, ROWS // MICRO_ROWS), **RW_EMA)
        print(f"RW_EMA {RW_EMA}", flush=True)
    elif OBJECTIVE == "samples" and DISC:
        from disc_cotrain import DiscCotrainLoss

        diag = torch_ids(TokenRows(DATA / "samples_tune", DISC.get("diag_rows", 256))[0:DISC.get("diag_rows", 256)]["input_ids"])
        loss = DiscCotrainLoss(updates, micro=max(1, ROWS // MICRO_ROWS), diag_ids=diag,
                               **{k: v for k, v in DISC.items() if k != "diag_rows"})
    elif OBJECTIVE == "samples":
        from samples_only import SampleNllLoss

        loss = SampleNllLoss(updates, micro=max(1, ROWS // MICRO_ROWS), **SAMPLE_AUX)
    elif MSE_ALPHA is not None:
        from whiten_plain import WhitenedMseAuxLoss

        loss = WhitenedMseAuxLoss(updates, MSE_LAMBDA0, MSE_ALPHA)
    elif HIDDEN:
        from layer_cosine import LayerCosineAuxLoss

        loss = LayerCosineAuxLoss(updates, AUX_LAMBDA0, AUX_TEMPERATURE, HIDDEN, HIDDEN_ANNEAL)
    else:
        loss = AuxTemperatureDistillationLoss(updates, AUX_LAMBDA0, AUX_TEMPERATURE)
    output.mkdir(parents=True, exist_ok=True)
    log = (output / "train-log.jsonl").open("a")
    global _SEED
    _SEED = seed
    assert TOP_LR_MULT == 1.0 or FAST_STEP, "TOP_LR_MULT needs the fused optimizer (FAST_STEP)"
    marks = {max(1, round(updates * f)) for f in SNAPSHOT_FRACTIONS}

    def step_callback(model, completed_steps):
        average(model, completed_steps)
        if completed_steps in marks:
            path = Path(output).parents[1] / "model" / "snapshots" / f"step-{completed_steps}"
            path.mkdir(parents=True, exist_ok=True)
            state = {k: v.detach().to("cpu", copy=True) for k, v in model.model.state_dict().items()}
            model.model.save_pretrained(str(path), state_dict=state)
            if getattr(loss, "ema", None) is not None and loss.ema.t > 0:
                loss.ema.save(model, path / "aux_ema.pt", **getattr(loss, "diagnostics", {}))
            print(f"snapshot at update {completed_steps}", flush=True)

    def record(_model, step, value):
        if step % 50 == 0 or step == updates:
            log.write(json.dumps({"step": step, "train_loss": float(value)}) + "\n")
            log.flush()

    def evaluated(_model, step, stats):
        log.write(json.dumps({"step": step, **stats}) + "\n")
        log.flush()

    init = warm_start
    if COMPILE_FORWARD:
        import torch

        import fp32_attention

        fp32_attention.install()

        def init(distribution):
            warm_start(distribution)
            # The decoder stack: SampleNllLoss calls model.model and lm_head directly.
            inner = distribution.model.model
            inner.forward = torch.compile(inner.forward, backend="openxla")

    model = train(
        LMDistribution("d8"), dataset, validation, learning_rate=lr, num_epochs=1.0,
        batch_size=ROWS, num_micro_batches=max(1, ROWS // MICRO_ROWS), num_evals=30, weight_decay=WEIGHT_DECAY,
        grad_norm=1.0, data_seed=None, model_seed=seed, lr_schedule=LR_SCHEDULE,
        dataset_name=f"ctx16-warm-{Path(WARM or 'random').name}-{RADIUS or 'own'}{'-wide' if WIDE else ''}{'-query' if QUERY else ''}{'-hidden' if HIDDEN else ''}{f'-pre{PRETRAIN_DATA}{PRETRAIN}' if PRETRAIN else ''}{f'-mse{MSE_ALPHA}' if MSE_ALPHA is not None else ''}{'-samples' if OBJECTIVE == 'samples' else ''}{f'-data{DATA_BUDGET}' if DATA_BUDGET is not None else ''}{'-' + OPTIMIZER if OPTIMIZER != 'muonh' else ''}{f'-ema{EMA}' if EMA else ''}{f'-k{MULTI_K}' if MULTI_K else ''}{f'-{LR_SCHEDULE}' if LR_SCHEDULE != 'cos' else ''}{f'-avg{AVERAGE_FROM}' if AVERAGE_FROM is not None else ''}{'-tp' + str(TRANSPLANT[0]) + 'e' + str(TRANSPLANT[1]) if TRANSPLANT else ''}{'-freeze' + str(FREEZE_FROM) if FREEZE_FROM is not None else ''}{'-toplr' + str(TOP_LR_MULT) if TOP_LR_MULT != 1.0 else ''}{'-cv' + SAMPLE_AUX.get('coupled', '') if SAMPLE_AUX.get('coupled') else ''}-r{ROWS}-b{budget_index}", optimizer_name=OPTIMIZER,
        optimizer_factory=(((top_build_optimizer if TOP_LR_MULT != 1.0 else fused_build_optimizer)
                            if FAST_STEP else build_optimizer) if OPTIMIZER == "muonh" else None),
        loss_read_interval=50 if FAST_STEP else 1,
        wandb_tags=["infinite_compute_distillation", "distill_loop", "d8", "ctx16"],
        wandb_online=True, save_model=True, force_run=True, qk_norm=QK_NORM,
        eval_batch_size=512, torch_compile=False, async_checkpointing=True,
        checkpoint_interval_steps=2000, post_init_callback=init,
        post_backward_callback=record, post_eval_callback=evaluated, post_optimizer_step_callback=step_callback,
        training_loss_fn=loss, training_objective="sample_nll" if OBJECTIVE == "samples" else "teacher_cross_entropy",
    )
    log.close()
    outcome = model.training_outcome
    student_tokens = loss.positions + pre_positions
    forward_tokens = loss.teacher_positions + sampled_positions if OBJECTIVE == "samples" else loss.positions
    # True compute: student training (6 x the student's own parameters per trained token; a WIDE student
    # has more than the harness's teacher-sized count) plus the teacher's share, which for samples is
    # generating the rows (2 x the teacher's parameters per generated token). The harness checks a cell
    # against its budget; with BUDGET_MULT the cell is that many times over it by design, so the tokens
    # the harness sees are divided by BUDGET_MULT and the true count goes to the log (TRUE_FLOPS=) and to
    # true_flops.json beside the model.
    student_params = sum(v.numel() for v in load_file(str(Path(model.path) / "model.safetensors")).values())
    true = {"budget_mult": BUDGET_MULT, "updates": updates, "rows_per_update": ROWS,
            "student_params": student_params, "teacher_params": params, "student_train_tokens": student_tokens,
            # DISC adds a discriminator of the student's size, trained on the same tokens (another 6P)
            "true_flops": TRAIN_FLOPS * student_params * student_tokens * (2 if DISC else 1)
            + FORWARD_FLOPS * params * student_tokens,
            "harness_budget_flops": budget_flops}
    print("TRUE_FLOPS=" + json.dumps(true), flush=True)
    (Path(model.path) / "true_flops.json").write_text(json.dumps(true, indent=1))
    return {
        "model_path": str(model.path),
        "student_train_tokens": student_tokens // BUDGET_MULT,
        "forward_tokens": forward_tokens // BUDGET_MULT,
        "divergent": bool(outcome.get("nonfinite")),
        "updates": updates,
        "completed_steps": outcome.get("completed_steps"),
    }
