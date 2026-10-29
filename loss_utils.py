import math

import torch
from torch.nn import functional as F
from tqdm import tqdm

import accelerator


def target_token_log_probs_from_logits(logits, input_ids):
    shift_logits = logits[..., :-1, :].contiguous().float()
    shift_labels = input_ids[..., 1:].contiguous()
    log_probs = F.log_softmax(shift_logits, dim=-1)
    return log_probs.gather(-1, shift_labels.unsqueeze(-1)).squeeze(-1)


def sequence_log_probs_from_logits(logits, input_ids):
    return target_token_log_probs_from_logits(logits, input_ids).sum(dim=-1)


def next_token_loss_from_sequence_log_probs(sequence_log_probs, sequence_length):
    return -sequence_log_probs.mean() / (sequence_length - 1)


def evaluate_target_token_log_probs_fn(
    target_token_log_probs_fn,
    batches,
    device=None,
    show_progress=False,
    desc="Evaluating",
    leave=False,
):
    iterator = tqdm(batches, desc=desc, leave=leave) if show_progress else batches
    total_loss = 0.0
    total_sequences = 0

    device = device or accelerator.device()
    with torch.no_grad():
        for input_ids in iterator:
            input_ids = input_ids.to(device)
            token_log_probs = target_token_log_probs_fn(input_ids)
            total_loss += (
                -token_log_probs.sum() / (input_ids.shape[1] - 1)
            ).item()
            total_sequences += input_ids.shape[0]

    if total_sequences == 0:
        raise ValueError("Cannot evaluate loss on an empty batch iterator.")
    return total_loss / total_sequences


def evaluate_sequence_log_prob_fn(
    sequence_log_prob_fn,
    batches,
    device=None,
    show_progress=False,
    desc="Evaluating",
    leave=False,
):
    iterator = tqdm(batches, desc=desc, leave=leave) if show_progress else batches
    total_loss = 0.0
    total_sequences = 0

    device = device or accelerator.device()
    with torch.no_grad():
        for input_ids in iterator:
            input_ids = input_ids.to(device)
            sequence_log_probs = sequence_log_prob_fn(input_ids)
            total_loss += (
                -sequence_log_probs.sum() / (input_ids.shape[1] - 1)
            ).item()
            total_sequences += input_ids.shape[0]

    if total_sequences == 0:
        raise ValueError("Cannot evaluate loss on an empty batch iterator.")
    return total_loss / total_sequences


def evaluate_causal_lm_loss(
    model,
    batches,
    device=None,
    show_progress=False,
    desc="Evaluating",
    leave=False,
):
    def target_token_log_probs_fn(input_ids):
        logits = model(input_ids=input_ids).logits
        return target_token_log_probs_from_logits(logits, input_ids)

    return evaluate_target_token_log_probs_fn(
        target_token_log_probs_fn,
        batches,
        device=device,
        show_progress=show_progress,
        desc=desc,
        leave=leave,
    )


def evaluate_causal_lm_ensemble_loss(
    models,
    batches,
    device=None,
    show_progress=False,
    desc="Evaluating ensemble",
    leave=False,
):
    models = list(models)
    if not models:
        raise ValueError("Cannot evaluate an ensemble with no models.")
    log_num_models = math.log(len(models))

    def target_token_log_probs_fn(input_ids):
        member_log_probs = []
        for model in models:
            logits = model(input_ids=input_ids).logits
            member_log_probs.append(target_token_log_probs_from_logits(logits, input_ids))
        if len(member_log_probs) == 1:
            return member_log_probs[0]
        return torch.logsumexp(torch.stack(member_log_probs, dim=0), dim=0) - log_num_models

    return evaluate_target_token_log_probs_fn(
        target_token_log_probs_fn,
        batches,
        device=device,
        show_progress=show_progress,
        desc=desc,
        leave=leave,
    )
