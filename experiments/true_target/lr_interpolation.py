"""Bracketed LR estimates; the independent test split never selects the LR."""
import numpy as np


def interpolate_lr(group):
    """Fit three neighbors in log LR and evaluate all metrics at the tune vertex.

    This estimates an untrained model's loss. It does not extrapolate beyond the
    observed LR bracket or assign the measured models' sampling SE to the estimate.
    Endpoint minima and invalid quadratics retain the best measured run instead.
    """
    if not group:
        raise ValueError("Cannot interpolate an empty LR sweep")
    group = sorted(group, key=lambda row: row["lr"])
    lrs = np.asarray([row["lr"] for row in group], dtype=float)
    tune = np.asarray([row["final_validation_nll"] for row in group], dtype=float)
    if (not np.all(np.isfinite(lrs)) or np.any(lrs <= 0)
            or np.any(np.diff(lrs) <= 0) or not np.all(np.isfinite(tune))):
        raise ValueError("LRs must be finite, positive and distinct; tune loss must be finite")
    if len({row["predicted_tokens"] for row in group}) != 1:
        raise ValueError("An LR sweep must have a single training horizon")
    index = int(np.argmin(tune))
    chosen = group[index]
    estimate = dict(predicted_tokens=chosen["predicted_tokens"], method="discrete",
                    status="unbracketed_minimum", lr=float(chosen["lr"]),
                    observed_lr=float(chosen["lr"]), tune_nll=float(tune[index]),
                    test_nll=float(chosen["test"]["nll"]["mean"]),
                    conditional_kl=float(chosen["test"]["conditional_kl"]["mean"]),
                    source_lrs=[float(chosen["lr"])], source_runs=[chosen["name"]])
    if index == 0 or index == len(group) - 1:
        return estimate
    neighbors = group[index - 1:index + 2]
    center = float(chosen["lr"])
    log_lrs = np.log(np.asarray([row["lr"] for row in neighbors]) / center)
    metrics = {
        "tune_nll": [row["final_validation_nll"] for row in neighbors],
        "test_nll": [row["test"]["nll"]["mean"] for row in neighbors],
        "conditional_kl": [row["test"]["conditional_kl"]["mean"] for row in neighbors],
    }
    coefficients = {key: np.polyfit(log_lrs, values, 2) for key, values in metrics.items()}
    a, b, _ = coefficients["tune_nll"]
    if a <= 0:
        estimate["status"] = "nonconvex_tune_quadratic"
        return estimate
    vertex = -b / (2 * a)
    if not log_lrs[0] < vertex < log_lrs[-1]:
        estimate["status"] = "vertex_outside_bracket"
        return estimate
    values = {key: float(np.polyval(poly, vertex)) for key, poly in coefficients.items()}
    if not all(np.isfinite(value) for value in values.values()) or values["conditional_kl"] < 0:
        raise ValueError("Invalid interpolated held-out metric")
    estimate.update(method="local_quadratic_log_lr", status="interpolated",
                    lr=float(center * np.exp(vertex)), center_lr=center,
                    source_lrs=[float(row["lr"]) for row in neighbors],
                    source_runs=[row["name"] for row in neighbors],
                    coefficients={key: poly.tolist() for key, poly in coefficients.items()}, **values)
    return estimate


def evaluate_lr_curve(estimate, lrs, metric="tune_nll"):
    """Evaluate a saved local quadratic inside its measured LR bracket only."""
    lrs = np.asarray(lrs, dtype=float)
    lo, hi = min(estimate["source_lrs"]), max(estimate["source_lrs"])
    if not np.all(np.isfinite(lrs)) or np.any(lrs < lo) or np.any(lrs > hi):
        raise ValueError("LR interpolation cannot extrapolate beyond its measured bracket")
    return np.polyval(estimate["coefficients"][metric], np.log(lrs / estimate["center_lr"]))
