"""Evaluation metrics, probability calibration error, bootstrap CIs, and Wilcoxon-Holm tests."""

from __future__ import annotations

import numpy as np
from scipy.stats import wilcoxon
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)


def expected_calibration_error(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """Compute multiclass top-label Expected Calibration Error (ECE)."""
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == y_true).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        mask = (confidences > lo) & (confidences <= hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(accuracies[mask])) - float(np.mean(confidences[mask])))
    return float(ece)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute full suite of classification metrics for binary or multiclass tasks."""
    metrics: dict[str, float] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "kappa": float(cohen_kappa_score(y_true, y_pred)),
    }
    if y_prob is not None:
        try:
            n_classes = y_prob.shape[1]
            if n_classes == 2:
                metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob[:, 1]))
            else:
                metrics["roc_auc"] = float(
                    roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro")
                )
        except ValueError:
            metrics["roc_auc"] = float("nan")
        metrics["ece"] = expected_calibration_error(y_true, y_prob)
    else:
        metrics["roc_auc"] = float("nan")
        metrics["ece"] = float("nan")
    return metrics


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MAE, RMSE, and R2 for regression tasks."""
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def compute_confusion(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    """Return confusion matrix with fixed class label indices."""
    return confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))


def bootstrap_ci(
    values: np.ndarray, n_boot: int = 1000, alpha: float = 0.05, seed: int = 42
) -> tuple[float, float, float]:
    """Compute mean and 95% percentile bootstrap confidence interval."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        sample = rng.choice(arr, size=len(arr), replace=True)
        means[i] = np.mean(sample)
    lo = float(np.percentile(means, 100 * (alpha / 2)))
    hi = float(np.percentile(means, 100 * (1 - alpha / 2)))
    return float(np.mean(arr)), lo, hi


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Apply Holm step-down adjustment to a list of p-values."""
    m = len(p_values)
    order = np.argsort(p_values)
    adjusted = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, p_values[idx] * (m - rank))
        running_max = max(running_max, adj)
        adjusted[idx] = running_max
    return adjusted.tolist()


def pairwise_wilcoxon_holm(
    scores_by_model: dict[str, list[float]],
    reference_model: str,
) -> list[dict[str, float | str | bool]]:
    """Run paired Wilcoxon signed-rank tests against reference_model with Holm correction."""
    ref = np.asarray(scores_by_model[reference_model], dtype=np.float64)
    others = [m for m in scores_by_model if m != reference_model]
    raw_p: list[float] = []
    stats: list[float] = []
    diffs: list[float] = []

    for m in others:
        cur = np.asarray(scores_by_model[m], dtype=np.float64)
        diff = ref - cur
        diffs.append(float(np.mean(diff)))
        if np.allclose(diff, 0.0):
            stats.append(0.0)
            raw_p.append(1.0)
        else:
            res = wilcoxon(ref, cur, zero_method="wilcox", alternative="two-sided")
            stats.append(float(res.statistic))
            raw_p.append(float(res.pvalue))

    adj_p = holm_bonferroni(raw_p)
    rows: list[dict[str, float | str | bool]] = []
    for m, d, st, rp, ap in zip(others, diffs, stats, raw_p, adj_p):
        rows.append(
            {
                "reference_model": reference_model,
                "compared_model": m,
                "mean_diff_ref_minus_other": d,
                "wilcoxon_stat": st,
                "p_raw": rp,
                "p_holm": ap,
                "significant_0_05": bool(ap < 0.05),
            }
        )
    return rows
