"""Explainability (SHAP, permutation importance, M4 gate weights) and subgroup fairness."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import shap
import torch
from sklearn.inspection import permutation_importance

from src.metrics import compute_classification_metrics


def compute_shap_and_permutation(
    estimator: Any,
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: list[str],
    is_classification: bool = True,
    seed: int = 42,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Compute SHAP mean |value| and permutation importance on the held-out test set."""
    # TreeExplainer for tree ensembles; Kernel/Linear fallback otherwise
    explainer = shap.TreeExplainer(estimator)
    shap_vals = explainer.shap_values(X_test)

    if isinstance(shap_vals, list):
        # Multiclass list of (N, F)
        mean_abs_shap = np.mean([np.mean(np.abs(sv), axis=0) for sv in shap_vals], axis=0)
        shap_matrix = shap_vals[0]
    elif shap_vals.ndim == 3:
        # (N, F, C) in newer shap/xgboost
        mean_abs_shap = np.mean(np.abs(shap_vals), axis=(0, 2))
        shap_matrix = shap_vals[:, :, 0]
    else:
        mean_abs_shap = np.mean(np.abs(shap_vals), axis=0)
        shap_matrix = shap_vals

    scoring = "f1_macro" if is_classification else "neg_root_mean_squared_error"
    perm = permutation_importance(
        estimator, X_test, y_test, n_repeats=10, random_state=seed, scoring=scoring, n_jobs=1
    )

    df_imp = pd.DataFrame(
        {
            "feature": feature_names,
            "mean_abs_shap": mean_abs_shap,
            "perm_importance_mean": perm.importances_mean,
            "perm_importance_std": perm.importances_std,
        }
    ).sort_values("mean_abs_shap", ascending=False, ignore_index=True)

    return df_imp, shap_matrix


def extract_m4_gate_importance(
    model: torch.nn.Module,
    X_test_static: np.ndarray,
    seq_test: np.ndarray | None,
    static_feature_names: list[str],
) -> pd.DataFrame | None:
    """Extract average learned gate attention weights from M4 HybridStaticTemporalNet."""
    if not getattr(model, "use_feature_gate", False):
        return None
    model.eval()
    with torch.no_grad():
        sx = torch.tensor(X_test_static, dtype=torch.float32)
        qx = torch.tensor(seq_test, dtype=torch.float32) if seq_test is not None else None
        _, gates = model(sx, qx, return_gate=True)
        gate_np = gates.numpy()
    df_gate = pd.DataFrame(
        {
            "feature": static_feature_names,
            "mean_gate_weight": np.mean(gate_np, axis=0),
            "std_gate_weight": np.std(gate_np, axis=0),
        }
    ).sort_values("mean_gate_weight", ascending=False, ignore_index=True)
    return df_gate


def compute_subgroup_fairness(
    df_test_raw: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None,
    subgroup_cols: list[str],
) -> pd.DataFrame:
    """Evaluate classification metrics separately across demographic/school subgroups."""
    rows: list[dict[str, Any]] = []
    for col in subgroup_cols:
        if col not in df_test_raw.columns:
            continue
        vals = df_test_raw[col].astype(str).to_numpy()
        for grp in sorted(np.unique(vals)):
            mask = vals == grp
            if int(np.sum(mask)) < 5:
                continue
            yp_sub = y_prob[mask] if y_prob is not None else None
            m = compute_classification_metrics(y_true[mask], y_pred[mask], yp_sub)
            rows.append(
                {
                    "attribute": col,
                    "subgroup": grp,
                    "count": int(np.sum(mask)),
                    "accuracy": m["accuracy"],
                    "balanced_accuracy": m["balanced_accuracy"],
                    "macro_f1": m["macro_f1"],
                    "mcc": m["mcc"],
                }
            )
    return pd.DataFrame(rows)
