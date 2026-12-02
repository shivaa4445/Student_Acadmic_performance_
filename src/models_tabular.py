"""Classical ML baselines with Optuna hyperparameter tuning."""

from __future__ import annotations

from typing import Any

import numpy as np
import optuna
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from xgboost import XGBClassifier, XGBRegressor

from src.metrics import compute_classification_metrics, compute_regression_metrics
from src.preprocessing import get_stratify_key

optuna.logging.set_verbosity(optuna.logging.WARNING)


def build_tabular_estimator(
    model_name: str,
    is_classification: bool,
    n_classes: int,
    params: dict[str, Any],
    seed: int,
) -> Any:
    """Instantiate baseline estimator given hyperparameters."""
    if model_name == "Linear_Logistic":
        if is_classification:
            return LogisticRegression(
                C=params.get("C", 1.0),
                class_weight="balanced",
                max_iter=1500,
                random_state=seed,
            )
        return Ridge(alpha=params.get("alpha", 1.0), random_state=seed)

    if model_name == "Decision_Tree":
        if is_classification:
            return DecisionTreeClassifier(
                max_depth=params.get("max_depth", 6),
                min_samples_leaf=params.get("min_samples_leaf", 3),
                class_weight="balanced",
                random_state=seed,
            )
        return DecisionTreeRegressor(
            max_depth=params.get("max_depth", 6),
            min_samples_leaf=params.get("min_samples_leaf", 3),
            random_state=seed,
        )

    if model_name == "KNN":
        if is_classification:
            return KNeighborsClassifier(
                n_neighbors=params.get("n_neighbors", 9),
                weights=params.get("weights", "distance"),
            )
        return KNeighborsRegressor(
            n_neighbors=params.get("n_neighbors", 9),
            weights=params.get("weights", "distance"),
        )

    if model_name == "SVM":
        if is_classification:
            return SVC(
                C=params.get("C", 1.0),
                gamma=params.get("gamma", "scale"),
                kernel="rbf",
                probability=True,
                class_weight="balanced",
                random_state=seed,
            )
        return SVR(
            C=params.get("C", 1.0),
            gamma=params.get("gamma", "scale"),
            kernel="rbf",
        )

    if model_name == "Random_Forest":
        if is_classification:
            return RandomForestClassifier(
                n_estimators=params.get("n_estimators", 250),
                max_depth=params.get("max_depth", None),
                min_samples_leaf=params.get("min_samples_leaf", 2),
                class_weight="balanced",
                n_jobs=1,
                random_state=seed,
            )
        return RandomForestRegressor(
            n_estimators=params.get("n_estimators", 250),
            max_depth=params.get("max_depth", None),
            min_samples_leaf=params.get("min_samples_leaf", 2),
            n_jobs=1,
            random_state=seed,
        )

    if model_name == "XGBoost":
        if is_classification:
            objective = "binary:logistic" if n_classes == 2 else "multi:softprob"
            return XGBClassifier(
                n_estimators=params.get("n_estimators", 200),
                max_depth=params.get("max_depth", 4),
                learning_rate=params.get("learning_rate", 0.05),
                subsample=params.get("subsample", 0.85),
                colsample_bytree=params.get("colsample_bytree", 0.85),
                reg_lambda=params.get("reg_lambda", 1.0),
                objective=objective,
                eval_metric="logloss",
                n_jobs=1,
                random_state=seed,
            )
        return XGBRegressor(
            n_estimators=params.get("n_estimators", 200),
            max_depth=params.get("max_depth", 4),
            learning_rate=params.get("learning_rate", 0.05),
            subsample=params.get("subsample", 0.85),
            colsample_bytree=params.get("colsample_bytree", 0.85),
            reg_lambda=params.get("reg_lambda", 1.0),
            n_jobs=1,
            random_state=seed,
        )

    raise ValueError(f"Unknown tabular model: {model_name}")


def _sample_params(trial: optuna.Trial, model_name: str, is_classification: bool) -> dict[str, Any]:
    if model_name == "Linear_Logistic":
        if is_classification:
            return {"C": trial.suggest_float("C", 1e-2, 50.0, log=True)}
        return {"alpha": trial.suggest_float("alpha", 1e-2, 100.0, log=True)}
    if model_name == "Decision_Tree":
        return {
            "max_depth": trial.suggest_int("max_depth", 2, 12),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 15),
        }
    if model_name == "KNN":
        return {
            "n_neighbors": trial.suggest_int("n_neighbors", 3, 25, step=2),
            "weights": trial.suggest_categorical("weights", ["uniform", "distance"]),
        }
    if model_name == "SVM":
        return {
            "C": trial.suggest_float("C", 0.1, 30.0, log=True),
            "gamma": trial.suggest_categorical("gamma", ["scale", "auto"]),
        }
    if model_name == "Random_Forest":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 350, step=50),
            "max_depth": trial.suggest_categorical("max_depth", [None, 6, 10, 16]),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 8),
        }
    if model_name == "XGBoost":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 300, step=50),
            "max_depth": trial.suggest_int("max_depth", 3, 7),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "subsample": trial.suggest_float("subsample", 0.7, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 10.0, log=True),
        }
    return {}


def tune_tabular_model(
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    is_classification: bool,
    n_classes: int,
    n_trials: int = 18,
    n_splits: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Tune a tabular model using inner StratifiedKFold CV with Optuna TPE."""
    strat = get_stratify_key(y_train, "T2" if is_classification else "T1")
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    def objective(trial: optuna.Trial) -> float:
        params = _sample_params(trial, model_name, is_classification)
        fold_scores: list[float] = []
        for tr_idx, va_idx in skf.split(X_train, strat):
            est = build_tabular_estimator(
                model_name, is_classification, n_classes, params, seed
            )
            X_f_tr, y_f_tr = X_train[tr_idx], y_train[tr_idx]
            X_f_va, y_f_va = X_train[va_idx], y_train[va_idx]

            if model_name == "XGBoost" and is_classification and n_classes > 2:
                counts = np.bincount(y_f_tr, minlength=n_classes).astype(np.float32)
                weights = len(y_f_tr) / (n_classes * np.maximum(counts, 1.0))
                sw = weights[y_f_tr]
                est.fit(X_f_tr, y_f_tr, sample_weight=sw)
            else:
                est.fit(X_f_tr, y_f_tr)

            preds = est.predict(X_f_va)
            if is_classification:
                m = compute_classification_metrics(y_f_va, preds)
                fold_scores.append(m["macro_f1"])
            else:
                m = compute_regression_metrics(y_f_va, preds)
                fold_scores.append(-m["rmse"])
        return float(np.mean(fold_scores))

    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return dict(study.best_params)


def fit_and_predict_tabular(
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    is_classification: bool,
    n_classes: int,
    params: dict[str, Any],
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray | None, Any]:
    """Fit tuned tabular estimator on full training data and predict on test."""
    est = build_tabular_estimator(model_name, is_classification, n_classes, params, seed)
    if model_name == "XGBoost" and is_classification:
        counts = np.bincount(y_train, minlength=n_classes).astype(np.float32)
        weights = len(y_train) / (n_classes * np.maximum(counts, 1.0))
        est.fit(X_train, y_train, sample_weight=weights[y_train])
    else:
        est.fit(X_train, y_train)

    preds = est.predict(X_test)
    probs = est.predict_proba(X_test) if is_classification and hasattr(est, "predict_proba") else None
    return preds, probs, est
