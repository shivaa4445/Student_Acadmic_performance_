"""Master experimental pipeline (E1-E8) for Student Academic Performance Prediction."""

from __future__ import annotations

import json
import pickle
import warnings
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import MODELS_DIR, SEEDS, TABLES_DIR
from src.explain_fairness import (
    compute_shap_and_permutation,
    compute_subgroup_fairness,
    extract_m4_gate_importance,
)
from src.metrics import (
    bootstrap_ci,
    compute_classification_metrics,
    compute_confusion,
    compute_regression_metrics,
    pairwise_wilcoxon_holm,
)
from src.models_deep import (
    DeepMLP,
    EmbeddingMLP,
    HybridStaticTemporalNet,
    StackedLSTMGRU,
    TrainConfig,
    train_and_predict_deep,
)
from src.models_tabular import fit_and_predict_tabular, tune_tabular_model
from src.plotting import (
    plot_ablation_results,
    plot_confusion_matrices,
    plot_dataset_eda,
    plot_fairness_subgroups,
    plot_regression_rmse,
    plot_scenario_comparison,
    plot_shap_top_features,
)
from src.preprocessing import (
    LeakFreePreprocessor,
    build_target,
    find_d1_d2_overlap_masks,
    get_stratify_key,
    load_raw_dataset,
    make_train_test_split,
)

warnings.filterwarnings("ignore")

TABULAR_MODELS = [
    "Linear_Logistic",
    "Decision_Tree",
    "KNN",
    "SVM",
    "Random_Forest",
    "XGBoost",
]


def _make_val_split(
    y_train: np.ndarray, task: str, seed: int, val_frac: float = 0.15
) -> tuple[np.ndarray, np.ndarray]:
    idx = np.arange(len(y_train))
    strat = get_stratify_key(y_train, task)
    uniq, counts = np.unique(strat, return_counts=True)
    use_strat = strat if np.all(counts >= 2) and len(uniq) > 1 else None
    tr_idx, va_idx = train_test_split(idx, test_size=val_frac, random_state=seed, stratify=use_strat)
    return tr_idx, va_idx


def _tune_deep_hyperparams(
    dataset_name: str,
    task: str,
    scenario: str,
    seed: int = 42,
) -> TrainConfig:
    """Lightweight Optuna tuning on Seed 42 inner validation split for deep models."""
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    df = load_raw_dataset(dataset_name)
    df_tr, df_te, y_tr, y_te, _, _ = make_train_test_split(df, dataset_name, task, seed=seed)
    is_cls = task != "T1"
    n_classes = int(len(np.unique(y_tr))) if is_cls else 1

    prep = LeakFreePreprocessor(dataset_name, scenario=scenario, random_state=seed)
    fold = prep.fit_transform(df_tr, y_tr, df_te, y_te, is_classification=is_cls)
    tr_sub, va_sub = _make_val_split(fold.y_train, task, seed)

    def objective(trial: optuna.Trial) -> float:
        lr = trial.suggest_float("lr", 3e-4, 5e-3, log=True)
        wd = trial.suggest_float("weight_decay", 1e-5, 3e-3, log=True)
        dropout = trial.suggest_float("dropout", 0.1, 0.45)
        batch_size = trial.suggest_categorical("batch_size", [16, 32, 64])
        activation = trial.suggest_categorical("activation", ["relu", "gelu"])
        cfg = TrainConfig(
            lr=lr,
            weight_decay=wd,
            batch_size=batch_size,
            max_epochs=60,
            patience=10,
            dropout=dropout,
            activation=activation,
        )

        # Tune on M4 in Scenario A, M1 in Scenario B
        if scenario == "A" and fold.seq_train is not None:
            fn = lambda: HybridStaticTemporalNet(
                fold.X_train_static.shape[1],
                fold.seq_train.shape[2],
                n_classes,
                dropout=cfg.dropout,
                activation=cfg.activation,
                use_feature_gate=True,
                use_temporal=True,
            )
            preds, _, _ = train_and_predict_deep(
                fn,
                (fold.X_train_static[tr_sub], fold.seq_train[tr_sub]),
                fold.y_train[tr_sub],
                (fold.X_train_static[va_sub], fold.seq_train[va_sub]),
                fold.y_train[va_sub],
                (fold.X_train_static[va_sub], fold.seq_train[va_sub]),
                is_cls,
                n_classes,
                cfg,
                seed=seed,
                calibrate=False,
            )
        else:
            fn = lambda: DeepMLP(
                fold.X_train.shape[1],
                n_classes,
                hidden_dims=[128, 64],
                dropout=cfg.dropout,
                activation=cfg.activation,
            )
            preds, _, _ = train_and_predict_deep(
                fn,
                (fold.X_train[tr_sub],),
                fold.y_train[tr_sub],
                (fold.X_train[va_sub],),
                fold.y_train[va_sub],
                (fold.X_train[va_sub],),
                is_cls,
                n_classes,
                cfg,
                seed=seed,
                calibrate=False,
            )

        if is_cls:
            return compute_classification_metrics(fold.y_train[va_sub], preds)["macro_f1"]
        return -compute_regression_metrics(fold.y_train[va_sub], preds)["rmse"]

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=6, show_progress_bar=False)
    bp = study.best_params
    return TrainConfig(
        lr=float(bp["lr"]),
        weight_decay=float(bp["weight_decay"]),
        batch_size=int(bp["batch_size"]),
        max_epochs=120,
        patience=18,
        dropout=float(bp["dropout"]),
        activation=str(bp["activation"]),
    )


def _evaluate_setting(
    dataset_name: str,
    task: str,
    scenario: str,
    tuned_tab_params: dict[str, dict[str, Any]],
    deep_cfg: TrainConfig,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run all applicable tabular and deep models for one (dataset, task, scenario, seed)."""
    df = load_raw_dataset(dataset_name)
    df_tr, df_te, y_tr, y_te, _, _ = make_train_test_split(df, dataset_name, task, seed=seed)
    is_cls = task != "T1"
    _, class_names = build_target(df, dataset_name, task)
    n_classes = len(class_names) if class_names else 1

    prep = LeakFreePreprocessor(dataset_name, scenario=scenario, random_state=seed)
    fold = prep.fit_transform(df_tr, y_tr, df_te, y_te, is_classification=is_cls)

    rows: list[dict[str, Any]] = []
    artifacts: dict[str, Any] = {
        "prep": prep,
        "fold": fold,
        "df_te": df_te,
        "class_names": class_names,
        "models": {},
        "preds": {},
        "probs": {},
    }

    # 1. Classical baselines
    for m_name in TABULAR_MODELS:
        preds, probs, est = fit_and_predict_tabular(
            m_name,
            fold.X_train,
            fold.y_train,
            fold.X_test,
            is_cls,
            n_classes,
            tuned_tab_params[m_name],
            seed=seed,
        )
        metrics = (
            compute_classification_metrics(fold.y_test, preds, probs)
            if is_cls
            else compute_regression_metrics(fold.y_test, preds)
        )
        rows.append(
            {
                "dataset": dataset_name,
                "task": task,
                "scenario": scenario,
                "seed": seed,
                "model": m_name,
                **metrics,
            }
        )
        artifacts["models"][m_name] = est
        artifacts["preds"][m_name] = preds
        artifacts["probs"][m_name] = probs

    # 2. Deep learning models
    tr_sub, va_sub = _make_val_split(fold.y_train, task, seed)

    # M1: Deep MLP
    m1_fn = lambda: DeepMLP(
        fold.X_train.shape[1],
        n_classes,
        hidden_dims=[128, 64],
        dropout=deep_cfg.dropout,
        activation=deep_cfg.activation,
    )
    preds, probs, m1_model = train_and_predict_deep(
        m1_fn,
        (fold.X_train[tr_sub],),
        fold.y_train[tr_sub],
        (fold.X_train[va_sub],),
        fold.y_train[va_sub],
        (fold.X_test,),
        is_cls,
        n_classes,
        deep_cfg,
        seed=seed,
    )
    m1_metrics = (
        compute_classification_metrics(fold.y_test, preds, probs)
        if is_cls
        else compute_regression_metrics(fold.y_test, preds)
    )
    rows.append(
        {"dataset": dataset_name, "task": task, "scenario": scenario, "seed": seed, "model": "M1_DeepMLP", **m1_metrics}
    )
    artifacts["models"]["M1_DeepMLP"] = m1_model
    artifacts["preds"]["M1_DeepMLP"] = preds
    artifacts["probs"]["M1_DeepMLP"] = probs

    # M2: Embedding-MLP (uses learned nominal embeddings + scaled continuous features)
    if fold.cat_train is not None and fold.cat_test is not None:
        m2_fn = lambda: EmbeddingMLP(
            fold.num_train.shape[1],
            fold.cat_cardinalities,
            n_classes,
            hidden_dims=[128, 64],
            dropout=deep_cfg.dropout,
            activation=deep_cfg.activation,
        )
        preds, probs, m2_model = train_and_predict_deep(
            m2_fn,
            (fold.num_train[tr_sub], fold.cat_train[tr_sub]),
            fold.y_train[tr_sub],
            (fold.num_train[va_sub], fold.cat_train[va_sub]),
            fold.y_train[va_sub],
            (fold.num_test, fold.cat_test),
            is_cls,
            n_classes,
            deep_cfg,
            seed=seed,
        )
        m2_metrics = (
            compute_classification_metrics(fold.y_test, preds, probs)
            if is_cls
            else compute_regression_metrics(fold.y_test, preds)
        )
        rows.append(
            {
                "dataset": dataset_name,
                "task": task,
                "scenario": scenario,
                "seed": seed,
                "model": "M2_EmbeddingMLP",
                **m2_metrics,
            }
        )
        artifacts["models"]["M2_EmbeddingMLP"] = m2_model
        artifacts["preds"]["M2_EmbeddingMLP"] = preds
        artifacts["probs"]["M2_EmbeddingMLP"] = probs

    # M3 & M4: Sequence & Hybrid Static-Temporal models (Scenario A only)
    if scenario == "A" and fold.seq_train is not None and fold.seq_test is not None:
        m3_fn = lambda: StackedLSTMGRU(
            fold.seq_train.shape[2],
            n_classes,
            dropout=deep_cfg.dropout,
        )
        preds, probs, m3_model = train_and_predict_deep(
            m3_fn,
            (fold.seq_train[tr_sub],),
            fold.y_train[tr_sub],
            (fold.seq_train[va_sub],),
            fold.y_train[va_sub],
            (fold.seq_test,),
            is_cls,
            n_classes,
            deep_cfg,
            seed=seed,
        )
        m3_metrics = (
            compute_classification_metrics(fold.y_test, preds, probs)
            if is_cls
            else compute_regression_metrics(fold.y_test, preds)
        )
        rows.append(
            {
                "dataset": dataset_name,
                "task": task,
                "scenario": scenario,
                "seed": seed,
                "model": "M3_StackedLSTMGRU",
                **m3_metrics,
            }
        )
        artifacts["models"]["M3_StackedLSTMGRU"] = m3_model
        artifacts["preds"]["M3_StackedLSTMGRU"] = preds
        artifacts["probs"]["M3_StackedLSTMGRU"] = probs

        m4_fn = lambda: HybridStaticTemporalNet(
            fold.X_train_static.shape[1],
            fold.seq_train.shape[2],
            n_classes,
            dropout=deep_cfg.dropout,
            activation=deep_cfg.activation,
            use_feature_gate=True,
            use_temporal=True,
        )
        preds, probs, m4_model = train_and_predict_deep(
            m4_fn,
            (fold.X_train_static[tr_sub], fold.seq_train[tr_sub]),
            fold.y_train[tr_sub],
            (fold.X_train_static[va_sub], fold.seq_train[va_sub]),
            fold.y_train[va_sub],
            (fold.X_test_static, fold.seq_test),
            is_cls,
            n_classes,
            deep_cfg,
            seed=seed,
        )
        m4_metrics = (
            compute_classification_metrics(fold.y_test, preds, probs)
            if is_cls
            else compute_regression_metrics(fold.y_test, preds)
        )
        rows.append(
            {
                "dataset": dataset_name,
                "task": task,
                "scenario": scenario,
                "seed": seed,
                "model": "M4_HybridStaticTemporal",
                **m4_metrics,
            }
        )
        artifacts["models"]["M4_HybridStaticTemporal"] = m4_model
        artifacts["preds"]["M4_HybridStaticTemporal"] = preds
        artifacts["probs"]["M4_HybridStaticTemporal"] = probs

    return rows, artifacts


def _summarize_benchmarks(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate 5-seed metrics with mean, std, and 95% bootstrap confidence intervals."""
    metric_cols = [
        "accuracy",
        "balanced_accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_f1",
        "mcc",
        "kappa",
        "roc_auc",
        "ece",
        "mae",
        "rmse",
        "r2",
    ]
    summary_rows: list[dict[str, Any]] = []
    for (ds, task, scen, model), grp in raw_df.groupby(["dataset", "task", "scenario", "model"], sort=False):
        row: dict[str, Any] = {
            "dataset": ds,
            "task": task,
            "scenario": scen,
            "model": model,
            "n_seeds": len(grp),
        }
        for col in metric_cols:
            if col not in grp.columns:
                continue
            vals = grp[col].dropna().to_numpy(dtype=np.float64)
            if len(vals) == 0:
                row[f"{col}_mean"] = np.nan
                row[f"{col}_std"] = np.nan
                row[f"{col}_ci95_lo"] = np.nan
                row[f"{col}_ci95_hi"] = np.nan
            else:
                mean_v, lo, hi = bootstrap_ci(vals, n_boot=1000, seed=42)
                row[f"{col}_mean"] = mean_v
                row[f"{col}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
                row[f"{col}_ci95_lo"] = lo
                row[f"{col}_ci95_hi"] = hi
        summary_rows.append(row)
    return pd.DataFrame(summary_rows)


def run_ablations(deep_cfgs: dict[tuple[str, str, str], TrainConfig]) -> pd.DataFrame:
    """E3: Ablation study on D1-T3, D2-T3, D3-T4 (Scenario A) across 5 seeds."""
    targets = [("D1", "T3"), ("D2", "T3"), ("D3", "T4")]
    rows: list[dict[str, Any]] = []

    for ds, task in targets:
        df = load_raw_dataset(ds)
        cfg = deep_cfgs[(ds, task, "A")]
        _, class_names = build_target(df, ds, task)
        assert class_names is not None
        n_classes = len(class_names)

        for seed in SEEDS:
            df_tr, df_te, y_tr, y_te, _, _ = make_train_test_split(df, ds, task, seed=seed)
            tr_sub, va_sub = _make_val_split(y_tr, task, seed)

            variants = [
                ("Full_HSTN (Gated+Calib)", dict(clip=True, smote=False, pca=False, gate=True, temp=True, calib=True)),
                ("No_FeatureGate (Plain M4)", dict(clip=True, smote=False, pca=False, gate=False, temp=True, calib=True)),
                ("No_Temporal (Static Only)", dict(clip=True, smote=False, pca=False, gate=True, temp=False, calib=True)),
                ("Uncalibrated (No TempScale)", dict(clip=True, smote=False, pca=False, gate=True, temp=True, calib=False)),
                ("With_SMOTE_NC", dict(clip=True, smote=True, pca=False, gate=True, temp=True, calib=True)),
                ("No_OutlierClip", dict(clip=False, smote=False, pca=False, gate=True, temp=True, calib=True)),
                ("With_PCA_95 (DeepMLP)", dict(clip=True, smote=False, pca=True, gate=False, temp=False, calib=True)),
            ]

            for v_name, opt in variants:
                prep = LeakFreePreprocessor(
                    ds,
                    scenario="A",
                    use_pca=opt["pca"],
                    clip_outliers=opt["clip"],
                    use_smote_nc=opt["smote"],
                    random_state=seed,
                )
                fold = prep.fit_transform(df_tr, y_tr, df_te, y_te, is_classification=True)
                if opt["smote"]:
                    tr_s, va_s = _make_val_split(fold.y_train, task, seed)
                else:
                    tr_s, va_s = tr_sub, va_sub

                if opt["pca"]:
                    fn = lambda: DeepMLP(fold.X_train.shape[1], n_classes, [128, 64], cfg.dropout, cfg.activation)
                    preds, probs, _ = train_and_predict_deep(
                        fn,
                        (fold.X_train[tr_s],),
                        fold.y_train[tr_s],
                        (fold.X_train[va_s],),
                        fold.y_train[va_s],
                        (fold.X_test,),
                        True,
                        n_classes,
                        cfg,
                        seed=seed,
                        calibrate=opt["calib"],
                    )
                else:
                    assert fold.seq_train is not None and fold.seq_test is not None
                    fn = lambda: HybridStaticTemporalNet(
                        fold.X_train_static.shape[1],
                        fold.seq_train.shape[2],
                        n_classes,
                        dropout=cfg.dropout,
                        activation=cfg.activation,
                        use_feature_gate=opt["gate"],
                        use_temporal=opt["temp"],
                    )
                    preds, probs, _ = train_and_predict_deep(
                        fn,
                        (fold.X_train_static[tr_s], fold.seq_train[tr_s]),
                        fold.y_train[tr_s],
                        (fold.X_train_static[va_s], fold.seq_train[va_s]),
                        fold.y_train[va_s],
                        (fold.X_test_static, fold.seq_test),
                        True,
                        n_classes,
                        cfg,
                        seed=seed,
                        calibrate=opt["calib"],
                    )

                m = compute_classification_metrics(fold.y_test, preds, probs)
                rows.append({"dataset": ds, "task": task, "variant": v_name, "seed": seed, **m})

    raw_ab = pd.DataFrame(rows)
    agg = (
        raw_ab.groupby(["dataset", "task", "variant"], sort=False)
        .agg(
            accuracy_mean=("accuracy", "mean"),
            accuracy_std=("accuracy", "std"),
            macro_f1_mean=("macro_f1", "mean"),
            macro_f1_std=("macro_f1", "std"),
            mcc_mean=("mcc", "mean"),
            ece_mean=("ece", "mean"),
        )
        .reset_index()
    )
    raw_ab.to_csv(TABLES_DIR / "ablation_raw_seeds.csv", index=False)
    agg.to_csv(TABLES_DIR / "ablation_summary.csv", index=False)
    return agg


def run_cross_subject_transfer(
    tuned_xgb_params: dict[tuple[str, str, str], dict[str, Any]],
    deep_cfgs: dict[tuple[str, str, str], TrainConfig],
) -> pd.DataFrame:
    """E4: Cross-subject transfer (D1->D2 and D2->D1) excluding overlapping students."""
    d1 = load_raw_dataset("D1")
    d2 = load_raw_dataset("D2")
    mask_d1, mask_d2 = find_d1_d2_overlap_masks(d1, d2)

    d1_non_overlap = d1.loc[~mask_d1].reset_index(drop=True)
    d2_non_overlap = d2.loc[~mask_d2].reset_index(drop=True)

    rows: list[dict[str, Any]] = []
    directions = [
        ("D1->D2 (non-overlapping)", d1, "D1", d2_non_overlap, "D2"),
        ("D2->D1 (non-overlapping)", d2, "D2", d1_non_overlap, "D1"),
    ]

    for dir_label, df_src, src_name, df_tgt, tgt_name in directions:
        for task in ("T1", "T2", "T3"):
            is_cls = task != "T1"
            y_src, class_names = build_target(df_src, src_name, task)
            y_tgt, _ = build_target(df_tgt, tgt_name, task)
            n_classes = len(class_names) if class_names else 1

            for scenario in ("A", "B"):
                prep = LeakFreePreprocessor(src_name, scenario=scenario, random_state=42)
                fold = prep.fit_transform(df_src, y_src, df_tgt, y_tgt, is_classification=is_cls)

                # Tuned XGBoost transfer
                xgb_p = tuned_xgb_params[(src_name, task, scenario)]
                preds_x, probs_x, _ = fit_and_predict_tabular(
                    "XGBoost", fold.X_train, fold.y_train, fold.X_test, is_cls, n_classes, xgb_p, seed=42
                )
                mx = (
                    compute_classification_metrics(fold.y_test, preds_x, probs_x)
                    if is_cls
                    else compute_regression_metrics(fold.y_test, preds_x)
                )
                rows.append(
                    {
                        "direction": dir_label,
                        "n_train": len(df_src),
                        "n_test_non_overlap": len(df_tgt),
                        "task": task,
                        "scenario": scenario,
                        "model": "XGBoost",
                        **mx,
                    }
                )

                # Deep model transfer (5 seeds average)
                cfg = deep_cfgs[(src_name, task, scenario)]
                seed_metrics: list[dict[str, float]] = []
                model_label = "M4_HybridStaticTemporal" if scenario == "A" else "M1_DeepMLP"
                for seed in SEEDS:
                    tr_s, va_s = _make_val_split(fold.y_train, task, seed)
                    if scenario == "A" and fold.seq_train is not None and fold.seq_test is not None:
                        fn = lambda: HybridStaticTemporalNet(
                            fold.X_train_static.shape[1],
                            fold.seq_train.shape[2],
                            n_classes,
                            dropout=cfg.dropout,
                            activation=cfg.activation,
                        )
                        preds_d, probs_d, _ = train_and_predict_deep(
                            fn,
                            (fold.X_train_static[tr_s], fold.seq_train[tr_s]),
                            fold.y_train[tr_s],
                            (fold.X_train_static[va_s], fold.seq_train[va_s]),
                            fold.y_train[va_s],
                            (fold.X_test_static, fold.seq_test),
                            is_cls,
                            n_classes,
                            cfg,
                            seed=seed,
                        )
                    else:
                        fn = lambda: DeepMLP(
                            fold.X_train.shape[1], n_classes, [128, 64], cfg.dropout, cfg.activation
                        )
                        preds_d, probs_d, _ = train_and_predict_deep(
                            fn,
                            (fold.X_train[tr_s],),
                            fold.y_train[tr_s],
                            (fold.X_train[va_s],),
                            fold.y_train[va_s],
                            (fold.X_test,),
                            is_cls,
                            n_classes,
                            cfg,
                            seed=seed,
                        )
                    md = (
                        compute_classification_metrics(fold.y_test, preds_d, probs_d)
                        if is_cls
                        else compute_regression_metrics(fold.y_test, preds_d)
                    )
                    seed_metrics.append(md)

                avg_md = {k: float(np.nanmean([m[k] for m in seed_metrics])) for k in seed_metrics[0]}
                rows.append(
                    {
                        "direction": dir_label,
                        "n_train": len(df_src),
                        "n_test_non_overlap": len(df_tgt),
                        "task": task,
                        "scenario": scenario,
                        "model": model_label,
                        **avg_md,
                    }
                )

    df_cross = pd.DataFrame(rows)
    df_cross.to_csv(TABLES_DIR / "cross_subject_transfer.csv", index=False)
    return df_cross


def run_all() -> None:
    print("=== Step 1: Dataset EDA Figures ===")
    d1, d2, d3 = load_raw_dataset("D1"), load_raw_dataset("D2"), load_raw_dataset("D3")
    plot_dataset_eda(d1, d2, d3)

    settings = [
        ("D1", "T1", "A"),
        ("D1", "T1", "B"),
        ("D1", "T2", "A"),
        ("D1", "T2", "B"),
        ("D1", "T3", "A"),
        ("D1", "T3", "B"),
        ("D2", "T1", "A"),
        ("D2", "T1", "B"),
        ("D2", "T2", "A"),
        ("D2", "T2", "B"),
        ("D2", "T3", "A"),
        ("D2", "T3", "B"),
        ("D3", "T4", "A"),
        ("D3", "T4", "B"),
    ]

    print("=== Step 2: Optuna Hyperparameter Tuning (Seed 42) ===")
    tuned_tab: dict[tuple[str, str, str], dict[str, dict[str, Any]]] = {}
    tuned_xgb_only: dict[tuple[str, str, str], dict[str, Any]] = {}
    deep_cfgs: dict[tuple[str, str, str], TrainConfig] = {}

    for ds, task, scen in settings:
        print(f"  Tuning {ds}-{task} (Scenario {scen})...")
        df = load_raw_dataset(ds)
        df_tr, df_te, y_tr, y_te, _, _ = make_train_test_split(df, ds, task, seed=42)
        is_cls = task != "T1"
        n_classes = int(len(np.unique(y_tr))) if is_cls else 1
        prep = LeakFreePreprocessor(ds, scenario=scen, random_state=42)
        fold = prep.fit_transform(df_tr, y_tr, df_te, y_te, is_classification=is_cls)

        n_trials = 12 if ds != "D3" else 8
        n_splits = 5 if ds != "D3" else 3
        tuned_tab[(ds, task, scen)] = {}
        for m_name in TABULAR_MODELS:
            bp = tune_tabular_model(
                m_name, fold.X_train, fold.y_train, is_cls, n_classes, n_trials=n_trials, n_splits=n_splits, seed=42
            )
            tuned_tab[(ds, task, scen)][m_name] = bp
        tuned_xgb_only[(ds, task, scen)] = tuned_tab[(ds, task, scen)]["XGBoost"]
        deep_cfgs[(ds, task, scen)] = _tune_deep_hyperparams(ds, task, scen, seed=42)

    # Save tuned hyperparameters
    serializable_params = {
        f"{k[0]}_{k[1]}_{k[2]}": {
            "tabular": v,
            "deep": deep_cfgs[k].__dict__,
        }
        for k, v in tuned_tab.items()
    }
    (TABLES_DIR / "tuned_hyperparameters.json").write_text(json.dumps(serializable_params, indent=2))

    print("=== Step 3: E1, E2, E5 Multi-Seed Benchmarks (5 Seeds) ===")
    all_rows: list[dict[str, Any]] = []
    seed42_artifacts: dict[tuple[str, str, str], dict[str, Any]] = {}

    for ds, task, scen in settings:
        print(f"  Evaluating {ds}-{task} (Scenario {scen}) across 5 seeds...")
        for seed in SEEDS:
            rows, arts = _evaluate_setting(
                ds, task, scen, tuned_tab[(ds, task, scen)], deep_cfgs[(ds, task, scen)], seed=seed
            )
            all_rows.extend(rows)
            if seed == 42:
                seed42_artifacts[(ds, task, scen)] = arts

    raw_df = pd.DataFrame(all_rows)
    raw_df.to_csv(TABLES_DIR / "raw_seed_results.csv", index=False)
    summary_df = _summarize_benchmarks(raw_df)
    summary_df.to_csv(TABLES_DIR / "benchmark_summary.csv", index=False)

    plot_scenario_comparison(summary_df)
    plot_regression_rmse(summary_df)

    # Confusion matrices for D1-T3-A, D2-T3-A, D3-T4-A (M4) and D3-T4-B (XGBoost)
    cm_dict: dict[str, tuple[np.ndarray, list[str]]] = {}
    for key, model_key, title in [
        (("D1", "T3", "A"), "M4_HybridStaticTemporal", "D1-T3 Scen A (HSTN)"),
        (("D2", "T3", "A"), "M4_HybridStaticTemporal", "D2-T3 Scen A (HSTN)"),
        (("D3", "T4", "A"), "M4_HybridStaticTemporal", "D3-T4 Scen A (HSTN)"),
        (("D3", "T4", "B"), "XGBoost", "D3-T4 Scen B (XGBoost)"),
    ]:
        art = seed42_artifacts[key]
        labels = art["class_names"]
        cm = compute_confusion(art["fold"].y_test, art["preds"][model_key], len(labels))
        cm_dict[title] = (cm, labels)
    plot_confusion_matrices(cm_dict)

    print("=== Step 4: E3 Ablations & Calibration ===")
    ablation_df = run_ablations(deep_cfgs)
    plot_ablation_results(ablation_df)

    print("=== Step 5: E4 Cross-Subject Transfer ===")
    run_cross_subject_transfer(tuned_xgb_only, deep_cfgs)

    print("=== Step 6: E6 Explainability (SHAP + Permutation + M4 Gate Weights) ===")
    explain_targets = [
        ("D1", "T3", "A", "fig5_shap_d1_scen_a.png", "D1-T3 Scenario A: Top Features (SHAP)"),
        ("D1", "T3", "B", "fig6_shap_d1_scen_b_early_warning.png", "D1-T3 Scenario B (Early Warning): Top Features (SHAP)"),
        ("D3", "T4", "A", "fig6b_shap_d3_scen_a.png", "D3-T4 Scenario A: Top Features (SHAP)"),
        ("D3", "T4", "B", "fig6c_shap_d3_scen_b_early_warning.png", "D3-T4 Scenario B (Early Warning): Top Features (SHAP)"),
    ]
    for ds, task, scen, fname, title in explain_targets:
        art = seed42_artifacts[(ds, task, scen)]
        fold = art["fold"]
        xgb_est = art["models"]["XGBoost"]
        df_imp, _ = compute_shap_and_permutation(
            xgb_est, fold.X_train, fold.X_test, fold.y_test, fold.feature_names, is_classification=True, seed=42
        )
        df_imp.to_csv(TABLES_DIR / f"shap_importance_{ds}_{task}_{scen}.csv", index=False)
        plot_shap_top_features(df_imp, title, fname, top_k=12)

        if scen == "A" and "M4_HybridStaticTemporal" in art["models"]:
            df_gate = extract_m4_gate_importance(
                art["models"]["M4_HybridStaticTemporal"],
                fold.X_test_static,
                fold.seq_test,
                art["prep"].static_feature_names,
            )
            if df_gate is not None:
                df_gate.to_csv(TABLES_DIR / f"m4_gate_weights_{ds}_{task}_{scen}.csv", index=False)

    print("=== Step 7: E7 Subgroup Fairness Audit ===")
    fair_frames: list[pd.DataFrame] = []
    fair_configs = [
        ("D1", "T3", "A", ["sex", "address", "school"], "M4_HybridStaticTemporal"),
        ("D1", "T3", "B", ["sex", "address", "school"], "XGBoost"),
        ("D2", "T3", "A", ["sex", "address", "school"], "M4_HybridStaticTemporal"),
        ("D3", "T4", "A", ["Gender", "Scholarship holder", "Displaced"], "M4_HybridStaticTemporal"),
        ("D3", "T4", "B", ["Gender", "Scholarship holder", "Displaced"], "XGBoost"),
    ]
    for ds, task, scen, sub_cols, model_key in fair_configs:
        art = seed42_artifacts[(ds, task, scen)]
        f_df = compute_subgroup_fairness(
            art["df_te"],
            art["fold"].y_test,
            art["preds"][model_key],
            art["probs"][model_key],
            sub_cols,
        )
        f_df["dataset_setting"] = f"{ds}-{task} ({scen}, {model_key.split('_')[0]})"
        fair_frames.append(f_df)
    all_fair = pd.concat(fair_frames, ignore_index=True)
    all_fair.to_csv(TABLES_DIR / "subgroup_fairness.csv", index=False)
    plot_fairness_subgroups(all_fair[all_fair["dataset_setting"].str.contains(r"\(A,")])

    print("=== Step 8: E8 Statistical Tests (Wilcoxon + Holm) ===")
    stat_rows: list[dict[str, Any]] = []
    # Compare across all Scenario A classification runs (35 seed-setting paired observations)
    scen_a_cls = raw_df[(raw_df["scenario"] == "A") & (raw_df["task"].isin(["T2", "T3", "T4"]))]
    common_models_a = [
        "Linear_Logistic",
        "Decision_Tree",
        "KNN",
        "SVM",
        "Random_Forest",
        "XGBoost",
        "M1_DeepMLP",
        "M2_EmbeddingMLP",
        "M3_StackedLSTMGRU",
        "M4_HybridStaticTemporal",
    ]
    piv_a = scen_a_cls.pivot_table(
        index=["dataset", "task", "seed"], columns="model", values="macro_f1"
    ).dropna()
    scores_a = {m: piv_a[m].tolist() for m in common_models_a if m in piv_a.columns}
    if "M4_HybridStaticTemporal" in scores_a:
        n_pairs_a = len(piv_a)
        for r in pairwise_wilcoxon_holm(scores_a, "M4_HybridStaticTemporal"):
            r["comparison_scope"] = f"Scenario A Classification (Macro-F1, N={n_pairs_a} pairs)"
            stat_rows.append(r)

    # Compare across Scenario B classification runs
    scen_b_cls = raw_df[(raw_df["scenario"] == "B") & (raw_df["task"].isin(["T2", "T3", "T4"]))]
    common_models_b = [
        "Linear_Logistic",
        "Decision_Tree",
        "KNN",
        "SVM",
        "Random_Forest",
        "XGBoost",
        "M1_DeepMLP",
        "M2_EmbeddingMLP",
    ]
    piv_b = scen_b_cls.pivot_table(
        index=["dataset", "task", "seed"], columns="model", values="macro_f1"
    ).dropna()
    scores_b = {m: piv_b[m].tolist() for m in common_models_b if m in piv_b.columns}
    if "XGBoost" in scores_b:
        n_pairs_b = len(piv_b)
        for r in pairwise_wilcoxon_holm(scores_b, "XGBoost"):
            r["comparison_scope"] = f"Scenario B Early-Warning Classification (Macro-F1, N={n_pairs_b} pairs)"
            stat_rows.append(r)

    pd.DataFrame(stat_rows).to_csv(TABLES_DIR / "wilcoxon_holm_tests.csv", index=False)

    # Save lightweight artifacts for interactive Streamlit dashboard
    demo_bundle: dict[str, Any] = {}
    for key in [
        ("D1", "T3", "A"),
        ("D1", "T3", "B"),
        ("D1", "T1", "A"),
        ("D1", "T1", "B"),
        ("D2", "T3", "A"),
        ("D2", "T3", "B"),
        ("D3", "T4", "A"),
        ("D3", "T4", "B"),
    ]:
        art = seed42_artifacts[key]
        demo_bundle[f"{key[0]}_{key[1]}_{key[2]}"] = {
            "prep": art["prep"],
            "class_names": art["class_names"],
            "xgb": art["models"]["XGBoost"],
            "rf": art["models"]["Random_Forest"],
            "m1": art["models"]["M1_DeepMLP"],
            "m4": art["models"].get("M4_HybridStaticTemporal"),
            "X_test": art["fold"].X_test,
            "y_test": art["fold"].y_test,
            "feature_names": art["fold"].feature_names,
        }
    with open(MODELS_DIR / "demo_bundle.pkl", "wb") as f:
        pickle.dump(demo_bundle, f)

    print("=== ALL EXPERIMENTS COMPLETE ===")


if __name__ == "__main__":
    run_all()
