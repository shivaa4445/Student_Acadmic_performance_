"""Publication-quality 300-DPI Matplotlib/Seaborn figure generation."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import FIGURES_DIR

sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)


def plot_dataset_eda(d1: pd.DataFrame, d2: pd.DataFrame, d3: pd.DataFrame, out_dir: Path = FIGURES_DIR) -> None:
    """Figure 1: Target distributions across D1, D2, and D3."""
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), dpi=300)

    # D1 G3 distribution
    sns.histplot(d1["G3"], bins=21, kde=True, color="#2563eb", ax=axes[0])
    axes[0].axvline(10, color="#dc2626", linestyle="--", linewidth=1.2, label="Pass threshold (10)")
    axes[0].set_title("D1: Math Final Grade (G3, n=395)")
    axes[0].set_xlabel("Final Grade (0-20)")
    axes[0].legend(fontsize=8)

    # D2 G3 distribution
    sns.histplot(d2["G3"], bins=21, kde=True, color="#0d9488", ax=axes[1])
    axes[1].axvline(10, color="#dc2626", linestyle="--", linewidth=1.2, label="Pass threshold (10)")
    axes[1].set_title("D2: Portuguese Final Grade (G3, n=649)")
    axes[1].set_xlabel("Final Grade (0-20)")
    axes[1].legend(fontsize=8)

    # D3 Target counts
    order = ["Dropout", "Enrolled", "Graduate"]
    counts = d3["Target"].value_counts().reindex(order)
    bars = axes[2].bar(order, counts.values, color=["#dc2626", "#f59e0b", "#16a34a"])
    axes[2].set_title("D3: Higher-Ed Outcome (n=4,424)")
    axes[2].set_ylabel("Number of Students")
    for b in bars:
        axes[2].text(b.get_x() + b.get_width() / 2, b.get_height() + 40, f"{int(b.get_height())}", ha="center", fontsize=9)

    plt.tight_layout()
    fig.savefig(out_dir / "fig1_dataset_distributions.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_scenario_comparison(summary_df: pd.DataFrame, out_dir: Path = FIGURES_DIR) -> None:
    """Figure 2: Scenario A (with prior grades) vs Scenario B (early warning) across classification tasks."""
    cls_df = summary_df[summary_df["task"].isin(["T2", "T3", "T4"])].copy()
    if cls_df.empty:
        return
    cls_df["setting"] = cls_df["dataset"] + "-" + cls_df["task"]

    # Pick top representative models for clean visualization
    focus_models = [
        "Linear_Logistic",
        "Decision_Tree",
        "Random_Forest",
        "XGBoost",
        "M1_DeepMLP",
        "M4_HybridStaticTemporal",
    ]
    sub = cls_df[cls_df["model"].isin(focus_models)].copy()
    sub["model_label"] = sub["model"].replace(
        {
            "Linear_Logistic": "LogReg",
            "Decision_Tree": "Decision Tree",
            "Random_Forest": "Random Forest",
            "XGBoost": "XGBoost",
            "M1_DeepMLP": "Deep MLP (M1)",
            "M4_HybridStaticTemporal": "Hybrid HSTN (M4)",
        }
    )

    g = sns.catplot(
        data=sub,
        kind="bar",
        x="setting",
        y="macro_f1_mean",
        hue="model_label",
        col="scenario",
        height=4.3,
        aspect=1.35,
        palette="viridis",
    )
    g.set_axis_labels("Dataset - Task", "Macro-F1 Score (5-seed mean)")
    g.set_titles("Scenario {col_name}")
    g.set(ylim=(0, 1.0))
    for ax in g.axes.flat:
        ax.tick_params(axis="x", rotation=20)
    g.figure.savefig(out_dir / "fig2_scenario_a_vs_b_macro_f1.png", bbox_inches="tight", dpi=300)
    plt.close(g.figure)


def plot_regression_rmse(summary_df: pd.DataFrame, out_dir: Path = FIGURES_DIR) -> None:
    """Figure 3: Regression RMSE comparison on D1-T1 and D2-T1 (Scenario A vs B)."""
    reg_df = summary_df[summary_df["task"] == "T1"].copy()
    if reg_df.empty:
        return
    reg_df["setting"] = reg_df["dataset"] + " (" + reg_df["scenario"] + ")"
    fig, ax = plt.subplots(figsize=(11, 4.8), dpi=300)
    sns.barplot(data=reg_df, x="model", y="rmse_mean", hue="setting", ax=ax, palette="mako")
    ax.set_title("Regression Performance (RMSE on Final Grade G3, Lower is Better)")
    ax.set_ylabel("RMSE (0-20 Grade Scale)")
    ax.set_xlabel("Model")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    fig.savefig(out_dir / "fig3_regression_rmse.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_ablation_results(ablation_df: pd.DataFrame, out_dir: Path = FIGURES_DIR) -> None:
    """Figure 4: Ablation study impact on Macro-F1 and ECE."""
    if ablation_df.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5), dpi=300)
    sns.barplot(data=ablation_df, x="variant", y="macro_f1_mean", hue="dataset", ax=axes[0], palette="crest")
    axes[0].set_title("Ablation Study: Macro-F1 Score")
    axes[0].set_ylabel("Macro-F1")
    axes[0].set_xlabel("")
    axes[0].tick_params(axis="x", rotation=25)

    ece_sub = ablation_df.dropna(subset=["ece_mean"])
    if not ece_sub.empty:
        sns.barplot(data=ece_sub, x="variant", y="ece_mean", hue="dataset", ax=axes[1], palette="flare")
        axes[1].set_title("Calibration Impact: Expected Calibration Error (Lower is Better)")
        axes[1].set_ylabel("ECE")
        axes[1].set_xlabel("")
        axes[1].tick_params(axis="x", rotation=25)

    plt.tight_layout()
    fig.savefig(out_dir / "fig4_ablation_and_calibration.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_shap_top_features(
    df_imp: pd.DataFrame,
    title: str,
    filename: str,
    top_k: int = 12,
    out_dir: Path = FIGURES_DIR,
) -> None:
    """Figure 5/6: Top-k features by mean |SHAP| value."""
    sub = df_imp.head(top_k).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.2, 4.8), dpi=300)
    ax.barh(sub["feature"], sub["mean_abs_shap"], color="#2563eb", alpha=0.88)
    ax.set_title(title)
    ax.set_xlabel("Mean |SHAP Value| (Impact on Model Output)")
    plt.tight_layout()
    fig.savefig(out_dir / filename, bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_fairness_subgroups(fair_df: pd.DataFrame, out_dir: Path = FIGURES_DIR) -> None:
    """Figure 7: Subgroup Macro-F1 across demographic/school attributes."""
    if fair_df.empty:
        return
    fair_df = fair_df.copy()
    fair_df["group_label"] = fair_df["attribute"] + "=" + fair_df["subgroup"]
    g = sns.catplot(
        data=fair_df,
        kind="bar",
        x="group_label",
        y="macro_f1",
        col="dataset_setting",
        sharex=False,
        height=4.2,
        aspect=1.25,
        palette="Set2",
    )
    g.set_axis_labels("Subgroup", "Macro-F1")
    g.set(ylim=(0, 1.0))
    for ax in g.axes.flat:
        ax.tick_params(axis="x", rotation=25)
    g.figure.savefig(out_dir / "fig7_subgroup_fairness.png", bbox_inches="tight", dpi=300)
    plt.close(g.figure)


def plot_confusion_matrices(cm_dict: dict[str, tuple[np.ndarray, list[str]]], out_dir: Path = FIGURES_DIR) -> None:
    """Figure 8: Confusion matrices for key datasets/tasks."""
    if not cm_dict:
        return
    n = len(cm_dict)
    fig, axes = plt.subplots(1, n, figsize=(4.6 * n, 4.0), dpi=300)
    if n == 1:
        axes = [axes]
    for ax, (title, (cm, labels)) in zip(axes, cm_dict.items()):
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=labels,
            yticklabels=labels,
            cbar=False,
            ax=ax,
        )
        ax.set_title(title, fontsize=10)
        ax.set_ylabel("True Label")
        ax.set_xlabel("Predicted Label")
    plt.tight_layout()
    fig.savefig(out_dir / "fig8_confusion_matrices.png", bbox_inches="tight", dpi=300)
    plt.close(fig)
