"""Interactive Capstone Dashboard for SUAI-297: Hybrid Static-Temporal Academic Performance Prediction."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import shap
import streamlit as st
import torch

from src.config import FIGURES_DIR, MODELS_DIR, TABLES_DIR
from src.preprocessing import load_raw_dataset

st.set_page_config(
    page_title="SUAI-297 | Academic Performance Predictor",
    page_icon="🎓",
    layout="wide",
)


@st.cache_data
def load_tables() -> dict[str, pd.DataFrame]:
    names = {
        "bench": "benchmark_summary.csv",
        "ablation": "ablation_summary.csv",
        "cross": "cross_subject_transfer.csv",
        "fair": "subgroup_fairness.csv",
        "wilcoxon": "wilcoxon_holm_tests.csv",
        "shap_d1_a": "shap_importance_D1_T3_A.csv",
        "shap_d1_b": "shap_importance_D1_T3_B.csv",
        "shap_d3_a": "shap_importance_D3_T4_A.csv",
        "shap_d3_b": "shap_importance_D3_T4_B.csv",
        "gate_d1_a": "m4_gate_weights_D1_T3_A.csv",
        "gate_d3_a": "m4_gate_weights_D3_T4_A.csv",
    }
    loaded: dict[str, pd.DataFrame] = {}
    for k, fname in names.items():
        p = TABLES_DIR / fname
        if p.exists():
            loaded[k] = pd.read_csv(p)
    return loaded


@st.cache_resource
def load_demo_bundle() -> dict:
    p = MODELS_DIR / "demo_bundle.pkl"
    if not p.exists():
        return {}
    with open(p, "rb") as f:
        return pickle.load(f)


@st.cache_data
def load_datasets() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    return load_raw_dataset("D1"), load_raw_dataset("D2"), load_raw_dataset("D3")


def _predict_deep_probs(model: torch.nn.Module, x_static: np.ndarray, seq: np.ndarray | None) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        sx = torch.tensor(x_static, dtype=torch.float32)
        if seq is not None:
            qx = torch.tensor(seq, dtype=torch.float32)
            logits = model(sx, qx).numpy()
        else:
            logits = model(sx).numpy()
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return (exp / np.sum(exp, axis=1, keepdims=True))[0]


def main() -> None:
    st.title("🎓 Student Academic Performance Prediction — Hybrid Static–Temporal Framework")
    st.caption(
        "**Project ID:** SUAI-297 | **Galgotias University (B.Tech CSE-AI, Sem VII)** | "
        "**Authors:** Shiva Pandey & Ujjwal Mishra | **Guide:** Mr. Goutam Patidar | **SDG Goal 4**"
    )

    tables = load_tables()
    bundle = load_demo_bundle()
    d1, d2, d3 = load_datasets()

    if "bench" not in tables:
        st.warning(
            "Experiment results not found yet. Run `python -m src.experiments` to generate tables, figures, and trained models."
        )
        return

    tabs = st.tabs(
        [
            "1. Datasets & EDA",
            "2. Benchmarks (Scenario A vs B)",
            "3. Ablations, Transfer & Fairness",
            "4. Explainability (SHAP & Gate)",
            "5. Live Student Predictor",
        ]
    )

    # ------------------------------------------------------------------ Tab 1
    with tabs[0]:
        st.subheader("Benchmark Datasets (UCI #320 & UCI #697)")
        c1, c2, c3 = st.columns(3)
        c1.metric("D1: UCI Math", f"{len(d1)} students", "33 attributes (G1, G2, G3)")
        c2.metric("D2: UCI Portuguese", f"{len(d2)} students", "33 attributes (G1, G2, G3)")
        c3.metric("D3: UCI Dropout/Success", f"{len(d3)} students", "36 features (Dropout/Enrolled/Graduate)")

        ds_choice = st.selectbox("Inspect Dataset Distribution", ["D1 (Math)", "D2 (Portuguese)", "D3 (Higher-Ed)"])
        if ds_choice.startswith("D1"):
            fig = px.histogram(d1, x="G3", nbins=21, color="sex", barmode="overlay", title="D1 Math Final Grade (G3) by Gender")
            st.plotly_chart(fig, use_container_width=True)
        elif ds_choice.startswith("D2"):
            fig = px.histogram(d2, x="G3", nbins=21, color="address", barmode="overlay", title="D2 Portuguese Final Grade (G3) by Address (U/R)")
            st.plotly_chart(fig, use_container_width=True)
        else:
            counts = d3["Target"].value_counts().reset_index()
            counts.columns = ["Outcome", "Count"]
            fig = px.bar(counts, x="Outcome", y="Count", color="Outcome", title="D3 Higher-Education Outcome Distribution")
            st.plotly_chart(fig, use_container_width=True)

        fig1_path = FIGURES_DIR / "fig1_dataset_distributions.png"
        if fig1_path.exists():
            st.image(str(fig1_path), caption="Combined Dataset Target Distributions", use_container_width=True)

    # ------------------------------------------------------------------ Tab 2
    with tabs[1]:
        st.subheader("Multi-Seed Benchmarks (5 Seeds, 80/20 Stratified, Leak-Free Pipeline)")
        bench = tables["bench"]
        col_f1, col_f2, col_f3 = st.columns(3)
        ds_sel = col_f1.selectbox("Dataset", sorted(bench["dataset"].unique()))
        avail_tasks = sorted(bench[bench["dataset"] == ds_sel]["task"].unique())
        task_sel = col_f2.selectbox("Task", avail_tasks)
        scen_sel = col_f3.selectbox("Scenario", ["A", "B"], format_func=lambda s: "A (With Prior Grades)" if s == "A" else "B (Early Warning, No Prior Grades)")

        sub = bench[(bench["dataset"] == ds_sel) & (bench["task"] == task_sel) & (bench["scenario"] == scen_sel)].copy()
        if task_sel == "T1":
            cols = ["model", "mae_mean", "mae_std", "rmse_mean", "rmse_std", "r2_mean", "r2_std"]
            st.dataframe(sub[cols].style.format({c: "{:.4f}" for c in cols if c != "model"}), use_container_width=True)
            fig = px.bar(sub, x="model", y="rmse_mean", error_y="rmse_std", color="rmse_mean", title=f"{ds_sel}-{task_sel} Scenario {scen_sel}: RMSE (Lower is Better)")
            st.plotly_chart(fig, use_container_width=True)
        else:
            cols = ["model", "accuracy_mean", "macro_f1_mean", "macro_f1_std", "mcc_mean", "roc_auc_mean", "ece_mean"]
            st.dataframe(sub[cols].style.format({c: "{:.4f}" for c in cols if c != "model"}), use_container_width=True)
            fig = px.bar(sub, x="model", y="macro_f1_mean", error_y="macro_f1_std", color="macro_f1_mean", title=f"{ds_sel}-{task_sel} Scenario {scen_sel}: Macro-F1 (Higher is Better)")
            st.plotly_chart(fig, use_container_width=True)

        if "wilcoxon" in tables:
            st.markdown("### Statistical Significance (Wilcoxon Signed-Rank + Holm Correction)")
            st.dataframe(tables["wilcoxon"], use_container_width=True)

    # ------------------------------------------------------------------ Tab 3
    with tabs[2]:
        st.subheader("Ablations, Cross-Subject Transfer & Subgroup Fairness")
        if "ablation" in tables:
            st.markdown("#### E3: Ablation & Probability Calibration Study (Scenario A)")
            st.dataframe(tables["ablation"], use_container_width=True)
            ab_fig = FIGURES_DIR / "fig4_ablation_and_calibration.png"
            if ab_fig.exists():
                st.image(str(ab_fig), use_container_width=True)

        if "cross" in tables:
            st.markdown("#### E4: Cross-Subject Transfer (Overlapping Students Excluded)")
            st.dataframe(tables["cross"], use_container_width=True)

        if "fair" in tables:
            st.markdown("#### E7: Subgroup Fairness Audit")
            st.dataframe(tables["fair"], use_container_width=True)

    # ------------------------------------------------------------------ Tab 4
    with tabs[3]:
        st.subheader("Model Explainability: SHAP vs Learned M4 Static Gate Weights")
        exp_sel = st.selectbox(
            "Select Setting",
            [
                ("D1-T3 Scenario A", "shap_d1_a", "gate_d1_a"),
                ("D1-T3 Scenario B (Early Warning)", "shap_d1_b", None),
                ("D3-T4 Scenario A", "shap_d3_a", "gate_d3_a"),
                ("D3-T4 Scenario B (Early Warning)", "shap_d3_b", None),
            ],
            format_func=lambda x: x[0],
        )
        _, shap_key, gate_key = exp_sel
        if shap_key in tables:
            df_s = tables[shap_key].head(15)
            fig_s = px.bar(df_s.iloc[::-1], x="mean_abs_shap", y="feature", orientation="h", title=f"Top 15 Features by Mean |SHAP| ({exp_sel[0]})")
            st.plotly_chart(fig_s, use_container_width=True)
            st.dataframe(df_s, use_container_width=True)
        if gate_key and gate_key in tables:
            df_g = tables[gate_key].head(15)
            fig_g = px.bar(df_g.iloc[::-1], x="mean_gate_weight", y="feature", orientation="h", title=f"M4 Learned Static Feature-Gate Weights ({exp_sel[0]})", color="mean_gate_weight")
            st.plotly_chart(fig_g, use_container_width=True)

    # ------------------------------------------------------------------ Tab 5
    with tabs[4]:
        st.subheader("Live Student Risk Predictor & Local SHAP Explanation")
        if not bundle:
            st.info("Trained demo bundle not found.")
            return

        c_set1, c_set2 = st.columns(2)
        ds_pred = c_set1.selectbox("Subject Dataset", ["D1 (Math)", "D2 (Portuguese)"])
        scen_pred = c_set2.radio(
            "Prediction Mode",
            ["A", "B"],
            format_func=lambda s: "Scenario A (Mid-Term: includes G1 & G2)" if s == "A" else "Scenario B (Early Warning: before grades arrive)",
            horizontal=True,
        )
        ds_code = "D1" if ds_pred.startswith("D1") else "D2"
        key = f"{ds_code}_T3_{scen_pred}"
        entry = bundle[key]
        prep = entry["prep"]
        class_names = entry["class_names"]
        raw_ref = d1 if ds_code == "D1" else d2

        # Build a valid default template row from dataset median/mode
        default_row = {}
        for col in raw_ref.columns:
            if col == "G3":
                continue
            if pd.api.types.is_numeric_dtype(raw_ref[col]):
                default_row[col] = float(raw_ref[col].median())
            else:
                default_row[col] = raw_ref[col].mode().iloc[0]

        with st.form("live_student_form"):
            col_a, col_b, col_c, col_d = st.columns(4)
            studytime = col_a.slider("Weekly Study Time (1-4)", 1, 4, 2)
            failures = col_b.slider("Past Class Failures (0-3)", 0, 3, 0)
            absences = col_c.number_input("Absences (days)", 0, 75, 4)
            goout = col_d.slider("Going Out with Friends (1-5)", 1, 5, 3)

            col_e, col_f, col_g, col_h = st.columns(4)
            schoolsup = col_e.selectbox("Extra School Support", ["no", "yes"])
            higher = col_f.selectbox("Wants Higher Education", ["yes", "no"])
            internet = col_g.selectbox("Home Internet Access", ["yes", "no"])
            medu = col_h.slider("Mother's Education (0-4)", 0, 4, 2)

            if scen_pred == "A":
                col_g1, col_g2 = st.columns(2)
                g1 = col_g1.slider("Period 1 Grade G1 (0-20)", 0, 20, 12)
                g2 = col_g2.slider("Period 2 Grade G2 (0-20)", 0, 20, 12)
            else:
                g1, g2 = 12, 12

            submitted = st.form_submit_button("Predict Academic Performance", use_container_width=True)

        if submitted:
            row = dict(default_row)
            row.update(
                {
                    "studytime": studytime,
                    "failures": failures,
                    "absences": absences,
                    "goout": goout,
                    "schoolsup": schoolsup,
                    "higher": higher,
                    "internet": internet,
                    "Medu": medu,
                    "G1": g1,
                    "G2": g2,
                }
            )
            df_in = pd.DataFrame([row])
            X_full, X_static, seq_s = prep.transform_for_inference(df_in)

            xgb_probs = entry["xgb"].predict_proba(X_full)[0]
            if scen_pred == "A" and entry["m4"] is not None:
                deep_label = "Hybrid HSTN (M4)"
                deep_probs = _predict_deep_probs(entry["m4"], X_static, seq_s)
            else:
                deep_label = "Deep MLP (M1)"
                deep_probs = _predict_deep_probs(entry["m1"], X_full, None)

            col_r1, col_r2 = st.columns(2)
            with col_r1:
                st.markdown(f"#### {deep_label} Prediction")
                pred_idx = int(np.argmax(deep_probs))
                st.success(f"Predicted Tier: **{class_names[pred_idx]}** ({deep_probs[pred_idx]*100:.1f}% confidence)")
                prob_df = pd.DataFrame({"Performance Class": class_names, "Probability": deep_probs})
                st.plotly_chart(px.bar(prob_df, x="Performance Class", y="Probability", range_y=[0, 1], color="Performance Class"), use_container_width=True)

            with col_r2:
                st.markdown("#### Tuned XGBoost Prediction & Local SHAP")
                xgb_idx = int(np.argmax(xgb_probs))
                st.info(f"XGBoost Tier: **{class_names[xgb_idx]}** ({xgb_probs[xgb_idx]*100:.1f}% confidence)")
                explainer = shap.TreeExplainer(entry["xgb"])
                sv = explainer.shap_values(X_full)
                if isinstance(sv, list):
                    local_sv = sv[xgb_idx][0]
                elif sv.ndim == 3:
                    local_sv = sv[0, :, xgb_idx]
                else:
                    local_sv = sv[0]
                shap_local_df = (
                    pd.DataFrame({"Feature": entry["feature_names"], "SHAP Impact": local_sv})
                    .assign(abs_val=lambda d: d["SHAP Impact"].abs())
                    .sort_values("abs_val", ascending=False)
                    .head(10)
                    .iloc[::-1]
                )
                st.plotly_chart(
                    px.bar(shap_local_df, x="SHAP Impact", y="Feature", orientation="h", title="Top 10 Local Drivers for This Student"),
                    use_container_width=True,
                )

            final_tier = class_names[pred_idx]
            if final_tier == "Low":
                st.warning("Advising Recommendation: High academic risk detected. Schedule early mentor check-in, target past-failure gaps, and monitor attendance closely.")
            elif final_tier == "Medium":
                st.info("Advising Recommendation: Moderate standing. Encourage structured weekly study blocks and targeted review before final exams.")
            else:
                st.success("Advising Recommendation: Strong trajectory. Maintain current study consistency and consider enrichment/peer-mentoring.")


if __name__ == "__main__":
    main()
