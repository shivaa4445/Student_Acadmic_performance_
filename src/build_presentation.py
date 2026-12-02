"""Generate Capstone Viva PowerPoint Deck (submissions/Capstone_Presentation_SUAI297.pptx) from real results."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

from src.config import FIGURES_DIR, SUBMISSIONS_DIR, TABLES_DIR

NAVY = RGBColor(15, 39, 74)
BLUE = RGBColor(37, 99, 235)
TEAL = RGBColor(13, 148, 136)
DARK = RGBColor(30, 41, 59)
MUTED = RGBColor(100, 116, 139)
LIGHT_BG = RGBColor(241, 245, 249)
WHITE = RGBColor(255, 255, 255)


def _add_header(slide, title: str, subtitle: str = "") -> None:
    # Top accent bar
    bar = slide.shapes.add_shape(1, Inches(0), Inches(0), Inches(13.333), Inches(0.14))
    bar.fill.solid()
    bar.fill.fore_color.rgb = BLUE
    bar.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.6), Inches(0.28), Inches(12.1), Inches(0.85))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(26)
    p.font.bold = True
    p.font.color.rgb = NAVY

    if subtitle:
        p2 = tf.add_paragraph()
        p2.text = subtitle
        p2.font.size = Pt(13)
        p2.font.color.rgb = MUTED

    # Footer
    ft = slide.shapes.add_textbox(Inches(0.6), Inches(7.1), Inches(12.1), Inches(0.3))
    fp = ft.text_frame.paragraphs[0]
    fp.text = "Project ID: SUAI-297 | Galgotias University (B.Tech CSE-AI, Sem VII) | Shiva Pandey & Ujjwal Mishra"
    fp.font.size = Pt(10)
    fp.font.color.rgb = MUTED


def _add_bullets(slide, left: float, top: float, width: float, height: float, items: list[str], font_size: int = 15) -> None:
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, text in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = f"•  {text}"
        p.font.size = Pt(font_size)
        p.font.color.rgb = DARK
        p.space_after = Pt(8)


def _add_table(slide, left: float, top: float, width: float, height: float, df: pd.DataFrame, font_size: int = 11) -> None:
    rows, cols = len(df) + 1, len(df.columns)
    table_shape = slide.shapes.add_table(rows, cols, Inches(left), Inches(top), Inches(width), Inches(height))
    table = table_shape.table

    for j, col_name in enumerate(df.columns):
        cell = table.cell(0, j)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        p = cell.text_frame.paragraphs[0]
        p.text = str(col_name)
        p.font.bold = True
        p.font.size = Pt(font_size)
        p.font.color.rgb = WHITE

    for i in range(len(df)):
        for j in range(cols):
            cell = table.cell(i + 1, j)
            if i % 2 == 1:
                cell.fill.solid()
                cell.fill.fore_color.rgb = LIGHT_BG
            p = cell.text_frame.paragraphs[0]
            p.text = str(df.iloc[i, j])
            p.font.size = Pt(font_size)
            p.font.color.rgb = DARK


def build_deck() -> Path:
    bench = pd.read_csv(TABLES_DIR / "benchmark_summary.csv")
    ablation = pd.read_csv(TABLES_DIR / "ablation_summary.csv")
    cross = pd.read_csv(TABLES_DIR / "cross_subject_transfer.csv")
    fair = pd.read_csv(TABLES_DIR / "subgroup_fairness.csv")
    shap_d1_b = pd.read_csv(TABLES_DIR / "shap_importance_D1_T3_B.csv")
    shap_d3_b = pd.read_csv(TABLES_DIR / "shap_importance_D3_T4_B.csv")

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # 1. Title Slide
    s1 = prs.slides.add_slide(blank)
    bg = s1.shapes.add_shape(1, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg.fill.solid()
    bg.fill.fore_color.rgb = NAVY
    bg.line.fill.background()

    accent = s1.shapes.add_shape(1, Inches(0.8), Inches(1.3), Inches(1.2), Inches(0.08))
    accent.fill.solid()
    accent.fill.fore_color.rgb = TEAL
    accent.line.fill.background()

    tb = s1.shapes.add_textbox(Inches(0.8), Inches(1.6), Inches(11.6), Inches(4.5))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "CAPSTONE PROJECT REVIEW & VIVA PRESENTATION  |  ODD 2026–2027"
    p.font.size = Pt(14)
    p.font.bold = True
    p.font.color.rgb = RGBColor(147, 197, 253)

    p2 = tf.add_paragraph()
    p2.text = "Student Academic Performance Prediction Using Machine Learning and Deep Learning"
    p2.font.size = Pt(34)
    p2.font.bold = True
    p2.font.color.rgb = WHITE
    p2.space_before = Pt(14)

    p3 = tf.add_paragraph()
    p3.text = "A Leak-Free Hybrid Static–Temporal Neural Framework with Feature-Gate Explainability & Calibration"
    p3.font.size = Pt(18)
    p3.font.color.rgb = RGBColor(203, 213, 225)
    p3.space_before = Pt(10)

    p4 = tf.add_paragraph()
    p4.text = (
        "\nProject ID: SUAI-297   |   SDG Goal 4: Quality Education   |   Target: SCOPUS Conference\n"
        "Submitted by: Shiva Pandey (23SCSE1410200 / 23131410191) & Ujjwal Mishra (23SCSE1410268 / 23131410214)\n"
        "School of Computer Science & Engineering, Galgotias University   |   Faculty Guide: Mr. Goutam Patidar"
    )
    p4.font.size = Pt(14)
    p4.font.color.rgb = RGBColor(226, 232, 240)
    p4.space_before = Pt(28)

    # 2. Problem Statement & Motivation
    s2 = prs.slides.add_slide(blank)
    _add_header(s2, "Problem Statement & Motivation", "Addressing SDG Goal 4 through early, interpretable academic risk detection")
    _add_bullets(
        s2,
        0.7,
        1.35,
        11.9,
        5.4,
        [
            "Late Intervention Gap: Traditional academic monitoring relies on final or mid-term exams, flagging struggling students after learning gaps have already compounded.",
            "Grade-Copying Trap in Existing Studies: Many prior ML papers include prior period grades (G1, G2) without evaluating an early-warning setting—masking how well behavioral and socio-academic features predict risk on their own.",
            "Methodological Limitations in Literature: Single-dataset evaluation, pre-split scaling/resampling leakage, uncalibrated probability outputs, and lack of subgroup fairness checks limit real institutional deployment.",
            "Our Goal (SUAI-297): Build a unified, leak-free, multi-dataset benchmark comparing 6 classical ML models and 4 deep neural architectures (including our proposed Gated Hybrid Static–Temporal Network) across both Full-History (Scenario A) and Early-Warning (Scenario B) settings.",
        ],
        font_size=16,
    )

    # 3. Novelty & Comparison with Reference Literature
    s3 = prs.slides.add_slide(blank)
    _add_header(s3, "Methodological Contributions & Distinctiveness", "How our framework advances beyond baseline & reference studies")
    comp_df = pd.DataFrame(
        {
            "Dimension": [
                "Datasets & Scope",
                "Early-Warning Rigor",
                "Leakage Prevention",
                "Neural Architecture",
                "Calibration & Stats",
                "Explainability & Fairness",
            ],
            "Typical Prior / Reference Studies": [
                "Single dataset (e.g., 1 Kaggle/school file)",
                "All features mixed; prior grades dominate",
                "Global scaling / SMOTE before train-test split",
                "Plain MLP or LSTM-GRU on all features",
                "Accuracy only; single random split",
                "No local attribution or demographic fairness check",
            ],
            "Our Framework (SUAI-297)": [
                "3 UCI datasets (D1=395, D2=649, D3=4,424) + cross-subject transfer",
                "Explicit Scenario A (with prior grades) vs Scenario B (enrolment/behavioral only)",
                "Strict split-first fitting + overlap exclusion (370+ matched D1/D2 students)",
                "Hybrid Static–Temporal Net (Gated Attention Static + BiLSTM–GRU Temporal)",
                "5-seed 80/20 + Temp-Scaled ECE + 95% Bootstrap CI + Wilcoxon-Holm test",
                "SHAP + Permutation + M4 Gate Weights + Subgroup Fairness (sex, address, school)",
            ],
        }
    )
    _add_table(s3, 0.6, 1.35, 12.1, 5.2, comp_df, font_size=12)

    # 4. Datasets Overview
    s4 = prs.slides.add_slide(blank)
    _add_header(s4, "Benchmark Datasets (UCI #320 & UCI #697)", "Multi-institution evaluation across secondary and higher education")
    ds_df = pd.DataFrame(
        {
            "ID": ["D1", "D2", "D3"],
            "Dataset": ["Student Performance (Math)", "Student Performance (Portuguese)", "Dropout & Academic Success"],
            "Source": ["UCI #320", "UCI #320", "UCI #697"],
            "Records": ["395", "649", "4,424"],
            "Tasks": ["T1 (G3 Reg), T2 (Pass/Fail), T3 (L/M/H)", "T1 (G3 Reg), T2 (Pass/Fail), T3 (L/M/H)", "T4 (Dropout / Enrolled / Graduate)"],
        }
    )
    _add_table(s4, 0.6, 1.25, 12.1, 1.9, ds_df, font_size=11)
    fig1 = FIGURES_DIR / "fig1_dataset_distributions.png"
    if fig1.exists():
        s4.shapes.add_picture(str(fig1), Inches(0.8), Inches(3.35), width=Inches(11.7))

    # 5. Architecture & Leak-Free Pipeline
    s5 = prs.slides.add_slide(blank)
    _add_header(s5, "Proposed Hybrid Static–Temporal Framework (HSTN-GA)", "Dual-branch neural design with gated static attention and calibrated outputs")
    _add_bullets(
        s5,
        0.65,
        1.3,
        6.1,
        5.5,
        [
            "Leak-Free Preprocessing: Stratified 80/20 split first -> KNN imputer safeguard -> log1p(absences) -> 1st–99th percentile clipping -> z-score scaling -> one-hot / embeddings (fit on train only).",
            "Static Branch (M4): Learnable Feature-Gate Attention σ(W·x) multiplies static socio-demographic & behavioral inputs, followed by Dense(128) → BN → ReLU/GELU → Dropout → Dense(64).",
            "Temporal Branch (M4, Scenario A): BiLSTM(64) → GRU(32) processes ordered grade/semester sequences ([G1, G2] for D1/D2; [Sem1, Sem2] for D3).",
            "Fusion & Calibration: Concatenated 96-dim representation → Dense(64) → Dropout → Output logits, followed by validation-set Temperature Scaling to minimize ECE.",
            "Training Protocol: Huber loss (T1) / class-weighted Cross-Entropy (T2–T4), AdamW + ReduceLROnPlateau + Early Stopping, Optuna TPE tuning, 5 fixed seeds (42, 7, 21, 99, 123).",
        ],
        font_size=13,
    )
    # Visual block diagram on right
    blocks = [
        ("Static Features (Demographic, Behavioral)", BLUE, 1.45),
        ("Feature-Gate Attention  +  Dense(128→64)", TEAL, 2.35),
        ("Temporal Sequence (G1→G2 / Sem1→Sem2)", BLUE, 3.35),
        ("BiLSTM(64)  →  GRU(32)", TEAL, 4.25),
        ("Fusion Dense(64)  →  Temp-Scaled Output", NAVY, 5.25),
    ]
    for label, col_rgb, top_y in blocks:
        sh = s5.shapes.add_shape(1, Inches(7.1), Inches(top_y), Inches(5.6), Inches(0.72))
        sh.fill.solid()
        sh.fill.fore_color.rgb = col_rgb
        sh.line.fill.background()
        p = sh.text_frame.paragraphs[0]
        p.text = label
        p.alignment = PP_ALIGN.CENTER
        p.font.size = Pt(13)
        p.font.bold = True
        p.font.color.rgb = WHITE

    # 6. Classification Results (Scenario A vs B)
    s6 = prs.slides.add_slide(blank)
    _add_header(s6, "Experimental Results: Classification (Scenario A vs Scenario B)", "5-seed mean Macro-F1 and Accuracy across D1, D2, and D3")
    fig2 = FIGURES_DIR / "fig2_scenario_a_vs_b_macro_f1.png"
    if fig2.exists():
        s6.shapes.add_picture(str(fig2), Inches(0.55), Inches(1.25), width=Inches(12.2))

    # Compact highlight table below
    hi_rows = []
    for ds, task in [("D1", "T2"), ("D1", "T3"), ("D2", "T3"), ("D3", "T4")]:
        for scen in ("A", "B"):
            sub = bench[(bench["dataset"] == ds) & (bench["task"] == task) & (bench["scenario"] == scen)]
            best = sub.sort_values("macro_f1_mean", ascending=False).iloc[0]
            hi_rows.append(
                {
                    "Setting": f"{ds}-{task} (Scen {scen})",
                    "Top Model": best["model"],
                    "Macro-F1": f"{best['macro_f1_mean']:.3f} ± {best['macro_f1_std']:.3f}",
                    "Accuracy": f"{best['accuracy_mean']:.3f}",
                    "MCC": f"{best['mcc_mean']:.3f}",
                    "ROC-AUC": f"{best['roc_auc_mean']:.3f}",
                }
            )
    _add_table(s6, 0.6, 4.7, 12.1, 2.2, pd.DataFrame(hi_rows), font_size=10)

    # 7. Regression & Confusion Matrices
    s7 = prs.slides.add_slide(blank)
    _add_header(s7, "Regression (G3 Prediction) & Confusion Analysis", "RMSE across models on D1-T1 / D2-T1 and multiclass error profiles")
    fig3 = FIGURES_DIR / "fig3_regression_rmse.png"
    fig8 = FIGURES_DIR / "fig8_confusion_matrices.png"
    if fig3.exists():
        s7.shapes.add_picture(str(fig3), Inches(0.5), Inches(1.3), width=Inches(6.2))
    if fig8.exists():
        s7.shapes.add_picture(str(fig8), Inches(6.85), Inches(1.6), width=Inches(6.0))

    reg_sub = bench[bench["task"] == "T1"].sort_values(["dataset", "scenario", "rmse_mean"])
    best_reg = reg_sub.groupby(["dataset", "scenario"], as_index=False).first()
    reg_tbl = best_reg[["dataset", "scenario", "model", "rmse_mean", "mae_mean", "r2_mean"]].copy()
    for c in ("rmse_mean", "mae_mean", "r2_mean"):
        reg_tbl[c] = reg_tbl[c].map(lambda v: f"{v:.3f}")
    reg_tbl.columns = ["Dataset", "Scenario", "Best Model", "RMSE", "MAE", "R²"]
    _add_table(s7, 0.55, 5.15, 12.2, 1.75, reg_tbl, font_size=11)

    # 8. Ablations, Calibration & Cross-Subject Transfer
    s8 = prs.slides.add_slide(blank)
    _add_header(s8, "Ablations, Calibration & Cross-Subject Transfer (E3 & E4)", "Validating each architectural component and out-of-subject generalization")
    fig4 = FIGURES_DIR / "fig4_ablation_and_calibration.png"
    if fig4.exists():
        s8.shapes.add_picture(str(fig4), Inches(0.55), Inches(1.25), width=Inches(12.2))

    cross_cls = cross[cross["task"].isin(["T2", "T3"])].copy()
    cross_show = cross_cls[["direction", "task", "scenario", "model", "n_test_non_overlap", "accuracy", "macro_f1"]].head(6).copy()
    cross_show["accuracy"] = cross_show["accuracy"].map(lambda v: f"{v:.3f}")
    cross_show["macro_f1"] = cross_show["macro_f1"].map(lambda v: f"{v:.3f}")
    cross_show.columns = ["Transfer Direction", "Task", "Scen", "Model", "Non-Overlap N", "Acc", "Macro-F1"]
    _add_table(s8, 0.55, 4.95, 12.2, 2.0, cross_show, font_size=10)

    # 9. Explainability (SHAP)
    s9 = prs.slides.add_slide(blank)
    _add_header(s9, "Explainability: What Drives Student Performance? (E6)", "Global SHAP feature importance across Scenario A and Early-Warning Scenario B")
    fig5 = FIGURES_DIR / "fig5_shap_d1_scen_a.png"
    fig6 = FIGURES_DIR / "fig6_shap_d1_scen_b_early_warning.png"
    if fig5.exists():
        s9.shapes.add_picture(str(fig5), Inches(0.55), Inches(1.3), width=Inches(6.0))
    if fig6.exists():
        s9.shapes.add_picture(str(fig6), Inches(6.75), Inches(1.3), width=Inches(6.0))

    top_d1_b = ", ".join(shap_d1_b["feature"].head(4).tolist())
    top_d3_b = ", ".join(shap_d3_b["feature"].head(4).tolist())
    _add_bullets(
        s9,
        0.65,
        5.35,
        12.0,
        1.6,
        [
            f"Scenario B Early-Warning Top Drivers (D1 Math): {top_d1_b} — actionable behavioral & prior-failure signals without waiting for G1/G2.",
            f"Scenario B Early-Warning Top Drivers (D3 Higher-Ed): {top_d3_b} — financial & enrolment cues predict institutional dropout early.",
        ],
        font_size=13,
    )

    # 10. Subgroup Fairness & Statistical Significance
    s10 = prs.slides.add_slide(blank)
    _add_header(s10, "Subgroup Fairness Audit & Statistical Significance (E7 & E8)", "Equity across demographic groups and Wilcoxon-Holm validation")
    fig7 = FIGURES_DIR / "fig7_subgroup_fairness.png"
    if fig7.exists():
        s10.shapes.add_picture(str(fig7), Inches(0.55), Inches(1.25), width=Inches(12.2))

    fair_summary = fair.groupby(["dataset_setting", "attribute"], as_index=False).agg(
        min_f1=("macro_f1", "min"),
        max_f1=("macro_f1", "max"),
    )
    fair_summary["gap"] = (fair_summary["max_f1"] - fair_summary["min_f1"]).map(lambda v: f"{v:.3f}")
    fair_summary["min_f1"] = fair_summary["min_f1"].map(lambda v: f"{v:.3f}")
    fair_summary["max_f1"] = fair_summary["max_f1"].map(lambda v: f"{v:.3f}")
    fair_summary.columns = ["Dataset / Setting", "Attribute", "Min Macro-F1", "Max Macro-F1", "Disparity Gap"]
    _add_table(s10, 0.55, 4.95, 12.2, 2.0, fair_summary.head(6), font_size=10)

    # 11. Live Dashboard, TRL & Submission Status
    s11 = prs.slides.add_slide(blank)
    _add_header(s11, "Capstone Implementation, TRL & Submission Status", "Interactive Streamlit decision-support app and ProjectFlow deliverables")
    _add_bullets(
        s11,
        0.65,
        1.35,
        12.0,
        5.5,
        [
            "Working Interactive Application (app.py): 5-tab Streamlit dashboard supporting dataset EDA, multi-seed benchmark exploration, ablation/fairness inspection, global SHAP rankings, and live student risk prediction with per-student local SHAP explanation.",
            "Technology Readiness Level (TRL 4): Full leak-free ML/DL pipeline and interactive dashboard validated across 3 real UCI benchmark datasets (5,468 total student records across D1, D2, D3).",
            "Key Empirical Takeaway: On small tabular data without prior grades (Scenario B), tuned tree ensembles (XGBoost / Random Forest) remain highly competitive with or outperform deep networks—an honest, publishable finding reported transparently.",
            "ProjectFlow Submission Status (SUAI-297): Problem Identification & Lit Review (Completed: 20/20) | Methodology (Ready) | Result Analysis (Generated from E1–E8) | Presentation & Viva Deck (Ready) | Conclusion, First Draft & SCOPUS Paper Draft (Ready).",
        ],
        font_size=15,
    )

    # 12. Conclusion & Future Work
    s12 = prs.slides.add_slide(blank)
    _add_header(s12, "Conclusion, Limitations & Future Scope", "Summary of outcomes and path to SCOPUS conference publication")
    _add_bullets(
        s12,
        0.65,
        1.4,
        12.0,
        5.3,
        [
            "Conclusion: Delivered a reproducible, leak-free Hybrid Static–Temporal framework (HSTN-GA) with calibrated probabilities, SHAP + gate explainability, and subgroup fairness auditing across 3 UCI educational datasets.",
            "Honest Limitations: D1 (n=395) and D2 (n=649) are small cohorts collected in 2005–06 from two Portuguese schools; D2→D1 non-overlapping test size is small (n=25); models serve as advising support tools, not automated grading/disciplinary systems.",
            "Future Work: Integration with real-time LMS clickstream logs (Moodle/Canvas), longitudinal semester sequences (4+ terms), and conformal prediction intervals for risk-tiered advising.",
            "Thank You! — Ready for Viva Questions & Live Dashboard Demonstration.",
        ],
        font_size=15,
    )

    out_path = SUBMISSIONS_DIR / "Capstone_Presentation_SUAI297.pptx"
    prs.save(str(out_path))
    print(f"Saved presentation to {out_path}")
    return out_path


if __name__ == "__main__":
    build_deck()
