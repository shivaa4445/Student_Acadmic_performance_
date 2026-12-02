"""Convert submission Markdown files and SCOPUS paper into formatted Word (.docx) documents."""

from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor

from src.config import FIGURES_DIR, SUBMISSIONS_DIR


def _add_inline_runs(paragraph, text: str) -> None:
    """Render **bold**, *italic*, and `code` cleanly without raw markdown symbols."""
    # Clean LaTeX inline wrappers for Word readability
    text = text.replace(r"\rightarrow", "→").replace(r"\ge", "≥").replace(r"\le", "≤")
    text = text.replace(r"\times", "×").replace("$R^2$", "R²").replace("$", "")
    parts = re.split(r"(\*\*.*?\*\*|`.*?`)", text)
    for part in parts:
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            run = paragraph.add_run(part[2:-2])
            run.bold = True
        elif part.startswith("`") and part.endswith("`"):
            run = paragraph.add_run(part[1:-1])
            run.font.name = "Consolas"
            run.font.size = Pt(10)
        else:
            paragraph.add_run(part)


def _add_markdown_table(doc: Document, table_lines: list[str]) -> None:
    rows_raw = []
    for line in table_lines:
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        # Skip separator row like :---: | ---
        if all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
            continue
        rows_raw.append(cells)
    if not rows_raw:
        return

    n_cols = max(len(r) for r in rows_raw)
    table = doc.add_table(rows=len(rows_raw), cols=n_cols)
    table.style = "Table Grid"
    for i, row_cells in enumerate(rows_raw):
        for j in range(n_cols):
            val = row_cells[j] if j < len(row_cells) else ""
            cell = table.cell(i, j)
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(2)
            _add_inline_runs(p, val)
            for r in p.runs:
                r.font.size = Pt(9.5)
                if i == 0:
                    r.bold = True
    doc.add_paragraph("")


def md_to_docx(md_path: Path, docx_path: Path, embed_figures: bool = False) -> None:
    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(11.5)

    lines = md_path.read_text(encoding="utf-8").splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if not stripped or stripped == "---":
            i += 1
            continue

        # Table block
        if stripped.startswith("|") and "|" in stripped[1:]:
            tbl_lines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i])
                i += 1
            _add_markdown_table(doc, tbl_lines)
            continue

        # Headings
        if stripped.startswith("# "):
            p = doc.add_heading(stripped[2:].strip(), level=0)
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        elif stripped.startswith("## "):
            doc.add_heading(stripped[3:].strip(), level=1)
        elif stripped.startswith("### "):
            doc.add_heading(stripped[4:].strip(), level=2)
        elif stripped.startswith("#### "):
            doc.add_heading(stripped[5:].strip(), level=3)
        elif stripped.startswith("- ") or stripped.startswith("* "):
            p = doc.add_paragraph(style="List Bullet")
            _add_inline_runs(p, stripped[2:].strip())
        elif re.match(r"^\d+\.\s+", stripped):
            content = re.sub(r"^\d+\.\s+", "", stripped)
            p = doc.add_paragraph(style="List Number")
            _add_inline_runs(p, content)
        elif stripped.startswith("*(") and stripped.endswith(")*"):
            # Embed referenced figures when requested
            p = doc.add_paragraph()
            run = p.add_run(stripped[2:-2])
            run.italic = True
            run.font.color.rgb = RGBColor(90, 100, 115)
            if embed_figures:
                for fname in re.findall(r"(fig[0-9a-zA-Z_]+\.png)", stripped):
                    fpath = FIGURES_DIR / fname
                    if fpath.exists():
                        doc.add_picture(str(fpath), width=Inches(6.2))
        else:
            p = doc.add_paragraph()
            _add_inline_runs(p, stripped)

        i += 1

    doc.save(str(docx_path))
    print(f"Created {docx_path.name}")


def build_scopus_paper_docx() -> None:
    """Create a clean, formatted Word (.docx) version of the SCOPUS Conference Paper."""
    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(10.5)

    title = doc.add_heading(
        "Leak-Free Hybrid Static–Temporal Prediction of Student Academic Performance with Feature-Gate Explainability and Calibration",
        level=0,
    )
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER

    auth = doc.add_paragraph()
    auth.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = auth.add_run(
        "Shiva Pandey (23SCSE1410200), Ujjwal Mishra (23SCSE1410268), and Mr. Goutam Patidar (Faculty Guide)\n"
        "School of Computer Science & Engineering, Galgotias University, Greater Noida, India"
    )
    r.italic = True
    r.font.size = Pt(10)

    doc.add_heading("Abstract", level=1)
    doc.add_paragraph(
        "Early identification of academically at-risk students supports timely advising and directly advances Sustainable Development Goal 4 (Quality Education). "
        "However, many educational data mining studies evaluate only a single small dataset, apply scaling or oversampling prior to train–test splitting, or rely on prior period grades that mask how well behavioral and enrolment features perform before exam scores exist. "
        "We present a strictly leak-free benchmarking framework across three public UCI datasets totaling 5,468 student records: Secondary Mathematics (n=395), Secondary Portuguese (n=649), and Higher-Education Dropout and Academic Success (n=4,424). "
        "We evaluate six classical machine learning baselines alongside four deep neural architectures, including a proposed Gated Hybrid Static–Temporal Network (HSTN-GA) that pairs a feature-gated static MLP branch with a BiLSTM–GRU temporal branch and post-hoc temperature scaling. "
        "Across five random seeds, our experiments quantify the sharp drop from full-history prediction (Scenario A) to early-warning prediction without prior grades (Scenario B), where R² falls from 0.848 to 0.210 on Mathematics and Macro-F1 drops from 0.711 to 0.569 on Higher Education. "
        "On the larger higher-education cohort, HSTN-GA achieves 0.707 Macro-F1 (0.750 accuracy, 0.031 ECE), outperforming all other deep baselines and matching tuned XGBoost (p_Holm=0.091), while transferring more accurately across non-overlapping secondary subjects (0.944 vs. 0.800 pass/fail accuracy). "
        "Finally, SHAP attribution and subgroup fairness audits reveal actionable early-warning drivers and highlight calibration and equity considerations for human-in-the-loop advising."
    )

    p_kw = doc.add_paragraph()
    rk = p_kw.add_run("Keywords: ")
    rk.bold = True
    p_kw.add_run(
        "Educational Data Mining, Student Performance Prediction, Hybrid Static–Temporal Network, Early Warning Systems, Probability Calibration, SHAP, Algorithmic Fairness"
    )

    sections = [
        (
            "1. Introduction",
            [
                "Identifying students at risk of academic failure or institutional dropout before final examinations is central to equitable secondary and higher education (SDG Goal 4). Although machine learning (ML) and deep learning (DL) models have been widely applied to educational records, published accuracy figures are frequently difficult to compare or deploy due to three methodological issues: grade-copying dominance when prior scores (G1, G2) are included, preprocessing leakage before train–test splitting, and unaddressed student overlap across Mathematics and Portuguese cohorts.",
                "Our contributions are fourfold: (1) a strictly leak-free dual-scenario protocol separating Scenario A (with prior grades) from Scenario B (early warning at enrolment); (2) the Gated Hybrid Static–Temporal Network (HSTN-GA) with validation-set temperature scaling; (3) five-seed benchmarking with 95% bootstrap confidence intervals, Wilcoxon–Holm tests, seven ablations, and overlap-excluded cross-subject transfer; and (4) SHAP, permutation, and subgroup fairness auditing.",
            ],
        ),
        (
            "2. Datasets, Methodology, and Proposed HSTN-GA",
            [
                "We evaluate D1 (UCI #320 Math, n=395), D2 (UCI #320 Portuguese, n=649), and D3 (UCI #697 Higher-Education Dropout/Success, n=4,424). Matching on 13 shared attributes identifies 370 overlapping records in D1 and 374 in D2, leaving 275 non-overlapping students in D2 and 25 in D1 for cross-subject transfer.",
                "All preprocessing (k=5 KNN imputation safeguard, log1p(absences), 1st–99th percentile clipping, z-score scaling, one-hot/embedding encoding) is fitted strictly on training folds after a stratified 80/20 split. Six classical baselines (Linear/Logistic Regression, Decision Tree, KNN, RBF SVM, Random Forest, XGBoost) are tuned via Optuna TPE and compared against four PyTorch models (M1 Deep MLP, M2 Embedding-MLP, M3 Stacked LSTM–GRU, and M4 HSTN-GA). M4 applies a learnable sigmoid feature gate to static features before Dense(128→64), concatenates a BiLSTM(64)→GRU(32) temporal branch, and calibrates probabilities via temperature scaling.",
            ],
        ),
        (
            "3. Experimental Results and Discussion",
            [
                "Removing prior grades in Scenario B causes R² to drop from 0.848 to 0.210 on D1 and from 0.824 to 0.350 on D2, while Macro-F1 drops by 14–37 points across classification tasks. On D3 (n=4,424), HSTN-GA achieves 0.707 Macro-F1 (0.750 accuracy, 0.031 ECE), surpassing M1 (0.701), M2 (0.689), M3 (0.674), Random Forest (0.698), SVM (0.704), and Logistic Regression (0.705), and remaining statistically tied with XGBoost (p_Holm=0.091).",
                "Ablations confirm that removing the temporal branch collapses Macro-F1 by 39.1 points on D1-T3 and 15.0 points on D3-T4, while 95%-variance PCA degrades performance across all datasets. In cross-subject transfer on non-overlapping students, HSTN-GA outperforms XGBoost (D2→D1 T2 accuracy 0.944 vs. 0.800; D1→D2 T2 accuracy 0.854 vs. 0.840). SHAP identifies past failures, absences, outings, and school support as top Scenario B early-warning drivers in D1, and tuition status, scholarship status, and enrollment age in D3. Subgroup fairness checks show tight gender parity on D1-T3 and D3-T4 Scenario A, while flagging an 0.082 Macro-F1 gap across scholarship status in D3 Scenario B.",
            ],
        ),
        (
            "4. Conclusion",
            [
                "We presented a leak-free, multi-dataset benchmark and a Gated Hybrid Static–Temporal Network (HSTN-GA) with temperature-scaled calibration for student performance prediction. Our findings highlight the importance of separating Scenario B early warning from grade-assisted prediction and embedding SHAP and fairness audits into human-in-the-loop advising.",
            ],
        ),
    ]

    for heading, paras in sections:
        doc.add_heading(heading, level=1)
        for text in paras:
            doc.add_paragraph(text)

    for fig_name, cap in [
        ("fig2_scenario_a_vs_b_macro_f1.png", "Figure 1: Scenario A vs. Scenario B Macro-F1 Comparison"),
        ("fig4_ablation_and_calibration.png", "Figure 2: Ablation Study & Calibration (ECE) Impact"),
        ("fig6_shap_d1_scen_b_early_warning.png", "Figure 3: Early-Warning SHAP Drivers (D1 Scenario B)"),
    ]:
        fpath = FIGURES_DIR / fig_name
        if fpath.exists():
            doc.add_picture(str(fpath), width=Inches(5.8))
            pc = doc.add_paragraph(cap)
            pc.alignment = WD_ALIGN_PARAGRAPH.CENTER

    out = SUBMISSIONS_DIR / "05_SCOPUS_Conference_Paper.docx"
    doc.save(str(out))
    print(f"Created {out.name}")


def main() -> None:
    md_to_docx(
        SUBMISSIONS_DIR / "01_Topic_Finalization_and_Methodology_Summary.md",
        SUBMISSIONS_DIR / "01_Topic_Finalization_and_Methodology_Summary.docx",
    )
    md_to_docx(
        SUBMISSIONS_DIR / "02_Viva_QA_and_TRL_Status.md",
        SUBMISSIONS_DIR / "02_Viva_QA_and_TRL_Status.docx",
    )
    md_to_docx(
        SUBMISSIONS_DIR / "03_Chapter4_Result_Analysis.md",
        SUBMISSIONS_DIR / "03_Chapter4_Result_Analysis.docx",
        embed_figures=True,
    )
    md_to_docx(
        SUBMISSIONS_DIR / "04_Chapter5_Conclusion_and_First_Draft.md",
        SUBMISSIONS_DIR / "04_Chapter5_Conclusion_and_First_Draft.docx",
    )
    build_scopus_paper_docx()


if __name__ == "__main__":
    main()
