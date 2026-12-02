# Capstone Viva Preparation, Q&A Guide & TRL / Submission Status

**Project ID:** `SUAI-297` | **Title:** Student Academic Performance Prediction Using Machine Learning and Deep Learning  
**Authors:** Shiva Pandey (`23SCSE1410200`) & Ujjwal Mishra (`23SCSE1410268`) | **Guide:** Mr. Goutam Patidar

---

## 1. Technology Readiness Level (TRL) & Submission Status
- **Current TRL:** **TRL 4 — Component/System Validated in Laboratory/Benchmark Environment**
  - End-to-end leak-free ML/DL pipeline implemented in modular Python (`src/`).
  - Validated empirically across 3 public UCI datasets (`n = 395`, `n = 649`, `n = 4,424`) over 5 seeds, 14 dataset-task-scenario combinations, ablations, cross-subject transfer, SHAP explainability, and subgroup fairness audits.
  - Working interactive **5-tab Streamlit web application** (`app.py`) providing live Scenario A & Scenario B predictions with per-student SHAP explanations and advising guidance.
- **ProjectFlow Checklist:**
  - Problem Identification & Literature Review: **Completed (20/20)**
  - Topic Finalization: **Ready** (`submissions/01_Topic_Finalization_and_Methodology_Summary.md`)
  - Research Methodology (Chapter 3): **Completed & Implemented**
  - Result Analysis (Chapter 4): **Generated from real experimental outputs** (`submissions/03_Chapter4_Result_Analysis.md`)
  - Conclusion & First Draft (Chapter 5): **Ready** (`submissions/04_Chapter5_Conclusion_and_First_Draft.md`)
  - Presentation & Viva Deck: **Ready** (`submissions/Capstone_Presentation_SUAI297.pptx`)
  - SCOPUS Conference Paper Draft: **Ready** (`submissions/05_SCOPUS_Conference_Paper_Draft.tex` & `.md`)

---

## 2. Anticipated Examiner / Viva Questions & Concise Answers

### Q1. How is your project different from existing GitHub student-performance predictors or Zeng & Yang (2026)?
- Existing simple predictors use a single small dataset, mix all features together, and train basic models on one random split.
- Compared to Zeng & Yang (2026) (who used a single 2,000-record Kaggle dataset with Dove-tuned LSTM–GRU and pre-split PCA/outlier steps), our work:
  1. Evaluates across **3 established UCI datasets** (secondary Math & Portuguese + 4,424-student higher-ed cohort) plus **cross-subject transfer**.
  2. Separates **Scenario A (with prior grades)** from **Scenario B (early warning before grades arrive)**.
  3. Enforces **strict split-first leak prevention** and excludes overlapping D1/D2 students in cross-subject evaluation.
  4. Introduces a **Gated Hybrid Static–Temporal Network (`M4`)** with **Temperature Scaling calibration** (ECE).
  5. Adds **SHAP + Permutation explainability**, **subgroup fairness**, and **Wilcoxon–Holm statistical testing**.

### Q2. Why did you include Scenario B if accuracy is lower than Scenario A?
- In Scenario A, `G1` and `G2` correlate strongly with `G3`, so almost any model achieves high scores simply by extrapolating past grades.
- However, once `G2` arrives, the term is already nearly over. **Scenario B** tests whether behavioral, demographic, and family features alone can flag at-risk students *before* mid-term grades exist—which is the real-world early-warning problem teachers face.

### Q3. Why do tree ensembles (XGBoost / Random Forest) sometimes match or outperform deep neural networks on D1 and D2?
- Tabular datasets with small sample sizes (`n = 395` and `n = 649`) and heterogeneous discrete/ordinal features strongly favor axis-aligned tree splits (Grinsztajn et al., 2022).
- On the larger `D3` cohort (`n = 4,424`) with richer multi-semester temporal structure, our Hybrid Static–Temporal Network benefits from representation learning and sequence modeling. Reporting when classical tree ensembles match or beat deep networks on small tabular data is an honest, scientifically valuable finding.

### Q4. How did you ensure there is NO data leakage in your pipeline?
1. The stratified `80/20` train–test split occurs **before** any imputation, percentile clipping, z-score scaling, encoding, PCA, or SMOTE-NC resampling.
2. All transformers (`KNNImputer`, `StandardScaler`, `OneHotEncoder`, `PCA`) are fitted strictly on training data and applied unchanged to validation/test data.
3. `SMOTE-NC` (tested in ablations) is applied strictly inside the training set, never on validation or test sets.
4. For cross-subject transfer (`D1 <-> D2`), students matched on 13 shared socio-demographic attributes are excluded from the target evaluation set.

### Q5. Why did you use Macro-F1, MCC, and Wilcoxon signed-rank tests instead of just Accuracy and t-tests?
- Accuracy is misleading on imbalanced educational outcomes (e.g., `D3` has 2,209 Graduates vs 794 Enrolled). **Macro-F1** and **Matthews Correlation Coefficient (MCC)** treat minority at-risk classes fairly.
- **Wilcoxon signed-rank test with Holm–Bonferroni correction** (Demšar, 2006) is non-parametric and does not assume normally distributed fold/seed differences across multiple datasets and model comparisons.

### Q6. What are the ethical considerations and limitations of deploying this system?
- Models are intended strictly for **human-in-the-loop academic advising**, never automated grading, admission rejection, or disciplinary action.
- Sensitive attributes (`sex`, `address`, `school`, `Scholarship holder`) are audited for subgroup performance gaps to detect potential fairness disparities before deployment.
