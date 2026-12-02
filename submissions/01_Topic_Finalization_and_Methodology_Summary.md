# Topic Finalization & Research Methodology Summary (ProjectFlow Submission)

- **Project ID:** `SUAI-297`
- **Academic Session:** Odd 2026–2027 | B.Tech CSE (AI), Semester VII
- **Institution:** School of Computer Science & Engineering, Galgotias University
- **Submitted By:**
  - Shiva Pandey (Enrollment: `23131410191`, Admission: `23SCSE1410200`)
  - Ujjwal Mishra (Enrollment: `23131410214`, Admission: `23SCSE1410268`)
- **Faculty Guide:** Mr. Goutam Patidar
- **SDG Alignment:** Goal 4 — Quality Education (Early identification of academically at-risk students for timely advising)
- **Publication Target:** SCOPUS Conference

---

## 1. Finalized Topic
**Approved Title:**  
*Student Academic Performance Prediction Using Machine Learning and Deep Learning*

**Technical Sub-title (Framework Focus):**  
*A Leak-Free Hybrid Static–Temporal Neural Framework with Feature-Gate Explainability and Calibration*

---

## 2. Problem Statement Summary
Educational institutions commonly detect struggling or dropout-prone students only after semester-end examinations, by which time academic deficits are difficult to reverse. Prior predictive studies often suffer from three limitations:
1. **Grade-copying bias:** Prior period grades (`G1`, `G2`, or earlier semester credits) dominate models, obscuring how well behavioral and socio-demographic factors perform in an early-warning setting before grades exist.
2. **Evaluation leakage:** Global scaling, imputation, or resampling (e.g., SMOTE) applied prior to train–test splitting, or overlapping students shared across Math and Portuguese courses, artificially inflates reported accuracy.
3. **Lack of probability calibration and fairness auditing:** Uncalibrated confidence scores and untested subgroup disparities limit safe deployment in academic advising.

---

## 3. Summary of Research Methodology (Distinctive Contributions)
Our implementation executes an eight-stage, strictly leak-free pipeline across **three public UCI datasets** (**5,468 total student records**):
- **D1:** UCI #320 Student Performance — Mathematics (`n = 395`, 33 attributes; tasks `T1` regression, `T2` pass/fail, `T3` 3-tier L/M/H)
- **D2:** UCI #320 Student Performance — Portuguese (`n = 649`, 33 attributes; tasks `T1`, `T2`, `T3`)
- **D3:** UCI #697 Predict Students' Dropout and Academic Success (`n = 4,424`, 36 features; task `T4` 3-class Dropout/Enrolled/Graduate)

### Key Methodological Pillars
1. **Dual-Scenario Evaluation:**
   - **Scenario A (Full-History):** Includes prior period grades (`G1`, `G2` in D1/D2; 1st and 2nd semester curricular features in D3).
   - **Scenario B (Early-Warning):** Removes prior academic grades/semester outcomes so models rely strictly on enrolment, demographic, family, and behavioral attributes.
2. **Zero-Leakage Preprocessing:**
   - Stratified `80/20` train–test split prior to fitting any transformer.
   - `KNNImputer (k=5)` safeguard, `log1p` transform on heavy-tailed `absences`, 1st–99th percentile clipping, z-score standardization, and one-hot / integer embedding encoding fitted strictly on training folds.
   - Class-weighted loss (`CrossEntropyLoss` / `HuberLoss`) compared against training-fold-only `SMOTE-NC` and `PCA (95% variance)` in ablations.
   - Cross-subject overlap detection across 13 shared student attributes between D1 and D2 so cross-subject generalization tests evaluate strictly non-overlapping students.
3. **Model Suite (6 Classical Baselines + 4 Deep Architectures):**
   - **Classical:** Linear/Logistic Regression, Decision Tree, KNN, SVM (RBF), Random Forest, XGBoost (Optuna TPE tuned).
   - **Deep:** `M1` Deep MLP, `M2` Embedding-MLP, `M3` Stacked LSTM–GRU (sequence-only, Scenario A), and **`M4` Proposed Hybrid Static–Temporal Network with Feature-Gate Attention (`HSTN-GA`)**, pairing a gated static MLP branch with a `BiLSTM(64) -> GRU(32)` temporal branch and post-hoc **Temperature Scaling** on validation logits to reduce Expected Calibration Error (ECE).
4. **Statistical Rigor, Explainability & Fairness:**
   - Repeated evaluation across 5 fixed seeds (`42, 7, 21, 99, 123`) with **95% bootstrap confidence intervals** and paired **Wilcoxon signed-rank tests with Holm–Bonferroni correction**.
   - **Explainability:** SHAP feature attribution, permutation importance, and learned `M4` static gate weights.
   - **Fairness Audit:** Subgroup parity checks across gender (`sex`/`Gender`), residence (`address`), school (`school`), and financial status (`Scholarship holder`, `Displaced`).
