# Chapter 4: Experimental Results and Analysis

- **Project ID:** `SUAI-297` | **Title:** Student Academic Performance Prediction Using Machine Learning and Deep Learning
- **Authors:** Shiva Pandey (`23SCSE1410200`) & Ujjwal Mishra (`23SCSE1410268`) | **Guide:** Mr. Goutam Patidar
- **Evaluation Protocol:** Five fixed seeds (`42, 7, 21, 99, 123`), stratified 80/20 train–test splits, strict train-only fitting of imputation, clipping, scaling, encoding, and validation-set temperature scaling.

---

## 4.1 Dataset Overview and Class Balance (EDA)
Three public UCI datasets totaling **5,468 student records** were evaluated:
- **D1 (UCI #320 — Mathematics):** 395 students, 33 attributes, 0 missing values.
- **D2 (UCI #320 — Portuguese):** 649 students, 33 attributes, 0 missing values.
- **D3 (UCI #697 — Higher Education Dropout & Academic Success):** 4,424 students, 36 input features, 0 missing values, imbalanced target distribution (**Graduate: 2,209**, **Dropout: 1,421**, **Enrolled: 794**).
- **Cross-Subject Overlap:** Attribute matching across 13 shared socio-demographic attributes identified **370 records in D1** and **374 records in D2** belonging to overlapping students, leaving **275 strictly non-overlapping students in D2** and **25 strictly non-overlapping students in D1** for cross-subject transfer evaluation.

*(Reference Figure: `results/figures/fig1_dataset_distributions.png`)*

---

## 4.2 E1 & E2: Benchmark Results Across Scenario A (Full-History) and Scenario B (Early-Warning)

### 4.2.1 Regression on Final Grade `G3` (`T1`, 0–20 Scale)

| Dataset | Scenario | Model | MAE (Mean ± Std) | RMSE (Mean ± Std) | $R^2$ (Mean ± Std) |
| :--- | :---: | :--- | :---: | :---: | :---: |
| **D1 (Math)** | A | **Random Forest** | **1.074 ± 0.110** | **1.810 ± 0.290** | **0.848 ± 0.042** |
| D1 (Math) | A | XGBoost | 1.124 ± 0.115 | 1.812 ± 0.267 | **0.848 ± 0.038** |
| D1 (Math) | A | Linear (Ridge) | 1.388 ± 0.146 | 2.042 ± 0.234 | 0.807 ± 0.038 |
| D1 (Math) | A | M3 Stacked LSTM–GRU | 1.325 ± 0.221 | 2.201 ± 0.339 | 0.775 ± 0.058 |
| D1 (Math) | A | M4 Hybrid HSTN (Proposed) | 1.563 ± 0.201 | 2.216 ± 0.278 | 0.773 ± 0.049 |
| D1 (Math) | A | M1 Deep MLP | 2.287 ± 0.294 | 2.778 ± 0.293 | 0.644 ± 0.068 |
| **D1 (Math)** | **B** | **XGBoost** | **3.139 ± 0.215** | **4.142 ± 0.211** | **0.210 ± 0.076** |
| D1 (Math) | B | Random Forest | 3.141 ± 0.198 | 4.179 ± 0.230 | 0.196 ± 0.085 |
| D1 (Math) | B | SVM (RBF) | 3.265 ± 0.228 | 4.280 ± 0.181 | 0.156 ± 0.081 |
| D1 (Math) | B | Linear (Ridge) | 3.399 ± 0.155 | 4.365 ± 0.137 | 0.124 ± 0.041 |
| D1 (Math) | B | M1 Deep MLP | 3.854 ± 0.252 | 4.766 ± 0.291 | -0.047 ± 0.121 |
| **D2 (Port.)** | A | **Linear (Ridge)** | 0.863 ± 0.074 | **1.349 ± 0.261** | **0.824 ± 0.080** |
| D2 (Port.) | A | XGBoost | **0.838 ± 0.103** | 1.378 ± 0.255 | 0.819 ± 0.072 |
| D2 (Port.) | A | Random Forest | 0.840 ± 0.072 | 1.382 ± 0.203 | 0.820 ± 0.059 |
| D2 (Port.) | A | M3 Stacked LSTM–GRU | 0.886 ± 0.046 | 1.408 ± 0.171 | 0.813 ± 0.055 |
| D2 (Port.) | A | M4 Hybrid HSTN (Proposed) | 0.910 ± 0.070 | 1.420 ± 0.182 | 0.809 ± 0.062 |
| **D2 (Port.)** | **B** | **Random Forest** | 1.921 ± 0.138 | **2.646 ± 0.188** | **0.350 ± 0.092** |
| D2 (Port.) | B | XGBoost | 1.940 ± 0.097 | 2.711 ± 0.172 | 0.320 ± 0.070 |
| D2 (Port.) | B | SVM (RBF) | **1.899 ± 0.083** | 2.726 ± 0.143 | 0.314 ± 0.029 |
| D2 (Port.) | B | M2 Embedding-MLP | 2.223 ± 0.128 | 2.980 ± 0.173 | 0.178 ± 0.081 |

**Key Observation (RQ2):** Removing prior grades `G1` and `G2` (Scenario A $\rightarrow$ Scenario B) causes $R^2$ to drop sharply from **0.848 to 0.210** on D1 and **0.824 to 0.350** on D2, confirming that Scenario A performance is heavily driven by grade continuity while Scenario B measures genuine early-warning signal.

*(Reference Figure: `results/figures/fig3_regression_rmse.png`)*

---

### 4.2.2 Classification Results (`T2` Pass/Fail, `T3` 3-Tier Performance, `T4` Higher-Ed Outcome)

| Setting | Scenario | Top Models | Accuracy | Macro-F1 (Mean ± Std) | MCC | ROC-AUC | ECE |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **D1-T2** | A | Logistic Regression | 0.911 | **0.903 ± 0.045** | 0.811 | 0.970 | 0.063 |
| D1-T2 | A | **M4 Hybrid HSTN** | 0.901 | **0.893 ± 0.038** | 0.794 | 0.964 | 0.061 |
| D1-T2 | A | XGBoost | 0.899 | 0.887 ± 0.033 | 0.780 | 0.967 | 0.058 |
| **D1-T2** | **B** | **Random Forest** | 0.689 | **0.644 ± 0.024** | 0.289 | 0.703 | 0.093 |
| D1-T2 | B | SVM (RBF) | 0.689 | 0.642 ± 0.042 | 0.292 | 0.724 | 0.068 |
| D1-T2 | B | XGBoost | 0.678 | 0.637 ± 0.012 | 0.277 | 0.700 | 0.068 |
| **D1-T3** | A | **XGBoost** | 0.884 | **0.889 ± 0.042** | 0.815 | 0.976 | 0.053 |
| D1-T3 | A | M3 Stacked LSTM–GRU | 0.878 | 0.884 ± 0.023 | 0.812 | 0.976 | 0.060 |
| D1-T3 | A | M4 Hybrid HSTN | 0.843 | 0.845 ± 0.033 | 0.766 | 0.964 | 0.085 |
| **D1-T3** | **B** | **Random Forest** | 0.527 | **0.516 ± 0.054** | 0.245 | 0.685 | 0.119 |
| D1-T3 | B | Logistic Regression | 0.476 | 0.481 ± 0.047 | 0.207 | 0.678 | 0.156 |
| D1-T3 | B | XGBoost | 0.468 | 0.466 ± 0.026 | 0.201 | 0.658 | 0.078 |
| D1-T3 | B | M1 Deep MLP | 0.456 | 0.456 ± 0.038 | 0.180 | 0.680 | 0.096 |
| **D2-T2** | A | **XGBoost** | 0.917 | **0.844 ± 0.033** | 0.692 | 0.963 | 0.049 |
| D2-T2 | A | M3 Stacked LSTM–GRU | 0.886 | 0.823 ± 0.059 | 0.679 | 0.967 | 0.055 |
| D2-T2 | A | M4 Hybrid HSTN | 0.863 | 0.786 ± 0.067 | 0.610 | 0.942 | 0.063 |
| **D2-T2** | **B** | **SVM (RBF)** | 0.809 | **0.684 ± 0.061** | 0.387 | 0.795 | 0.054 |
| **D2-T3** | A | **Decision Tree** | 0.875 | **0.852 ± 0.024** | 0.780 | 0.943 | 0.090 |
| D2-T3 | A | Random Forest | 0.883 | 0.845 ± 0.029 | 0.774 | 0.957 | 0.136 |
| D2-T3 | A | XGBoost | 0.871 | 0.838 ± 0.020 | 0.758 | 0.961 | 0.085 |
| D2-T3 | A | M4 Hybrid HSTN | 0.842 | 0.820 ± 0.030 | 0.735 | 0.961 | 0.061 |
| **D2-T3** | **B** | **XGBoost** | 0.623 | **0.565 ± 0.053** | 0.339 | 0.757 | 0.085 |
| D2-T3 | B | SVM (RBF) | 0.588 | 0.550 ± 0.022 | 0.315 | 0.761 | 0.051 |
| **D3-T4** | A | **XGBoost** | 0.752 | **0.711 ± 0.014** | 0.607 | 0.888 | 0.029 |
| **D3-T4** | A | **M4 Hybrid HSTN** | **0.750** | **0.707 ± 0.016** | **0.604** | **0.881** | **0.031** |
| D3-T4 | A | Logistic Regression | 0.745 | 0.705 ± 0.016 | 0.600 | 0.881 | 0.047 |
| D3-T4 | A | SVM (RBF) | 0.741 | 0.704 ± 0.012 | 0.596 | 0.887 | 0.024 |
| D3-T4 | A | M1 Deep MLP | 0.742 | 0.701 ± 0.012 | 0.592 | 0.878 | 0.023 |
| D3-T4 | A | M3 Stacked LSTM–GRU | 0.716 | 0.674 ± 0.023 | 0.555 | 0.857 | 0.038 |
| **D3-T4** | **B** | **XGBoost** | 0.602 | **0.569 ± 0.018** | 0.385 | 0.778 | 0.038 |
| D3-T4 | B | SVM (RBF) | 0.589 | 0.566 ± 0.004 | 0.382 | 0.773 | 0.025 |
| D3-T4 | B | Logistic Regression | 0.596 | 0.565 ± 0.007 | 0.380 | 0.770 | 0.028 |
| D3-T4 | B | M1 Deep MLP | 0.595 | 0.562 ± 0.012 | 0.374 | 0.764 | 0.029 |

**Key Observation (RQ1 & E5):** On the larger higher-education cohort (`D3`, $n=4,424$), `M4_HybridStaticTemporal` (Macro-F1 = **0.707**, Accuracy = **0.750**, ECE = **0.031**) outperforms all other deep architectures (`M1`, `M2`, `M3`) as well as Random Forest (`0.698`), SVM (`0.704`), Logistic Regression (`0.705`), Decision Tree (`0.647`), and KNN (`0.610`), closely matching `XGBoost` (`0.711`). On small tabular datasets (`D1`, `D2`), tuned tree ensembles (`XGBoost`, `Random Forest`) remain highly competitive—confirming Chapter 3 Section 3.14's hypothesis.

*(Reference Figures: `results/figures/fig2_scenario_a_vs_b_macro_f1.png`, `results/figures/fig8_confusion_matrices.png`)*

---

## 4.3 E3: Ablation Studies & Probability Calibration
Evaluating seven controlled variants across `D1-T3`, `D2-T3`, and `D3-T4` (Scenario A, 5 seeds):

| Variant | D1-T3 Macro-F1 | D1-T3 ECE | D2-T3 Macro-F1 | D2-T3 ECE | D3-T4 Macro-F1 | D3-T4 ECE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full HSTN (Gated + TempScale)** | **0.845** | **0.0848** | **0.820** | 0.0610 | **0.707** | **0.0309** |
| No Feature Gate (Plain M4) | 0.846 | 0.0704 | 0.818 | 0.0604 | 0.705 | 0.0289 |
| **No Temporal (Static Branch Only)** | 0.454 | 0.0991 | 0.454 | 0.1609 | 0.557 | 0.0332 |
| Uncalibrated (No TempScale) | 0.845 | 0.0872 | 0.820 | 0.0614 | 0.707 | 0.0394 |
| With SMOTE-NC (Train Fold) | 0.813 | 0.0851 | 0.819 | 0.0582 | 0.696 | 0.0417 |
| No Outlier Clipping | 0.854 | 0.0812 | 0.818 | 0.0568 | 0.708 | 0.0304 |
| With PCA (95% Variance, DeepMLP) | 0.771 | 0.1378 | 0.738 | 0.0729 | 0.685 | 0.0331 |

**Insights (RQ3):**
1. Removing the temporal BiLSTM–GRU branch (`No_Temporal`) collapses Macro-F1 by **39.1 points on D1**, **36.6 points on D2**, and **15.0 points on D3**, proving the temporal module drives trajectory learning.
2. Applying `PCA (95%)` degrades Macro-F1 across all three datasets (`-7.4` on D1, `-8.2` on D2, `-2.2` on D3) and worsens ECE, validating our decision to omit PCA by default.
3. Temperature scaling reduces ECE on `D3-T4` from **0.0394 to 0.0309** (and outperforms uncalibrated Random Forest `0.1217`).
4. Class-weighted cross-entropy matches or outperforms `SMOTE-NC` (`0.845` vs `0.813` on D1; `0.707` vs `0.696` on D3).

*(Reference Figure: `results/figures/fig4_ablation_and_calibration.png`)*

---

## 4.4 E4: Cross-Subject Generalisation (Overlapping Students Excluded)

| Direction (Non-Overlapping Test $n$) | Task | Scenario | XGBoost Acc / Macro-F1 | M4 HSTN (or M1 in B) Acc / Macro-F1 |
| :--- | :---: | :---: | :---: | :---: |
| `D1 -> D2` ($n_{\text{test}} = 275$) | T2 | A | 0.840 / 0.807 | **0.854 / 0.823** |
| `D1 -> D2` ($n_{\text{test}} = 275$) | T3 | A | **0.807 / 0.797** | 0.799 / 0.791 |
| `D1 -> D2` ($n_{\text{test}} = 275$) | T2 | B | **0.636 / 0.587** | 0.545 / 0.528 |
| `D2 -> D1` ($n_{\text{test}} = 25$) | T2 | A | 0.800 / 0.740 | **0.944 / 0.937** |
| `D2 -> D1` ($n_{\text{test}} = 25$) | T3 | A | 0.760 / 0.702 | **0.864 / 0.763** |
| `D2 -> D1` ($n_{\text{test}} = 25$) | T1 | A | RMSE **2.125** ($R^2=0.729$) | RMSE 2.276 ($R^2=0.689$) |

**Insight (RQ4):** When transferring across subjects (`D2 -> D1` on non-overlapping Math students, $n=25$, and `D1 -> D2` T2, $n=275$), **`M4_HybridStaticTemporal` transfers noticeably better than `XGBoost`** on classification tasks (`0.944` vs `0.800` accuracy on `D2 -> D1` T2; `0.864` vs `0.760` on `D2 -> D1` T3), showing that regularized dual-branch neural representations generalize across subject boundaries when prior grades exist. Early-warning transfer (`Scenario B`) remains weak across distinct subjects (`Macro-F1 ~ 0.44–0.59`).

---

## 4.5 E6 & E7: Explainability (SHAP, Gate Weights) and Subgroup Fairness

### Top Predictive Drivers (SHAP Mean $|$Value$|$)
- **D1-T3 Scenario A:** `G2` (`1.335`), `G1` (`0.336`), `Fjob_other` (`0.056`), `absences` (`0.041`), `Walc` (`0.038`).
- **D1-T3 Scenario B (Early Warning):** **`failures` (`0.200`)**, **`absences` (`0.133`)**, **`goout` (`0.090`)**, **`schoolsup` (`0.066`)**, **`Medu` (`0.065`)**.
- **D3-T4 Scenario A:** `Curricular units 2nd sem (approved)` (`0.586`), `1st sem (approved)` (`0.196`), `Tuition fees up to date` (`0.173`), `2nd sem (grade)` (`0.133`), `Age at enrollment` (`0.115`).
- **D3-T4 Scenario B (Early Warning):** **`Tuition fees up to date` (`0.233`)**, **`Scholarship holder` (`0.147`)**, **`Age at enrollment` (`0.135`)**, **`Gender` (`0.075`)**, **`Admission grade` (`0.070`)**.
- **M4 Learned Static Gate Weights:** On D1 Scenario A, the feature gate prioritized `reason_reputation` (`0.592`), `Walc` (`0.567`), `age` (`0.554`), `goout` (`0.553`), and `studytime` (`0.518`). On D3 Scenario A, it emphasized parental occupation/qualification, course choice, and application mode (`0.59–0.65`).

*(Reference Figures: `fig5_shap_d1_scen_a.png`, `fig6_shap_d1_scen_b_early_warning.png`, `fig6b_shap_d3_scen_a.png`, `fig6c_shap_d3_scen_b_early_warning.png`)*

### Subgroup Fairness Summary
- **D1-T3 (A, M4):** Sex parity is tight (`F` Macro-F1 = `0.869`, `M` = `0.866`, gap = `0.003`); rural (`0.947`, $n=15$) vs urban (`0.852`, $n=64$) shows variance due to small rural test sample.
- **D2-T3 (A, M4):** Female students (`0.892`) outperform male students (`0.807`, gap = `0.085`), and rural (`0.894`) outperform urban (`0.783`).
- **D3-T4 (A, M4):** Gender (`0.722` vs `0.687`, gap = `0.035`), Scholarship (`0.699` vs `0.690`, gap = `0.009`), Displaced (`0.737` vs `0.687`, gap = `0.050`).
- **D3-T4 (B, XGBoost):** Noticeable Macro-F1 disparity on `Scholarship holder` (`0`: `0.512` vs `1`: `0.430`, gap = `0.082`) despite higher raw accuracy on scholarship holders (`0.756` vs `0.525`) because scholarship holders heavily skew toward `Graduate`, reducing minority `Dropout`/`Enrolled` recall—a critical fairness limitation flagged for advising deployment.

*(Reference Figure: `results/figures/fig7_subgroup_fairness.png`)*

---

## 4.6 E8: Wilcoxon Signed-Rank & Holm–Bonferroni Statistical Tests
Across **$N = 25$ paired observations** (5 classification settings $\times$ 5 seeds):
- **Scenario A (`M4_HybridStaticTemporal` vs others):**
  - Significantly outperforms `KNN` ($p_{\text{Holm}} = 5.36 \times 10^{-7}$), `M1_DeepMLP` ($p_{\text{Holm}} = 0.0010$), and `M2_EmbeddingMLP` ($p_{\text{Holm}} = 0.00031$).
  - Statistically comparable ($p_{\text{Holm}} \ge 0.05$) to `XGBoost` ($p_{\text{Holm}} = 0.091$), `Random_Forest` ($p_{\text{Holm}} = 0.658$), `SVM` ($p_{\text{Holm}} = 0.600$), `Linear_Logistic` ($p_{\text{Holm}} = 1.0$), `Decision_Tree` ($p_{\text{Holm}} = 1.0$), and `M3_StackedLSTMGRU` ($p_{\text{Holm}} = 1.0$).
- **Scenario B (`XGBoost` vs others):**
  - Significantly outperforms `Decision_Tree` ($p_{\text{Holm}} = 0.0040$), `KNN` ($p_{\text{Holm}} = 5.72 \times 10^{-5}$), `M1_DeepMLP` ($p_{\text{Holm}} = 0.0203$), and `M2_EmbeddingMLP` ($p_{\text{Holm}} = 0.0026$), while statistically tied with `SVM` ($p_{\text{Holm}} = 1.0$), `Random_Forest` ($p_{\text{Holm}} = 1.0$), and `Linear_Logistic` ($p_{\text{Holm}} = 0.601$).
