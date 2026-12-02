# Chapter 5: Conclusion, Limitations, and Future Scope (First Draft)

- **Project ID:** `SUAI-297` | **Title:** Student Academic Performance Prediction Using Machine Learning and Deep Learning
- **Authors:** Shiva Pandey (`23SCSE1410200`) & Ujjwal Mishra (`23SCSE1410268`) | **Guide:** Mr. Goutam Patidar
- **Institution:** School of Computer Science & Engineering, Galgotias University (Odd 2026–2027)

---

## 5.1 Conclusion
This capstone project designed, implemented, and empirically validated a leak-free, multi-dataset benchmarking and explainability framework for student academic performance and dropout prediction in alignment with **SDG Goal 4 (Quality Education)**. Addressing common methodological flaws in educational data mining—namely single-dataset evaluation, pre-split preprocessing leakage, grade-copying inflation, and uncalibrated black-box predictions—the system evaluated **six classical machine learning models** and **four deep neural architectures** across three public UCI datasets (`D1` Math $n=395$, `D2` Portuguese $n=649$, and `D3` Higher-Education Dropout/Success $n=4,424$) over five fixed random seeds.

Our experimental findings answer all five research questions rigorously:
1. **Deep vs. Classical Models (RQ1):** On small tabular secondary-school cohorts (`D1`, `D2`), tuned tree ensembles (`XGBoost`, `Random Forest`) and regularized linear models match or modestly outperform deep networks. On the larger institutional cohort (`D3`, $n=4,424$), our proposed **Hybrid Static–Temporal Network (`M4`, Macro-F1 = 0.707, Accuracy = 0.750, ECE = 0.031)** surpasses all other deep architectures (`M1` 0.701, `M2` 0.689, `M3` 0.674) as well as Random Forest (`0.698`), SVM (`0.704`), and Logistic Regression (`0.705`), while remaining statistically tied with `XGBoost` ($p_{\text{Holm}} = 0.091$).
2. **Early-Warning Impact (RQ2):** Removing prior academic grades (`Scenario A -> Scenario B`) substantially reduces predictive performance ($R^2$ drops from `0.848` to `0.210` on D1 and from `0.824` to `0.350` on D2; D3 Macro-F1 drops from `0.711` to `0.569`). Reporting both scenarios prevents overly optimistic claims and quantifies the realistic accuracy achievable at student enrolment.
3. **Architectural Ablations & Calibration (RQ3):** Removing the `BiLSTM–GRU` temporal branch collapses Scenario A Macro-F1 by `39.1` points on D1 and `15.0` points on D3. Applying `PCA (95%)` consistently harms Macro-F1 across all datasets, while **temperature scaling** improves probability calibration (`D3` ECE `0.0394 -> 0.0309`, compared to `0.1217` for Random Forest).
4. **Cross-Subject Transfer (RQ4):** Excluding overlapping students between D1 and D2, `M4` demonstrates stronger cross-subject classification transfer than `XGBoost` in Scenario A (`D2 -> D1` T2 accuracy `0.944` vs `0.800`; `D1 -> D2` T2 accuracy `0.854` vs `0.840`).
5. **Explainability & Fairness (RQ5):** SHAP and permutation analyses identify prior failures, absences, evening social outings, and school support as the leading early-warning drivers in secondary school (`D1`), and tuition payment status, scholarship status, and enrollment age in higher education (`D3`). Subgroup fairness auditing confirms near-parity across gender on `D1` and `D3` Scenario A, while flagging Macro-F1 gaps across scholarship status in `D3` Scenario B (`0.082` gap).

Finally, the complete pipeline is deployed in a working **5-tab Streamlit decision-support application** (`app.py`) enabling educators to inspect benchmarks, audit fairness, and obtain calibrated per-student early-warning predictions with local SHAP explanations.

---

## 5.2 Limitations
1. **Cohort Size and Recency:** `D1` ($n=395$) and `D2` ($n=649$) are small samples collected during 2005–2006 in two Portuguese secondary schools; modern blended/online LMS dynamics differ from those cohorts.
2. **Short Sequence Length:** Grade trajectories in `D1`/`D2` (`G1`, `G2`) and `D3` (Semesters 1 and 2) span only two time steps, limiting the expressiveness of recurrent layers compared with multi-semester transcripts.
3. **Small Non-Overlapping `D2 -> D1` Test Set:** Because 370 of 395 math students also appear in Portuguese, only 25 non-overlapping students remain in `D1` for strict cross-subject testing.
4. **Advisory Role Only:** Subgroup disparities (e.g., on `Scholarship holder` in D3 Scenario B) demonstrate why predictions must support human academic advisors rather than automate high-stakes decisions.

---

## 5.3 Future Scope
1. **Longitudinal LMS Integration:** Incorporate weekly LMS engagement logs (Moodle/Canvas clickstreams, quiz submission delays, forum participation) to build denser temporal sequences for `M4`.
2. **Conformal Prediction Intervals:** Wrap calibrated model probabilities and regression outputs in distribution-free conformal sets to quantify per-student advising uncertainty.
3. **Fairness-Aware Reweighting:** Apply subgroup-aware threshold calibration or distributionally robust optimization to close recall gaps across socio-economic and scholarship subgroups.
4. **Multi-Institution Prospective Trial:** Validate the dashboard in a live semester advising workflow with faculty mentors to measure real-world intervention impact.
