# Student Academic Performance Prediction Using Machine Learning and Deep Learning

**Project ID:** `SUAI-297` | **Institution:** School of Computer Science & Engineering, Galgotias University (Odd 2026–2027, B.Tech CSE-AI, Sem VII)  
**Authors:** Shiva Pandey (`23SCSE1410200`), Ujjwal Mishra (`23SCSE1410268`)  
**Faculty Guide:** Mr. Goutam Patidar | **SDG Goal:** Goal 4 (Quality Education)  
**Publication Target:** SCOPUS Conference

## Overview
This project implements a leak-free, reproducible benchmarking and explainability framework for predicting student academic performance and institutional dropout risk across three public UCI datasets:
- **D1:** UCI #320 Student Performance — Mathematics (`n = 395`, 33 attributes)
- **D2:** UCI #320 Student Performance — Portuguese (`n = 649`, 33 attributes)
- **D3:** UCI #697 Predict Students' Dropout and Academic Success (`n = 4,424`, 36 features)

We evaluate both **Scenario A** (all features including prior grades/semesters) and **Scenario B** (early-warning setting using only enrolment, demographic, and behavioral attributes) across four prediction tasks (`T1` regression, `T2` pass/fail, `T3` 3-tier performance, `T4` 3-class dropout/enrolled/graduate).

## Architecture & Models
- **Classical Baselines:** Linear/Ridge Regression, Logistic Regression, Decision Tree, KNN, SVM (RBF), Random Forest, XGBoost (tuned via Optuna TPE).
- **Deep Learning Models:**
  - `M1`: Deep MLP (BatchNorm + ReLU/GELU + Dropout)
  - `M2`: Embedding-MLP (learned embeddings for nominal categories)
  - `M3`: Stacked LSTM–GRU over temporal grade sequences
  - `M4`: **Proposed Hybrid Static–Temporal Network (HSTN)** with a **Gated Feature-Attention static branch**, **BiLSTM–GRU temporal branch**, and **post-hoc temperature scaling** for calibrated early-warning probabilities.

## Quick Start
```bash
# 1. Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Download UCI #320 and UCI #697 datasets
python -m src.download_data

# 3. Run full experimental suite (E1-E8)
python -m src.experiments

# 4. Launch interactive Capstone Dashboard
streamlit run app.py
```

## Repository Structure
```
├── app.py                   # Interactive Streamlit Capstone Dashboard
├── requirements.txt
├── data/raw/                # UCI #320 and UCI #697 CSV files
├── src/
│   ├── config.py            # Paths, seeds, feature schemas
│   ├── download_data.py     # Automated UCI dataset downloader
│   ├── preprocessing.py     # Leak-free preprocessing, SMOTE-NC, overlap detection
│   ├── metrics.py           # Classification/regression metrics, ECE, bootstrap CI, Wilcoxon-Holm
│   ├── models_tabular.py    # Classical baselines + Optuna tuning
│   ├── models_deep.py       # PyTorch M1-M4 architectures + temperature scaling
│   ├── explain_fairness.py  # SHAP, permutation importance, M4 gate weights, subgroup fairness
│   ├── plotting.py          # 300-DPI publication figures
│   └── experiments.py       # Master E1-E8 benchmark & ablation runner
├── results/
│   ├── figures/             # Generated 300-DPI PNG figures
│   ├── tables/              # CSV and JSON benchmark, ablation, fairness, and stats tables
│   └── models/              # Trained bundle for Streamlit dashboard
└── submissions/             # Capstone deliverables (PPTX, Result Analysis, Paper Draft)
```
