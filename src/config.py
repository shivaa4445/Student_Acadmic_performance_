"""Central configuration for the Student Academic Performance Prediction framework."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"
MODELS_DIR = RESULTS_DIR / "models"
SUBMISSIONS_DIR = PROJECT_ROOT / "submissions"

# Ensure output directories exist
for _d in (
    DATA_RAW_DIR,
    DATA_PROCESSED_DIR,
    FIGURES_DIR,
    TABLES_DIR,
    MODELS_DIR,
    SUBMISSIONS_DIR,
):
    _d.mkdir(parents=True, exist_ok=True)

# Reproducibility seeds matching Chapter 3 Section 3.6
SEEDS = [42, 7, 21, 99, 123]
DEFAULT_SEED = 42

# Dataset URLs (UCI Machine Learning Repository)
UCI_320_URL = "https://archive.ics.uci.edu/static/public/320/student+performance.zip"
UCI_697_URL = (
    "https://archive.ics.uci.edu/static/public/697/"
    "predict+students+dropout+and+academic+success.zip"
)

# Shared student attributes used to detect overlapping students between D1 and D2
OVERLAP_MATCH_COLS = [
    "school",
    "sex",
    "age",
    "address",
    "famsize",
    "Pstatus",
    "Medu",
    "Fedu",
    "Mjob",
    "Fjob",
    "reason",
    "nursery",
    "internet",
]

# Feature groups for UCI #320 (Student Performance)
D12_BINARY_COLS = [
    "school",
    "sex",
    "address",
    "famsize",
    "Pstatus",
    "schoolsup",
    "famsup",
    "paid",
    "activities",
    "nursery",
    "higher",
    "internet",
    "romantic",
]

D12_ORDINAL_COLS = [
    "Medu",
    "Fedu",
    "traveltime",
    "studytime",
    "failures",
    "famrel",
    "freetime",
    "goout",
    "Dalc",
    "Walc",
    "health",
]

D12_NOMINAL_COLS = ["Mjob", "Fjob", "reason", "guardian"]

D12_NUMERIC_COLS = ["age", "absences"]
D12_PRIOR_GRADE_COLS = ["G1", "G2"]

# Feature groups for UCI #697 (Dropout and Academic Success)
D3_SEM1_COLS = [
    "Curricular units 1st sem (credited)",
    "Curricular units 1st sem (enrolled)",
    "Curricular units 1st sem (evaluations)",
    "Curricular units 1st sem (approved)",
    "Curricular units 1st sem (grade)",
    "Curricular units 1st sem (without evaluations)",
]

D3_SEM2_COLS = [
    "Curricular units 2nd sem (credited)",
    "Curricular units 2nd sem (enrolled)",
    "Curricular units 2nd sem (evaluations)",
    "Curricular units 2nd sem (approved)",
    "Curricular units 2nd sem (grade)",
    "Curricular units 2nd sem (without evaluations)",
]
