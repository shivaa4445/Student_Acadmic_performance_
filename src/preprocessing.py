"""Leak-free preprocessing, dataset loading, feature engineering, and cross-subject matching."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTENC
from sklearn.decomposition import PCA
from sklearn.impute import KNNImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

from src.config import (
    D12_BINARY_COLS,
    D12_NOMINAL_COLS,
    D12_NUMERIC_COLS,
    D12_ORDINAL_COLS,
    D12_PRIOR_GRADE_COLS,
    D3_SEM1_COLS,
    D3_SEM2_COLS,
    DATA_RAW_DIR,
    OVERLAP_MATCH_COLS,
)


def load_raw_dataset(dataset_name: str) -> pd.DataFrame:
    """Load D1 (Math), D2 (Portuguese), or D3 (Dropout/Success)."""
    if dataset_name == "D1":
        df = pd.read_csv(DATA_RAW_DIR / "student-mat.csv", sep=";")
    elif dataset_name == "D2":
        df = pd.read_csv(DATA_RAW_DIR / "student-por.csv", sep=";")
    elif dataset_name == "D3":
        df = pd.read_csv(DATA_RAW_DIR / "uci_dropout_success.csv", sep=";")
    else:
        raise ValueError(f"Unknown dataset_name: {dataset_name}")
    df.columns = [c.strip() for c in df.columns]
    return df


def build_target(df: pd.DataFrame, dataset_name: str, task: str) -> tuple[np.ndarray, list[str] | None]:
    """Construct target array and optional class labels for T1-T4."""
    if dataset_name in ("D1", "D2"):
        g3 = df["G3"].to_numpy(dtype=np.float32)
        if task == "T1":
            return g3, None
        if task == "T2":
            y = (g3 >= 10).astype(np.int64)
            return y, ["Fail", "Pass"]
        if task == "T3":
            # Low (<10), Medium (10-14), High (>=15)
            y = np.where(g3 < 10, 0, np.where(g3 <= 14, 1, 2)).astype(np.int64)
            return y, ["Low", "Medium", "High"]
        raise ValueError(f"Task {task} not valid for {dataset_name}")

    if dataset_name == "D3":
        if task != "T4":
            raise ValueError(f"Task {task} not valid for D3")
        # Keep consistent order: Dropout=0, Enrolled=1, Graduate=2
        class_order = ["Dropout", "Enrolled", "Graduate"]
        mapping = {c: i for i, c in enumerate(class_order)}
        y = df["Target"].map(mapping).to_numpy(dtype=np.int64)
        return y, class_order

    raise ValueError(f"Unknown dataset_name: {dataset_name}")


def get_stratify_key(y: np.ndarray, task: str) -> np.ndarray:
    """Stratification vector: binned G3 for regression, class label for classification."""
    if task == "T1":
        # 4 quantile/range bins for regression stratification
        bins = np.digitize(y, bins=[8, 11, 14])
        return bins
    return y


def find_d1_d2_overlap_masks(df_d1: pd.DataFrame, df_d2: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Identify students present in both D1 (Math) and D2 (Portuguese) via shared attributes."""
    d1_keys = df_d1[OVERLAP_MATCH_COLS].astype(str).agg("|".join, axis=1)
    d2_keys = df_d2[OVERLAP_MATCH_COLS].astype(str).agg("|".join, axis=1)
    common = set(d1_keys) & set(d2_keys)
    mask_d1 = d1_keys.isin(common).to_numpy()
    mask_d2 = d2_keys.isin(common).to_numpy()
    return mask_d1, mask_d2


@dataclass
class PreparedFold:
    """Container for leak-free transformed train/val/test tensors and metadata."""

    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    feature_names: list[str]
    X_train_static: np.ndarray
    X_test_static: np.ndarray
    seq_train: np.ndarray | None
    seq_test: np.ndarray | None
    # For Embedding-MLP (M2): integer-encoded categorical columns + continuous/scaled cols
    cat_train: np.ndarray | None
    cat_test: np.ndarray | None
    num_train: np.ndarray
    num_test: np.ndarray
    cat_cardinalities: list[int]


class LeakFreePreprocessor:
    """Fits all encoding, imputation, outlier clipping, scaling, PCA, and resampling on train only."""

    def __init__(
        self,
        dataset_name: str,
        scenario: str = "A",
        use_pca: bool = False,
        pca_variance: float = 0.95,
        clip_outliers: bool = True,
        use_smote_nc: bool = False,
        random_state: int = 42,
    ) -> None:
        self.dataset_name = dataset_name
        self.scenario = scenario
        self.use_pca = use_pca
        self.pca_variance = pca_variance
        self.clip_outliers = clip_outliers
        self.use_smote_nc = use_smote_nc
        self.random_state = random_state

        self.binary_maps: dict[str, dict[Any, int]] = {}
        self.nominal_encoder: OneHotEncoder | None = None
        self.nominal_label_encoders: dict[str, LabelEncoder] = {}
        self.imputer: KNNImputer | None = None
        self.clip_bounds: dict[str, tuple[float, float]] = {}
        self.scaler_static: StandardScaler | None = None
        self.scaler_seq: StandardScaler | None = None
        self.pca: PCA | None = None

        self.static_feature_names: list[str] = []
        self.all_feature_names: list[str] = []
        self.cat_cols: list[str] = []
        self.num_cols: list[str] = []
        self.cat_cardinalities: list[int] = []
        self.bin_cols_: list[str] = []
        self.ord_cols_: list[str] = []
        self.nom_cols_: list[str] = []
        self.num_cols_: list[str] = []
        self.seq_cols_: list[str] = []
        self.numeric_block_cols_: list[str] = []

    def _split_columns(self, df: pd.DataFrame) -> tuple[list[str], list[str], list[str], list[str], list[str]]:
        if self.dataset_name in ("D1", "D2"):
            bin_cols = [c for c in D12_BINARY_COLS if c in df.columns]
            ord_cols = [c for c in D12_ORDINAL_COLS if c in df.columns]
            nom_cols = [c for c in D12_NOMINAL_COLS if c in df.columns]
            num_cols = [c for c in D12_NUMERIC_COLS if c in df.columns]
            seq_cols = list(D12_PRIOR_GRADE_COLS) if self.scenario == "A" else []
            return bin_cols, ord_cols, nom_cols, num_cols, seq_cols

        # D3 (UCI #697)
        drop_cols = {"Target"}
        if self.scenario == "B":
            drop_cols |= set(D3_SEM1_COLS) | set(D3_SEM2_COLS)
        avail = [c for c in df.columns if c not in drop_cols]

        # Known nominal categorical columns in UCI #697
        d3_nom = [
            "Marital status",
            "Application mode",
            "Course",
            "Previous qualification",
            "Nacionality",
            "Mother's qualification",
            "Father's qualification",
            "Mother's occupation",
            "Father's occupation",
        ]
        d3_bin = [
            "Daytime/evening attendance",
            "Displaced",
            "Educational special needs",
            "Debtor",
            "Tuition fees up to date",
            "Gender",
            "Scholarship holder",
            "International",
        ]
        nom_cols = [c for c in d3_nom if c in avail]
        bin_cols = [c for c in d3_bin if c in avail]
        seq_cols = (D3_SEM1_COLS + D3_SEM2_COLS) if self.scenario == "A" else []
        used = set(nom_cols) | set(bin_cols) | set(seq_cols)
        num_cols = [c for c in avail if c not in used]
        return bin_cols, [], nom_cols, num_cols, seq_cols

    def _extract_sequence(self, df: pd.DataFrame) -> np.ndarray | None:
        if self.scenario != "A":
            return None
        if self.dataset_name in ("D1", "D2"):
            # Shape: (N, 2, 1) -> [G1, G2]
            g1 = df["G1"].to_numpy(dtype=np.float32)[:, None]
            g2 = df["G2"].to_numpy(dtype=np.float32)[:, None]
            return np.stack([g1, g2], axis=1)
        if self.dataset_name == "D3":
            s1 = df[D3_SEM1_COLS].to_numpy(dtype=np.float32)
            s2 = df[D3_SEM2_COLS].to_numpy(dtype=np.float32)
            return np.stack([s1, s2], axis=1)
        return None

    def fit_transform(
        self,
        df_train: pd.DataFrame,
        y_train: np.ndarray,
        df_test: pd.DataFrame,
        y_test: np.ndarray,
        is_classification: bool = True,
    ) -> PreparedFold:
        bin_cols, ord_cols, nom_cols, num_cols, seq_cols = self._split_columns(df_train)
        self.bin_cols_ = bin_cols
        self.ord_cols_ = ord_cols
        self.nom_cols_ = nom_cols
        self.num_cols_ = num_cols
        self.seq_cols_ = seq_cols

        df_tr = df_train.copy()
        df_te = df_test.copy()

        # 1. Binary encoding on train
        self.binary_maps = {}
        for col in bin_cols:
            vals = sorted(df_tr[col].dropna().unique().tolist(), key=lambda x: str(x))
            if len(vals) == 2:
                mapping = {vals[0]: 0, vals[1]: 1}
            else:
                mapping = {v: i for i, v in enumerate(vals)}
            self.binary_maps[col] = mapping
            df_tr[col] = df_tr[col].map(mapping).fillna(0).astype(np.float32)
            df_te[col] = df_te[col].map(mapping).fillna(0).astype(np.float32)

        # 2. Log1p on heavy-tailed absences
        if "absences" in df_tr.columns:
            df_tr["absences"] = np.log1p(np.clip(df_tr["absences"].to_numpy(dtype=np.float32), 0, None))
            df_te["absences"] = np.log1p(np.clip(df_te["absences"].to_numpy(dtype=np.float32), 0, None))

        # 3. Ordinal + numeric columns (and sequence numeric columns if Scenario A)
        continuous_cols = ord_cols + num_cols + seq_cols
        self.clip_bounds = {}
        if self.clip_outliers:
            for col in num_cols:
                lo, hi = np.percentile(df_tr[col].dropna().to_numpy(dtype=np.float32), [1, 99])
                self.clip_bounds[col] = (float(lo), float(hi))
                df_tr[col] = np.clip(df_tr[col].to_numpy(dtype=np.float32), lo, hi)
                df_te[col] = np.clip(df_te[col].to_numpy(dtype=np.float32), lo, hi)

        # 4. KNN imputer safeguard on numeric/ordinal/binary features
        numeric_block_cols = bin_cols + continuous_cols
        self.numeric_block_cols_ = numeric_block_cols
        self.imputer = KNNImputer(n_neighbors=5)
        tr_num_block = self.imputer.fit_transform(df_tr[numeric_block_cols].to_numpy(dtype=np.float32))
        te_num_block = self.imputer.transform(df_te[numeric_block_cols].to_numpy(dtype=np.float32))

        tr_num_df = pd.DataFrame(tr_num_block, columns=numeric_block_cols, index=df_tr.index)
        te_num_df = pd.DataFrame(te_num_block, columns=numeric_block_cols, index=df_te.index)

        # 5. Nominal encoding: One-Hot (for standard models / static branch) + Integer indices (for Embedding-MLP)
        if nom_cols:
            tr_nom_str = df_tr[nom_cols].astype(str).fillna("missing")
            te_nom_str = df_te[nom_cols].astype(str).fillna("missing")

            self.nominal_encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
            tr_ohe = self.nominal_encoder.fit_transform(tr_nom_str).astype(np.float32)
            te_ohe = self.nominal_encoder.transform(te_nom_str).astype(np.float32)
            ohe_names = list(self.nominal_encoder.get_feature_names_out(nom_cols))

            # Integer index encoding for Embedding-MLP (reserve index 0 for unknown)
            cat_tr_list, cat_te_list, card_list = [], [], []
            self.nominal_label_encoders = {}
            for col in nom_cols:
                uniq = sorted(tr_nom_str[col].unique().tolist())
                vocab = {val: idx + 1 for idx, val in enumerate(uniq)}
                self.nominal_label_encoders[col] = vocab  # type: ignore[assignment]
                cat_tr_list.append(tr_nom_str[col].map(vocab).fillna(0).to_numpy(dtype=np.int64))
                cat_te_list.append(te_nom_str[col].map(vocab).fillna(0).to_numpy(dtype=np.int64))
                card_list.append(len(uniq) + 1)
            cat_train = np.stack(cat_tr_list, axis=1)
            cat_test = np.stack(cat_te_list, axis=1)
            self.cat_cardinalities = card_list
        else:
            tr_ohe = np.zeros((len(df_tr), 0), dtype=np.float32)
            te_ohe = np.zeros((len(df_te), 0), dtype=np.float32)
            ohe_names = []
            cat_train = None
            cat_test = None
            self.cat_cardinalities = []

        # 6. Static vs Temporal branch split
        static_num_cols = bin_cols + ord_cols + num_cols
        tr_static_num = tr_num_df[static_num_cols].to_numpy(dtype=np.float32)
        te_static_num = te_num_df[static_num_cols].to_numpy(dtype=np.float32)

        self.scaler_static = StandardScaler()
        tr_static_num_s = self.scaler_static.fit_transform(tr_static_num).astype(np.float32)
        te_static_num_s = self.scaler_static.transform(te_static_num).astype(np.float32)

        X_train_static = np.hstack([tr_static_num_s, tr_ohe]).astype(np.float32)
        X_test_static = np.hstack([te_static_num_s, te_ohe]).astype(np.float32)
        self.static_feature_names = static_num_cols + ohe_names

        # Sequence branch
        if seq_cols:
            seq_tr_raw = self._extract_sequence(tr_num_df)
            seq_te_raw = self._extract_sequence(te_num_df)
            assert seq_tr_raw is not None and seq_te_raw is not None
            n_tr, t_steps, f_seq = seq_tr_raw.shape
            n_te = seq_te_raw.shape[0]
            self.scaler_seq = StandardScaler()
            seq_tr_s = (
                self.scaler_seq.fit_transform(seq_tr_raw.reshape(-1, f_seq))
                .reshape(n_tr, t_steps, f_seq)
                .astype(np.float32)
            )
            seq_te_s = (
                self.scaler_seq.transform(seq_te_raw.reshape(-1, f_seq))
                .reshape(n_te, t_steps, f_seq)
                .astype(np.float32)
            )
            seq_flat_tr = seq_tr_s.reshape(n_tr, -1)
            seq_flat_te = seq_te_s.reshape(n_te, -1)
            X_train_full = np.hstack([X_train_static, seq_flat_tr]).astype(np.float32)
            X_test_full = np.hstack([X_test_static, seq_flat_te]).astype(np.float32)
            self.all_feature_names = self.static_feature_names + seq_cols
        else:
            seq_tr_s = None
            seq_te_s = None
            X_train_full = X_train_static
            X_test_full = X_test_static
            self.all_feature_names = list(self.static_feature_names)

        # Continuous/numeric block for Embedding-MLP (static scaled numeric + seq flat if present)
        if seq_tr_s is not None:
            num_train_emb = np.hstack([tr_static_num_s, seq_tr_s.reshape(len(df_tr), -1)]).astype(np.float32)
            num_test_emb = np.hstack([te_static_num_s, seq_te_s.reshape(len(df_te), -1)]).astype(np.float32)
        else:
            num_train_emb = tr_static_num_s
            num_test_emb = te_static_num_s

        # 7. Optional PCA ablation (fit on train only)
        if self.use_pca:
            self.pca = PCA(n_components=self.pca_variance, random_state=self.random_state)
            X_train_full = self.pca.fit_transform(X_train_full).astype(np.float32)
            X_test_full = self.pca.transform(X_test_full).astype(np.float32)
            self.all_feature_names = [f"PC{i+1}" for i in range(X_train_full.shape[1])]

        y_tr_out = y_train.copy()
        # 8. Optional SMOTE-NC resampling on training fold only
        if self.use_smote_nc and is_classification and not self.use_pca:
            # Categorical indices in X_train_full: binary cols + one-hot cols
            n_bin = len(bin_cols)
            ohe_start = len(static_num_cols)
            ohe_end = ohe_start + len(ohe_names)
            cat_idx = list(range(0, n_bin)) + list(range(ohe_start, ohe_end))
            min_count = int(np.bincount(y_tr_out).min())
            k_neighbors = max(1, min(5, min_count - 1))
            if cat_idx and min_count > 1:
                smote = SMOTENC(
                    categorical_features=cat_idx,
                    k_neighbors=k_neighbors,
                    random_state=self.random_state,
                )
                X_train_full, y_tr_out = smote.fit_resample(X_train_full, y_tr_out)
                # Keep static/seq aligned if needed
                X_train_static = X_train_full[:, : len(self.static_feature_names)]
                if seq_tr_s is not None:
                    t_steps, f_seq = seq_tr_s.shape[1], seq_tr_s.shape[2]
                    seq_tr_s = X_train_full[:, len(self.static_feature_names) :].reshape(-1, t_steps, f_seq)
                num_train_emb = np.hstack(
                    [
                        X_train_full[:, : len(static_num_cols)],
                        X_train_full[:, len(self.static_feature_names) :],
                    ]
                ).astype(np.float32)
                if cat_train is not None:
                    # Fallback: skip embedding categorical resampling when SMOTE-NC active (re-derive nearest)
                    cat_train = np.zeros((len(y_tr_out), cat_train.shape[1]), dtype=np.int64)

        return PreparedFold(
            X_train=X_train_full,
            X_test=X_test_full,
            y_train=y_tr_out,
            y_test=y_test,
            feature_names=self.all_feature_names,
            X_train_static=X_train_static,
            X_test_static=X_test_static,
            seq_train=seq_tr_s,
            seq_test=seq_te_s,
            cat_train=cat_train,
            cat_test=cat_test,
            num_train=num_train_emb,
            num_test=num_test_emb,
            cat_cardinalities=self.cat_cardinalities,
        )

    def transform_for_inference(
        self, df_new: pd.DataFrame
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """Transform new raw records using already-fitted transformers (for dashboard inference)."""
        assert self.imputer is not None and self.scaler_static is not None
        df_in = df_new.copy()
        for col in self.bin_cols_:
            mapping = self.binary_maps[col]
            df_in[col] = df_in[col].map(mapping).fillna(0).astype(np.float32)

        if "absences" in df_in.columns:
            df_in["absences"] = np.log1p(np.clip(df_in["absences"].to_numpy(dtype=np.float32), 0, None))

        if self.clip_outliers:
            for col, (lo, hi) in self.clip_bounds.items():
                if col in df_in.columns:
                    df_in[col] = np.clip(df_in[col].to_numpy(dtype=np.float32), lo, hi)

        num_block = self.imputer.transform(df_in[self.numeric_block_cols_].to_numpy(dtype=np.float32))
        num_df = pd.DataFrame(num_block, columns=self.numeric_block_cols_, index=df_in.index)

        if self.nom_cols_ and self.nominal_encoder is not None:
            nom_str = df_in[self.nom_cols_].astype(str).fillna("missing")
            ohe = self.nominal_encoder.transform(nom_str).astype(np.float32)
        else:
            ohe = np.zeros((len(df_in), 0), dtype=np.float32)

        static_num_cols = self.bin_cols_ + self.ord_cols_ + self.num_cols_
        static_num_s = self.scaler_static.transform(
            num_df[static_num_cols].to_numpy(dtype=np.float32)
        ).astype(np.float32)
        X_static = np.hstack([static_num_s, ohe]).astype(np.float32)

        if self.seq_cols_ and self.scaler_seq is not None:
            seq_raw = self._extract_sequence(num_df)
            assert seq_raw is not None
            n_rows, t_steps, f_seq = seq_raw.shape
            seq_s = (
                self.scaler_seq.transform(seq_raw.reshape(-1, f_seq))
                .reshape(n_rows, t_steps, f_seq)
                .astype(np.float32)
            )
            X_full = np.hstack([X_static, seq_s.reshape(n_rows, -1)]).astype(np.float32)
        else:
            seq_s = None
            X_full = X_static

        return X_full, X_static, seq_s


def make_train_test_split(
    df: pd.DataFrame,
    dataset_name: str,
    task: str,
    seed: int,
    test_size: float = 0.2,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Stratified 80/20 split returning train/test DataFrames, targets, and indices."""
    y, _ = build_target(df, dataset_name, task)
    strat = get_stratify_key(y, task)
    idx = np.arange(len(df))
    tr_idx, te_idx = train_test_split(
        idx, test_size=test_size, random_state=seed, stratify=strat
    )
    return (
        df.iloc[tr_idx].reset_index(drop=True),
        df.iloc[te_idx].reset_index(drop=True),
        y[tr_idx],
        y[te_idx],
        tr_idx,
        te_idx,
    )
