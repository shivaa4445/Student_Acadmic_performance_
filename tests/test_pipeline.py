"""Unit tests verifying leak-free preprocessing, target definitions, overlap detection, and metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.metrics import compute_classification_metrics, compute_regression_metrics, holm_bonferroni
from src.models_deep import DeepMLP, HybridStaticTemporalNet
from src.preprocessing import (
    LeakFreePreprocessor,
    build_target,
    find_d1_d2_overlap_masks,
    load_raw_dataset,
    make_train_test_split,
)


def test_dataset_shapes_and_overlap() -> None:
    d1 = load_raw_dataset("D1")
    d2 = load_raw_dataset("D2")
    d3 = load_raw_dataset("D3")
    assert len(d1) == 395
    assert len(d2) == 649
    assert len(d3) == 4424
    m1, m2 = find_d1_d2_overlap_masks(d1, d2)
    assert int(m1.sum()) > 300
    assert int(m2.sum()) > 300


def test_leak_free_preprocessor_scenarios() -> None:
    d1 = load_raw_dataset("D1")
    df_tr, df_te, y_tr, y_te, _, _ = make_train_test_split(d1, "D1", "T3", seed=42)

    prep_a = LeakFreePreprocessor("D1", scenario="A", random_state=42)
    fold_a = prep_a.fit_transform(df_tr, y_tr, df_te, y_te, is_classification=True)
    assert fold_a.seq_train is not None and fold_a.seq_train.shape[1:] == (2, 1)
    assert "G1" in fold_a.feature_names and "G2" in fold_a.feature_names

    prep_b = LeakFreePreprocessor("D1", scenario="B", random_state=42)
    fold_b = prep_b.fit_transform(df_tr, y_tr, df_te, y_te, is_classification=True)
    assert fold_b.seq_train is None
    assert "G1" not in fold_b.feature_names and "G2" not in fold_b.feature_names

    x_full, x_static, seq_s = prep_a.transform_for_inference(df_te.iloc[:3])
    assert x_full.shape == (3, fold_a.X_test.shape[1])
    assert np.allclose(x_full, fold_a.X_test[:3], atol=1e-5)
    assert seq_s is not None and seq_s.shape == (3, 2, 1)


def test_models_forward_and_metrics() -> None:
    import torch

    net = HybridStaticTemporalNet(static_dim=20, seq_feat_dim=2, out_dim=3, use_feature_gate=True, use_temporal=True)
    sx = torch.randn(4, 20)
    qx = torch.randn(4, 2, 2)
    logits, gates = net(sx, qx, return_gate=True)
    assert logits.shape == (4, 3)
    assert gates.shape == (4, 20)
    assert torch.all((gates >= 0) & (gates <= 1))

    mlp = DeepMLP(in_dim=20, out_dim=3)
    assert mlp(sx).shape == (4, 3)

    m_cls = compute_classification_metrics(np.array([0, 1, 2, 0]), np.array([0, 1, 1, 0]), np.eye(4, 3))
    assert 0.0 <= m_cls["macro_f1"] <= 1.0
    m_reg = compute_regression_metrics(np.array([10.0, 12.0]), np.array([11.0, 11.0]))
    assert np.isclose(m_reg["mae"], 1.0)
    adj = holm_bonferroni([0.01, 0.04, 0.20])
    assert adj == [0.03, 0.08, 0.20]
