"""PyTorch deep learning architectures (M1-M4) with training, early stopping, and calibration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


def set_torch_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def _make_activation(name: str) -> nn.Module:
    return nn.GELU() if name.lower() == "gelu" else nn.ReLU()


class DeepMLP(nn.Module):
    """M1: Fully connected deep MLP with BatchNorm, ReLU/GELU, and Dropout."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden_dims: list[int] | None = None,
        dropout: float = 0.25,
        activation: str = "relu",
    ) -> None:
        super().__init__()
        dims = hidden_dims or [128, 64]
        layers: list[nn.Module] = []
        prev = in_dim
        for h in dims:
            layers.extend(
                [
                    nn.Linear(prev, h),
                    nn.BatchNorm1d(h),
                    _make_activation(activation),
                    nn.Dropout(dropout),
                ]
            )
            prev = h
        layers.append(nn.Linear(prev, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, **_: Any) -> torch.Tensor:
        return self.net(x)


class EmbeddingMLP(nn.Module):
    """M2: Categorical learned embeddings concatenated with scaled continuous features."""

    def __init__(
        self,
        num_dim: int,
        cat_cardinalities: list[int],
        out_dim: int,
        hidden_dims: list[int] | None = None,
        dropout: float = 0.25,
        activation: str = "relu",
    ) -> None:
        super().__init__()
        self.embeddings = nn.ModuleList()
        emb_total = 0
        for card in cat_cardinalities:
            emb_dim = min(16, max(2, (card + 1) // 2))
            self.embeddings.append(nn.Embedding(card, emb_dim))
            emb_total += emb_dim

        self.num_bn = nn.BatchNorm1d(num_dim) if num_dim > 0 else nn.Identity()
        dims = hidden_dims or [128, 64]
        layers: list[nn.Module] = []
        prev = num_dim + emb_total
        for h in dims:
            layers.extend(
                [
                    nn.Linear(prev, h),
                    nn.BatchNorm1d(h),
                    _make_activation(activation),
                    nn.Dropout(dropout),
                ]
            )
            prev = h
        layers.append(nn.Linear(prev, out_dim))
        self.head = nn.Sequential(*layers)

    def forward(self, num_x: torch.Tensor, cat_x: torch.Tensor | None = None, **_: Any) -> torch.Tensor:
        parts = [self.num_bn(num_x)]
        if cat_x is not None and len(self.embeddings) > 0:
            embs = [emb(cat_x[:, i]) for i, emb in enumerate(self.embeddings)]
            parts.extend(embs)
        h = torch.cat(parts, dim=1)
        return self.head(h)


class StackedLSTMGRU(nn.Module):
    """M3: Stacked LSTM -> GRU sequence network over academic period grades."""

    def __init__(
        self,
        seq_feat_dim: int,
        out_dim: int,
        lstm_hidden: int = 64,
        gru_hidden: int = 32,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(seq_feat_dim, lstm_hidden, batch_first=True)
        self.gru = nn.GRU(lstm_hidden, gru_hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(gru_hidden, out_dim)

    def forward(self, seq_x: torch.Tensor, **_: Any) -> torch.Tensor:
        out_lstm, _ = self.lstm(seq_x)
        _, h_gru = self.gru(out_lstm)
        return self.head(self.drop(h_gru[-1]))


class HybridStaticTemporalNet(nn.Module):
    """M4: Proposed Hybrid Static-Temporal Network with optional Gated Feature Attention."""

    def __init__(
        self,
        static_dim: int,
        seq_feat_dim: int,
        out_dim: int,
        dropout: float = 0.25,
        activation: str = "relu",
        use_feature_gate: bool = True,
        use_temporal: bool = True,
    ) -> None:
        super().__init__()
        self.use_feature_gate = use_feature_gate
        self.use_temporal = use_temporal

        if use_feature_gate:
            self.gate = nn.Sequential(
                nn.Linear(static_dim, static_dim),
                nn.Sigmoid(),
            )
        else:
            self.gate = None

        self.static_branch = nn.Sequential(
            nn.Linear(static_dim, 128),
            nn.BatchNorm1d(128),
            _make_activation(activation),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            _make_activation(activation),
        )

        if use_temporal:
            self.bilstm = nn.LSTM(seq_feat_dim, 64, batch_first=True, bidirectional=True)
            self.gru = nn.GRU(128, 32, batch_first=True)
            fusion_in = 64 + 32
        else:
            self.bilstm = None
            self.gru = None
            fusion_in = 64

        self.fusion_head = nn.Sequential(
            nn.Linear(fusion_in, 64),
            _make_activation(activation),
            nn.Dropout(dropout),
            nn.Linear(64, out_dim),
        )

    def forward(
        self,
        static_x: torch.Tensor,
        seq_x: torch.Tensor | None = None,
        return_gate: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if self.gate is not None:
            gate_weights = self.gate(static_x)
            static_in = static_x * gate_weights
        else:
            gate_weights = torch.ones_like(static_x)
            static_in = static_x

        h_static = self.static_branch(static_in)

        if self.use_temporal and seq_x is not None and self.bilstm is not None and self.gru is not None:
            out_bi, _ = self.bilstm(seq_x)
            _, h_gru = self.gru(out_bi)
            h_temp = h_gru[-1]
            h = torch.cat([h_static, h_temp], dim=1)
        else:
            h = h_static

        logits = self.fusion_head(h)
        if return_gate:
            return logits, gate_weights
        return logits


@dataclass
class TrainConfig:
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 32
    max_epochs: int = 120
    patience: int = 18
    dropout: float = 0.25
    activation: str = "relu"
    hidden_dims: tuple[int, ...] = (128, 64)


def _compute_class_weights(y: np.ndarray, n_classes: int) -> torch.Tensor:
    counts = np.bincount(y, minlength=n_classes).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    weights = len(y) / (n_classes * counts)
    return torch.tensor(weights, dtype=torch.float32)


def _fit_temperature(logits: np.ndarray, y_val: np.ndarray) -> float:
    """Fit scalar temperature > 0 on validation logits to minimize NLL (calibration)."""
    if len(y_val) < 10:
        return 1.0
    logits_t = torch.tensor(logits, dtype=torch.float32)
    y_t = torch.tensor(y_val, dtype=torch.long)
    log_temp = nn.Parameter(torch.zeros(1))
    opt = torch.optim.LBFGS([log_temp], lr=0.1, max_iter=30)
    criterion = nn.CrossEntropyLoss()

    def closure() -> torch.Tensor:
        opt.zero_grad()
        temp = torch.exp(log_temp).clamp(0.2, 5.0)
        loss = criterion(logits_t / temp, y_t)
        loss.backward()
        return loss

    opt.step(closure)
    return float(torch.exp(log_temp).clamp(0.2, 5.0).item())


def _softmax_np(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


def train_and_predict_deep(
    model_fn,
    tensors_train: tuple[np.ndarray, ...],
    y_train: np.ndarray,
    tensors_val: tuple[np.ndarray, ...],
    y_val: np.ndarray,
    tensors_test: tuple[np.ndarray, ...],
    is_classification: bool,
    n_classes: int,
    cfg: TrainConfig,
    seed: int = 42,
    calibrate: bool = True,
) -> tuple[np.ndarray, np.ndarray | None, nn.Module]:
    """Train a PyTorch model with early stopping + optional temperature scaling."""
    set_torch_seed(seed)
    model = model_fn()

    tr_t = [torch.tensor(a, dtype=torch.int64 if a.dtype == np.int64 else torch.float32) for a in tensors_train]
    va_t = [torch.tensor(a, dtype=torch.int64 if a.dtype == np.int64 else torch.float32) for a in tensors_val]
    te_t = [torch.tensor(a, dtype=torch.int64 if a.dtype == np.int64 else torch.float32) for a in tensors_test]

    y_tr_t = torch.tensor(y_train, dtype=torch.long if is_classification else torch.float32)
    y_va_t = torch.tensor(y_val, dtype=torch.long if is_classification else torch.float32)

    ds_tr = TensorDataset(*tr_t, y_tr_t)
    # Drop last only if a batch of size 1 would break BatchNorm1d
    drop_last = len(y_train) > cfg.batch_size and (len(y_train) % cfg.batch_size == 1)
    loader = DataLoader(ds_tr, batch_size=cfg.batch_size, shuffle=True, drop_last=drop_last)

    if is_classification:
        cw = _compute_class_weights(y_train, n_classes)
        criterion: nn.Module = nn.CrossEntropyLoss(weight=cw)
    else:
        criterion = nn.HuberLoss(delta=1.5)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=6)

    best_val_loss = float("inf")
    best_state = {k: v.clone() for k, v in model.state_dict().items()}
    no_improve = 0

    for _epoch in range(cfg.max_epochs):
        model.train()
        for batch in loader:
            *x_parts, yb = batch
            optimizer.zero_grad()
            out = model(*x_parts)
            if not is_classification:
                out = out.squeeze(-1)
            loss = criterion(out, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_out = model(*va_t)
            if not is_classification:
                val_out = val_out.squeeze(-1)
            val_loss = float(criterion(val_out, y_va_t).item())

        scheduler.step(val_loss)
        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= cfg.patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_logits = model(*va_t).numpy()
        test_logits = model(*te_t).numpy()

    if is_classification:
        temp = _fit_temperature(val_logits, y_val) if calibrate else 1.0
        probs = _softmax_np(test_logits / temp)
        preds = np.argmax(probs, axis=1)
        return preds, probs, model

    preds = test_logits.squeeze(-1)
    return preds, None, model
