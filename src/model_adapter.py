"""Replaceable local detectors used by the Red Team robustness experiment.

Provides:
1. `train_unsw_detectors(...)`: real PyTorch MLP, LogisticRegression, and
   RandomForestClassifier trained on log1p-normalized UNSW-NB15 features
   without train/test leakage (B4/B5).
2. `predict_label(features)`: backward-compatible single-sample adapter that can
   be replaced by Blue Team's validated detector.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch import nn


def build_pytorch_mlp(input_dim: int, random_state: int = 42) -> nn.Sequential:
    torch.manual_seed(random_state)
    return nn.Sequential(
        nn.Linear(input_dim, 64),
        nn.ReLU(),
        nn.Linear(64, 32),
        nn.ReLU(),
        nn.Linear(32, 2),
    )


def fit_pytorch_mlp(
    X_scaled: np.ndarray,
    y: np.ndarray,
    epochs: int = 120,
    lr: float = 0.005,
    random_state: int = 42,
) -> nn.Sequential:
    model = build_pytorch_mlp(X_scaled.shape[1], random_state=random_state)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    X_t = torch.tensor(X_scaled, dtype=torch.float32)
    y_t = torch.tensor(y, dtype=torch.long)
    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        loss_fn(model(X_t), y_t).backward()
        optimizer.step()
    model.eval()
    return model


@dataclass
class DetectorBundle:
    """Trained detector bundle with explicit train-only log1p + StandardScaler."""

    name: str
    scaler: StandardScaler
    model: object
    feature_names: tuple[str, ...]
    is_pytorch: bool = False
    use_log1p: bool = True

    def transform(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        arr = X[list(self.feature_names)].to_numpy(dtype=float) if isinstance(X, pd.DataFrame) else np.asarray(X, dtype=float)
        if self.use_log1p:
            arr = np.log1p(np.maximum(0.0, arr))
        return self.scaler.transform(arr)

    def inverse_transform(self, X_scaled: np.ndarray) -> np.ndarray:
        unscaled = self.scaler.inverse_transform(X_scaled)
        if self.use_log1p:
            return np.expm1(np.clip(unscaled, -20.0, 25.0))
        return unscaled

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        X_scaled = self.transform(X)
        if self.is_pytorch:
            self.model.eval()
            with torch.no_grad():
                logits = self.model(torch.tensor(X_scaled, dtype=torch.float32))
                return logits.argmax(dim=1).numpy()
        return self.model.predict(X_scaled)


def train_unsw_detectors(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = 42,
) -> dict[str, DetectorBundle]:
    """Fit PyTorch MLP, log1p LogisticRegression, and RandomForest on train split."""
    feature_names = tuple(X_train.columns)
    X_raw = np.log1p(np.maximum(0.0, X_train.to_numpy(dtype=float)))
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)
    y_np = y_train.to_numpy(dtype=int)

    mlp = fit_pytorch_mlp(X_scaled, y_np, epochs=120, lr=0.005, random_state=random_state)

    lr = LogisticRegression(max_iter=1000, random_state=random_state)
    lr.fit(X_scaled, y_np)

    rf = RandomForestClassifier(n_estimators=100, max_depth=12, random_state=random_state, n_jobs=-1)
    rf.fit(X_scaled, y_np)

    return {
        "pytorch_mlp": DetectorBundle("PyTorch MLP (UNSW-NB15)", scaler, mlp, feature_names, is_pytorch=True),
        "logistic_regression": DetectorBundle("LogisticRegression (log1p UNSW-NB15)", scaler, lr, feature_names),
        "random_forest": DetectorBundle("RandomForest (UNSW-NB15)", scaler, rf, feature_names),
    }


def predict_label(features: dict[str, float]) -> int:
    """Backward-compatible single-observation adapter (1 = suspicious, 0 = normal)."""
    failed = features.get("failed_login_rate", 0.0)
    packet_rate = features.get("packet_rate", 0.0)
    http_errors = features.get("http_error_rate", 0.0)
    return int(failed >= 0.35 or packet_rate >= 700 or http_errors >= 0.40)
