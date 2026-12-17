"""Second-framework mini-example (Section 7.7) using PyTorch on UNSW-NB15."""

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.preprocessing import StandardScaler

from .dataset import load_unsw_split


def run() -> dict:
    """Train and evaluate a small PyTorch MLP on log1p-normalized UNSW-NB15 features."""
    try:
        import torch
        from torch import nn
    except ImportError as exc:
        raise RuntimeError("PyTorch is not installed. Run: py -m pip install torch") from exc

    torch.manual_seed(42)
    split = load_unsw_split(sample_size=2000, test_size=0.30, random_state=42)

    scaler = StandardScaler()
    X_train_raw = np.log1p(np.maximum(0.0, split["X_train"].to_numpy(dtype=float)))
    X_test_raw = np.log1p(np.maximum(0.0, split["X_test"].to_numpy(dtype=float)))
    X_train = torch.tensor(scaler.fit_transform(X_train_raw), dtype=torch.float32)
    y_train = torch.tensor(split["y_train"].to_numpy(), dtype=torch.float32).unsqueeze(1)
    X_test = torch.tensor(scaler.transform(X_test_raw), dtype=torch.float32)
    y_test = split["y_test"].to_numpy(dtype=int)

    model = nn.Sequential(
        nn.Linear(X_train.shape[1], 32),
        nn.ReLU(),
        nn.Dropout(0.1),
        nn.Linear(32, 16),
        nn.ReLU(),
        nn.Linear(16, 1),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.008)
    loss_fn = nn.BCEWithLogitsLoss()

    model.train()
    for _ in range(80):
        optimizer.zero_grad()
        loss = loss_fn(model(X_train), y_train)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        probs = torch.sigmoid(model(X_test)).numpy().flatten()
        preds = (probs >= 0.5).astype(int)

    return {
        "framework": "PyTorch",
        "dataset": "UNSW-NB15 (log1p-scaled stratified sample)",
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "accuracy": round(float(accuracy_score(y_test, preds)), 4),
        "precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, preds, zero_division=0)), 4),
        "note": "Section 7.7 second-framework mini-example (assuming Blue Team main MLP uses TensorFlow/Keras).",
    }
