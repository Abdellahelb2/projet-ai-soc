"""Module C (C1-C4): Supervised, Unsupervised, and Neural Network SOC detectors."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

if TYPE_CHECKING:
    from torch import nn


def build_soc_mlp(input_dim: int, random_state: int = 42) -> nn.Sequential:
    import torch
    from torch import nn

    torch.manual_seed(random_state)
    return nn.Sequential(
        nn.Linear(input_dim, 128),
        nn.ReLU(),
        nn.Dropout(0.15),
        nn.Linear(128, 64),
        nn.ReLU(),
        nn.Dropout(0.10),
        nn.Linear(64, 2),
    )


def train_soc_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = 80,
    lr: float = 0.003,
    random_state: int = 42,
) -> tuple[nn.Sequential, dict]:
    """Train main PyTorch MLP detector with validation-loss monitoring."""
    import torch
    from torch import nn

    model = build_soc_mlp(X_train.shape[1], random_state=random_state)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()

    X_tr = torch.tensor(X_train, dtype=torch.float32)
    y_tr = torch.tensor(y_train, dtype=torch.long)
    X_va = torch.tensor(X_val, dtype=torch.float32)
    y_va = torch.tensor(y_val, dtype=torch.long)

    best_val_loss = float("inf")
    best_state = None
    for _ in range(epochs):
        model.train()
        optimizer.zero_grad()
        loss = loss_fn(model(X_tr), y_tr)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(X_va), y_va).item())
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = {k: v.clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, {"best_val_loss": round(best_val_loss, 4)}


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None = None,
    fn_unit_cost: float = 10.0,
    fp_unit_cost: float = 1.0,
) -> dict:
    """Compute classification metrics + SOC FN/FP cost analysis (C1, C2)."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    precision = float(precision_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    acc = float(accuracy_score(y_true, y_pred))
    fnr = float(fn / (tp + fn)) if (tp + fn) else 0.0
    fpr = float(fp / (tn + fp)) if (tn + fp) else 0.0
    auc = float(roc_auc_score(y_true, y_prob)) if y_prob is not None and len(np.unique(y_true)) > 1 else None
    total_cost = float(fn * fn_unit_cost + fp * fp_unit_cost)

    return {
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "accuracy": round(acc, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "false_negative_rate": round(fnr, 4),
        "false_positive_rate": round(fpr, 4),
        "roc_auc": round(auc, 4) if auc is not None else None,
        "operational_cost": round(total_cost, 1),
    }


@dataclass
class BlueDetectionSuite:
    """Container holding all trained Module C detectors, multi-class classifier, and XAI."""

    logistic_regression: LogisticRegression
    random_forest: RandomForestClassifier
    mlp_model: nn.Sequential
    isolation_forest: IsolationForest
    kmeans: KMeans
    iso_min: float
    iso_max: float
    family_classifier: RandomForestClassifier | None = None
    feature_names: tuple[str, ...] = ()

    def predict_mlp_proba(self, X: np.ndarray) -> np.ndarray:
        import torch

        self.mlp_model.eval()
        with torch.no_grad():
            logits = self.mlp_model(torch.tensor(X, dtype=torch.float32))
            return torch.softmax(logits, dim=1)[:, 1].numpy()

    def predict_ensemble_proba(self, X: np.ndarray) -> np.ndarray:
        """Weighted probability blend of RandomForest (0.55) + MLP (0.45)."""
        rf_p = self.random_forest.predict_proba(X)[:, 1]
        mlp_p = self.predict_mlp_proba(X)
        return 0.55 * rf_p + 0.45 * mlp_p

    def predict_attack_family(self, X: np.ndarray) -> list[str]:
        if self.family_classifier is None:
            return ["Unknown"] * len(X)
        return [str(lbl) for lbl in self.family_classifier.predict(X)]

    def explain_flow(self, x_row: np.ndarray, top_k: int = 3) -> list[str]:
        """Return top contributing features for a single transformed flow (XAI)."""
        if not self.feature_names:
            return []
        importances = self.random_forest.feature_importances_
        coefs = self.logistic_regression.coef_[0]
        # Combine RF importance magnitude with LogReg directional sign on standardized input
        scores = np.abs(x_row) * (0.65 * importances + 0.35 * np.abs(coefs) / max(np.abs(coefs).sum(), 1e-6))
        top_indices = np.argsort(scores)[::-1][:top_k]
        reasons = []
        for idx in top_indices:
            raw_name = self.feature_names[idx]
            clean_name = raw_name.replace("num__", "").replace("cat__", "")
            direction = "+" if x_row[idx] * coefs[idx] >= 0 else "-"
            reasons.append(f"{clean_name} ({direction}{scores[idx]:.2f})")
        return reasons

    def anomaly_score(self, X: np.ndarray) -> np.ndarray:
        """Normalized [0, 1] IsolationForest triage score (C3: enrichment only)."""
        raw = -self.isolation_forest.decision_function(X)
        denom = max(self.iso_max - self.iso_min, 1e-6)
        return np.clip((raw - self.iso_min) / denom, 0.0, 1.0)


def train_detection_suite(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    cats_train: np.ndarray | list[str] | None = None,
    cats_test: np.ndarray | list[str] | None = None,
    feature_names: tuple[str, ...] = (),
    random_state: int = 42,
) -> tuple[BlueDetectionSuite, dict]:
    """Train LogReg, RandomForest, PyTorch MLP, Multi-class Family RF, IsolationForest, and KMeans."""
    lr = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=random_state)
    lr.fit(X_train, y_train)

    rf = RandomForestClassifier(
        n_estimators=150,
        max_depth=14,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)

    family_clf = None
    multiclass_report = {}
    if cats_train is not None and cats_test is not None:
        family_clf = RandomForestClassifier(
            n_estimators=120,
            max_depth=14,
            class_weight="balanced_subsample",
            random_state=random_state,
            n_jobs=-1,
        )
        family_clf.fit(X_train, list(cats_train))
        fam_preds = family_clf.predict(X_test)
        multiclass_report = {
            "accuracy": round(float(accuracy_score(list(cats_test), fam_preds)), 4),
            "macro_f1": round(float(f1_score(list(cats_test), fam_preds, average="macro", zero_division=0)), 4),
            "weighted_f1": round(float(f1_score(list(cats_test), fam_preds, average="weighted", zero_division=0)), 4),
            "classes": sorted(list(set(cats_train))),
        }

    mlp, mlp_meta = train_soc_mlp(X_train, y_train, X_val, y_val, random_state=random_state)

    # Unsupervised detectors fit strictly on training features
    iso = IsolationForest(n_estimators=100, contamination="auto", random_state=random_state, n_jobs=-1)
    iso.fit(X_train)
    raw_iso_train = -iso.decision_function(X_train)
    iso_min = float(np.percentile(raw_iso_train, 1))
    iso_max = float(np.percentile(raw_iso_train, 99))

    kmeans = KMeans(n_clusters=4, n_init=10, random_state=random_state)
    kmeans.fit(X_train)

    suite = BlueDetectionSuite(
        logistic_regression=lr,
        random_forest=rf,
        mlp_model=mlp,
        isolation_forest=iso,
        kmeans=kmeans,
        iso_min=iso_min,
        iso_max=iso_max,
        family_classifier=family_clf,
        feature_names=tuple(feature_names),
    )

    lr_prob = lr.predict_proba(X_test)[:, 1]
    rf_prob = rf.predict_proba(X_test)[:, 1]
    mlp_prob = suite.predict_mlp_proba(X_test)
    ens_prob = suite.predict_ensemble_proba(X_test)
    iso_score = suite.anomaly_score(X_test)

    km_dists = np.min(kmeans.transform(X_test), axis=1)
    km_thresh = float(np.percentile(np.min(kmeans.transform(X_train), axis=1), 75))

    # Global top-8 feature importances for XAI summary
    top_features = []
    if feature_names:
        for idx in np.argsort(rf.feature_importances_)[::-1][:8]:
            clean = feature_names[idx].replace("num__", "").replace("cat__", "")
            top_features.append({"feature": clean, "importance": round(float(rf.feature_importances_[idx]), 4)})

    report = {
        "cost_model": {
            "fn_unit_cost": 10.0,
            "fp_unit_cost": 1.0,
            "explanation": "Missed attacks (FN) carry 10x higher operational risk than false alarms (FP) in SOC triage (C1).",
        },
        "supervised": {
            "LogisticRegression": evaluate_predictions(y_test, (lr_prob >= 0.5).astype(int), lr_prob),
            "RandomForest": evaluate_predictions(y_test, (rf_prob >= 0.5).astype(int), rf_prob),
            "PyTorch_MLP": {
                **evaluate_predictions(y_test, (mlp_prob >= 0.5).astype(int), mlp_prob),
                **mlp_meta,
            },
            "SOC_Ensemble": evaluate_predictions(y_test, (ens_prob >= 0.5).astype(int), ens_prob),
        },
        "multiclass_attack_family": multiclass_report,
        "top_global_features": top_features,
        "unsupervised_triage": {
            "c3_policy": "Anomaly scores and cluster distances are used strictly for alert prioritization, never as standalone proof of attack (C3).",
            "IsolationForest_flagged_rate": round(float((iso_score >= 0.65).mean()), 4),
            "IsolationForest_attack_overlap": round(float(iso_score[y_test == 1].mean()), 4),
            "IsolationForest_normal_mean": round(float(iso_score[y_test == 0].mean()), 4),
            "KMeans_high_distance_rate": round(float((km_dists >= km_thresh).mean()), 4),
        },
    }
    return suite, report
