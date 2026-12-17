"""Module E1-E4 & E6: Adversarial AI evaluation with ART and tabular constraints."""

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pandas as pd
import torch
from torch import nn

from .dataset import INTEGER_FEATURES
from .model_adapter import DetectorBundle, fit_pytorch_mlp


def _import_art():
    """Import ART using a workspace-local .art config when home/.art/config.json is absent."""
    home = Path(os.path.expanduser("~"))
    art_cfg = home / ".art" / "config.json"
    saved_env = {k: os.environ.get(k) for k in ("USERPROFILE", "HOME")}
    if not art_cfg.exists():
        local_home = Path(__file__).resolve().parent.parent / "output"
        local_home.mkdir(parents=True, exist_ok=True)
        os.environ["USERPROFILE"] = str(local_home)
        os.environ["HOME"] = str(local_home)
    try:
        from art.attacks.evasion import FastGradientMethod
        from art.estimators.classification import PyTorchClassifier, SklearnClassifier
        return FastGradientMethod, PyTorchClassifier, SklearnClassifier
    finally:
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


DOMAINS = {
    "failed_login_rate": (0.0, 1.0),
    "packet_rate": (0.0, 1000.0),
    "http_error_rate": (0.0, 1.0),
    "bytes_sent": (0.0, 100_000.0),
}


@dataclass(frozen=True)
class AdversarialExample:
    original: dict[str, float]
    perturbed: dict[str, float]
    delta: dict[str, float]


def clamp_features(features: dict[str, float]) -> dict[str, float]:
    result = {}
    for name, value in features.items():
        if name not in DOMAINS:
            raise ValueError(f"Unknown or unapproved feature: {name}")
        low, high = DOMAINS[name]
        numeric = float(value)
        if not math.isfinite(numeric):
            raise ValueError(f"Feature must be finite: {name}")
        result[name] = max(low, min(high, numeric))
    return result


def perturb_example(
    features: dict[str, float],
    packet_delta: float = -150.0,
    login_delta: float = -0.08,
    http_error_delta: float = -0.08,
) -> AdversarialExample:
    original = clamp_features(features)
    perturbed = dict(original)
    perturbed["packet_rate"] = original["packet_rate"] + packet_delta
    if "failed_login_rate" in perturbed:
        perturbed["failed_login_rate"] = original["failed_login_rate"] + login_delta
    if "http_error_rate" in perturbed:
        perturbed["http_error_rate"] = original["http_error_rate"] + http_error_delta
    perturbed = clamp_features(perturbed)
    delta = {name: perturbed[name] - original[name] for name in perturbed}
    return AdversarialExample(original, perturbed, delta)


def confusion_metrics(labels: Iterable[int], predictions: Iterable[int]) -> dict:
    labels = list(labels)
    predictions = list(predictions)
    if len(labels) != len(predictions):
        raise ValueError("Labels and predictions must have the same length")
    tp = tn = fp = fn = 0
    for label, prediction in zip(labels, predictions):
        if label == 1 and prediction == 1:
            tp += 1
        elif label == 0 and prediction == 0:
            tn += 1
        elif label == 0 and prediction == 1:
            fp += 1
        else:
            fn += 1
    recall = tp / (tp + fn) if tp + fn else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = (tp + tn) / len(labels) if labels else 0.0
    return {
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "accuracy": round(accuracy, 4),
        "recall": round(recall, 4),
        "false_negative_rate": round(fn / (tp + fn) if tp + fn else 0.0, 4),
        "precision": round(precision, 4),
        "f1": round(f1, 4),
    }


def evaluate_perturbations(
    examples: Iterable[dict[str, float]],
    labels: Iterable[int],
    predictor: Callable[[dict[str, float]], int],
) -> dict:
    labels = list(labels)
    original_predictions = []
    perturbed_predictions = []
    perturbations = []
    for features in examples:
        perturbed = perturb_example(features)
        perturbations.append({
            "original": perturbed.original,
            "perturbed": perturbed.perturbed,
            "delta": perturbed.delta,
            "changed_features": [
                name for name, value in perturbed.delta.items() if value != 0
            ],
        })
        original_predictions.append(predictor(perturbed.original))
        perturbed_predictions.append(predictor(perturbed.perturbed))
    return {
        "constraint": "Feature values are clamped to documented domains.",
        "method": {
            "packet_rate_delta": -150.0,
            "failed_login_rate_delta": -0.08,
            "http_error_rate_delta": -0.08,
            "note": "Fixed, deterministic deltas; no real traffic is generated or modified.",
        },
        "before": confusion_metrics(labels, original_predictions),
        "after": confusion_metrics(labels, perturbed_predictions),
        "perturbations": perturbations,
    }


def enforce_unsw_constraints(
    X_adv: np.ndarray,
    feature_names: tuple[str, ...],
    train_mins: np.ndarray,
    train_maxs: np.ndarray,
) -> np.ndarray:
    """Enforce UNSW-NB15 domain bounds, integer types, and physical flow invariants (E3)."""
    idx = {name: i for i, name in enumerate(feature_names)}
    constrained = np.clip(X_adv.copy(), train_mins, train_maxs)

    for name in INTEGER_FEATURES:
        if name in idx:
            constrained[:, idx[name]] = np.round(np.maximum(0.0, constrained[:, idx[name]]))

    if "spkts" in idx:
        constrained[:, idx["spkts"]] = np.maximum(1.0, constrained[:, idx["spkts"]])
    if "dur" in idx:
        constrained[:, idx["dur"]] = np.maximum(1e-6, constrained[:, idx["dur"]])

    # Recompute derived physical flow features to preserve cross-feature coherence
    if {"sbytes", "spkts", "smean"}.issubset(idx):
        constrained[:, idx["smean"]] = np.round(
            constrained[:, idx["sbytes"]] / np.maximum(1.0, constrained[:, idx["spkts"]])
        )
    if {"dbytes", "dpkts", "dmean"}.issubset(idx):
        dpkts = constrained[:, idx["dpkts"]]
        constrained[:, idx["dmean"]] = np.where(
            dpkts > 0, np.round(constrained[:, idx["dbytes"]] / np.maximum(1.0, dpkts)), 0.0
        )
    if {"spkts", "dpkts", "dur", "rate"}.issubset(idx):
        dur = constrained[:, idx["dur"]]
        constrained[:, idx["rate"]] = (constrained[:, idx["spkts"]] + constrained[:, idx["dpkts"]]) / dur
    if {"sbytes", "dur", "sload"}.issubset(idx):
        constrained[:, idx["sload"]] = (constrained[:, idx["sbytes"]] * 8.0) / constrained[:, idx["dur"]]
    if {"dbytes", "dur", "dload"}.issubset(idx):
        constrained[:, idx["dload"]] = (constrained[:, idx["dbytes"]] * 8.0) / constrained[:, idx["dur"]]

    return np.clip(constrained, train_mins, train_maxs)


def _wrap_art_classifier(detector: DetectorBundle, X_train_scaled: np.ndarray):
    FastGradientMethod, PyTorchClassifier, SklearnClassifier = _import_art()
    clip_low = float(X_train_scaled.min())
    clip_high = float(X_train_scaled.max())
    if detector.is_pytorch:
        art_clf = PyTorchClassifier(
            model=detector.model,
            loss=nn.CrossEntropyLoss(),
            input_shape=(X_train_scaled.shape[1],),
            nb_classes=2,
            clip_values=(clip_low, clip_high),
        )
    else:
        art_clf = SklearnClassifier(model=detector.model, clip_values=(clip_low, clip_high))
    return FastGradientMethod, art_clf


def evaluate_unsw_adversarial(
    detector: DetectorBundle,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    eps: float = 0.45,
    random_state: int = 42,
) -> dict:
    """Run ART FGSM on UNSW-NB15 with E3 constraints and class-balanced E5 defense."""
    feature_names = detector.feature_names
    X_train_np = X_train[list(feature_names)].to_numpy(dtype=float)
    X_test_np = X_test[list(feature_names)].to_numpy(dtype=float)
    y_train_np = y_train.to_numpy(dtype=int)
    y_test_np = y_test.to_numpy(dtype=int)

    train_mins = X_train_np.min(axis=0)
    train_maxs = X_train_np.max(axis=0)

    X_train_scaled = detector.transform(X_train_np).astype(np.float32)
    X_test_scaled = detector.transform(X_test_np).astype(np.float32)

    clean_preds = detector.predict(X_test_np)
    before_metrics = confusion_metrics(y_test_np, clean_preds)

    FastGradientMethod, art_classifier = _wrap_art_classifier(detector, X_train_scaled)
    attack = FastGradientMethod(estimator=art_classifier, eps=eps)

    # Perturb only attack rows (label == 1) in test set to evaluate evasion
    attack_mask = y_test_np == 1
    X_test_adv_np = X_test_np.copy()
    raw_adv_scaled = attack.generate(x=X_test_scaled[attack_mask])
    raw_adv_orig = detector.inverse_transform(raw_adv_scaled)
    valid_adv_orig = enforce_unsw_constraints(raw_adv_orig, feature_names, train_mins, train_maxs)
    X_test_adv_np[attack_mask] = valid_adv_orig

    adv_preds = detector.predict(X_test_adv_np)
    after_attack_metrics = confusion_metrics(y_test_np, adv_preds)

    # R3 / Balanced Simulated Blue Team E5 Defense: replace half of training attack
    # rows with constrained adversarial variants so the class prior remains unchanged.
    train_attack_indices = np.where(y_train_np == 1)[0]
    rng = np.random.default_rng(random_state)
    replace_count = max(1, len(train_attack_indices) // 2)
    chosen_indices = rng.choice(train_attack_indices, size=replace_count, replace=False)

    X_train_def_np = X_train_np.copy()
    train_adv_scaled = attack.generate(x=X_train_scaled[chosen_indices])
    train_adv_orig = enforce_unsw_constraints(
        detector.inverse_transform(train_adv_scaled), feature_names, train_mins, train_maxs
    )
    X_train_def_np[chosen_indices] = train_adv_orig
    X_train_def_scaled = detector.transform(X_train_def_np)

    defended_model = fit_pytorch_mlp(
        X_train_def_scaled, y_train_np, epochs=120, lr=0.005, random_state=random_state
    )
    defended_bundle = DetectorBundle(
        name=f"{detector.name} + E5 Adversarial Training",
        scaler=detector.scaler,
        model=defended_model,
        feature_names=feature_names,
        is_pytorch=detector.is_pytorch,
        use_log1p=detector.use_log1p,
    )
    after_defense_attack_metrics = confusion_metrics(y_test_np, defended_bundle.predict(X_test_adv_np))
    after_defense_clean_metrics = confusion_metrics(y_test_np, defended_bundle.predict(X_test_np))

    # Extract 4 illustrative sample comparisons for dashboard inspection
    sample_indices = np.where(attack_mask)[0][:4]
    key_features = ("dur", "spkts", "sbytes", "rate", "sttl", "smean")
    sample_cases = []
    defended_adv_preds = defended_bundle.predict(X_test_adv_np)
    for idx in sample_indices:
        orig_row = {k: round(float(X_test_np[idx, feature_names.index(k)]), 4) for k in key_features}
        pert_row = {k: round(float(X_test_adv_np[idx, feature_names.index(k)]), 4) for k in key_features}
        delta_row = {k: round(pert_row[k] - orig_row[k], 4) for k in key_features}
        sample_cases.append({
            "original": orig_row,
            "perturbed": pert_row,
            "delta": delta_row,
            "changed_features": [k for k, v in delta_row.items() if v != 0],
            "predicted_before": int(clean_preds[idx]),
            "predicted_after_attack": int(adv_preds[idx]),
            "predicted_after_defense": int(defended_adv_preds[idx]),
        })

    evaded_count = int(((clean_preds[attack_mask] == 1) & (adv_preds[attack_mask] == 0)).sum())
    detected_before = int((clean_preds[attack_mask] == 1).sum())
    evasion_rate = round(evaded_count / detected_before, 4) if detected_before else 0.0

    return {
        "target_model": detector.name,
        "framework": "Adversarial Robustness Toolbox (ART) - FastGradientMethod",
        "eps_scaled": eps,
        "evaded_attack_samples": evaded_count,
        "detected_attack_samples_before": detected_before,
        "evasion_rate": evasion_rate,
        "constraint": (
            "All adversarial examples are inverse-transformed from log1p-scaled space, clamped to training "
            "bounds, rounded for integer packet/byte/TTL/count fields, and physical invariants "
            "(smean, dmean, rate, sload, dload) are recomputed."
        ),
        "method": {
            "attack": "ART FastGradientMethod (FGSM) on log1p-normalized UNSW-NB15 features",
            "defense_simulation": (
                f"Class-balanced E5 adversarial training (replaced {replace_count} training attack flows "
                "with constrained FGSM variants; class prior preserved)"
            ),
            "note": "Offline evaluation on held-out UNSW-NB15 test split; no live traffic is modified.",
        },
        "before": before_metrics,
        "after": after_attack_metrics,
        "after_defense": after_defense_attack_metrics,
        "after_defense_clean": after_defense_clean_metrics,
        "perturbations": sample_cases,
    }
