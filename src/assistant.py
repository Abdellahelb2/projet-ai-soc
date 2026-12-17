"""Module A2/A4: ML-based scenario selection assistant vs. rule baseline.

Uses purely behavioral signals (failed_login_rate, packet_rate, anomaly_score)
without leaky source-origin flags such as replay_trace.
"""

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_NAMES = ("failed_login_rate", "packet_rate", "anomaly_score")
CLASS_LABELS = ("RT-A1-ANOMALOUS-TRACE", "RT-A1-FAILED-LOGINS")


@dataclass(frozen=True)
class Observation:
    scenario_id: str
    failed_login_rate: float
    packet_rate: float
    anomaly_score: float
    replay_trace: bool = False


def rule_recommendation(observation: Observation) -> str:
    """Deterministic manual threshold baseline (A4)."""
    if observation.failed_login_rate >= 0.25:
        return "RT-A1-FAILED-LOGINS"
    return "RT-A1-ANOMALOUS-TRACE"


def _obs_to_vector(obs: Observation) -> list[float]:
    return [
        float(obs.failed_login_rate),
        float(obs.packet_rate),
        float(obs.anomaly_score),
    ]


def build_assistant_dataset(
    unsw_df: pd.DataFrame | None = None,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Build labeled scenario-triage observations using behavioral features only."""
    rng = np.random.default_rng(random_state)
    rows: list[list[float]] = []
    labels: list[int] = []

    if unsw_df is not None and len(unsw_df) >= 200:
        sample = unsw_df.sample(n=min(400, len(unsw_df)), random_state=random_state)
        for _, row in sample.iterrows():
            raw_rate = float(row.get("rate", 400.0))
            pkt_rate = float(np.clip(raw_rate, 250.0, 2000.0))
            is_attack = int(row.get("label", 0)) == 1
            ct_state = float(row.get("ct_state_ttl", 0.0))
            anom_score = float(
                np.clip((0.55 if is_attack else 0.25) + 0.15 * min(ct_state / 4.0, 1.0) + rng.normal(0, 0.08), 0.05, 0.99)
            )
            # Include occasional noisy web-error traffic (0.25-0.30) that fools a static rule
            failed_rate = float(np.clip(rng.normal(0.11, 0.07), 0.01, 0.30))
            rows.append([failed_rate, pkt_rate, anom_score])
            labels.append(0)  # RT-A1-ANOMALOUS-TRACE

    n_trace = len(rows) if rows else 400
    if not rows:
        for _ in range(n_trace):
            failed_rate = float(np.clip(rng.normal(0.11, 0.07), 0.01, 0.30))
            pkt_rate = float(rng.uniform(450.0, 1400.0))
            anom_score = float(np.clip(0.50 + rng.normal(0, 0.15), 0.05, 0.99))
            rows.append([failed_rate, pkt_rate, anom_score])
            labels.append(0)

    # Failed-login bursts (including stealthy 0.16-0.24 low-and-slow bursts below 0.25 rule)
    for _ in range(n_trace):
        failed_rate = float(np.clip(rng.normal(0.45, 0.18), 0.16, 0.90))
        pkt_rate = float(np.clip(rng.normal(280.0, 90.0), 80.0, 600.0))
        anom_score = float(np.clip(0.48 + 0.45 * failed_rate + rng.normal(0, 0.07), 0.10, 0.99))
        rows.append([failed_rate, pkt_rate, anom_score])
        labels.append(1)  # RT-A1-FAILED-LOGINS

    return np.array(rows, dtype=float), np.array(labels, dtype=int)


def train_scenario_assistant(unsw_df: pd.DataFrame | None = None, random_state: int = 42) -> dict:
    """Train and evaluate a LogisticRegression scenario assistant vs. rule baseline."""
    X, y = build_assistant_dataset(unsw_df=unsw_df, random_state=random_state)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=random_state
    )
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, random_state=random_state)),
    ])
    model.fit(X_train, y_train)

    ai_preds = model.predict(X_test)
    ai_probs = model.predict_proba(X_test)

    rule_preds = np.array([
        1 if rule_recommendation(Observation("", row[0], row[1], row[2])) == "RT-A1-FAILED-LOGINS" else 0
        for row in X_test
    ])

    return {
        "model": model,
        "X_test": X_test,
        "y_test": y_test,
        "ai_metrics": {
            "accuracy": round(float(accuracy_score(y_test, ai_preds)), 4),
            "precision": round(float(precision_score(y_test, ai_preds, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, ai_preds, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, ai_preds, zero_division=0)), 4),
        },
        "rule_metrics": {
            "accuracy": round(float(accuracy_score(y_test, rule_preds)), 4),
            "precision": round(float(precision_score(y_test, rule_preds, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, rule_preds, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, rule_preds, zero_division=0)), 4),
        },
        "test_agreement_rate": round(float((ai_preds == rule_preds).mean()), 4),
        "test_count": int(len(y_test)),
        "ai_probs": ai_probs,
    }


_DEFAULT_ASSISTANT: Pipeline | None = None


def _get_default_assistant() -> Pipeline:
    global _DEFAULT_ASSISTANT
    if _DEFAULT_ASSISTANT is None:
        _DEFAULT_ASSISTANT = train_scenario_assistant()["model"]
    return _DEFAULT_ASSISTANT


def ai_recommendation(observation: Observation, model: Pipeline | None = None) -> tuple[str, float, str]:
    """Classify an observation using the trained scikit-learn LogisticRegression assistant."""
    clf = model or _get_default_assistant()
    vec = np.array([_obs_to_vector(observation)], dtype=float)
    probs = clf.predict_proba(vec)[0]
    pred_idx = int(np.argmax(probs))
    scenario_id = CLASS_LABELS[pred_idx]
    confidence = float(probs[pred_idx])

    scaled = clf.named_steps["scaler"].transform(vec)[0]
    coefs = clf.named_steps["clf"].coef_[0]
    contributions = scaled * coefs
    top_idx = int(np.argmax(np.abs(contributions)))
    top_feature = FEATURE_NAMES[top_idx]
    justification = f"ML classifier driven by {top_feature} (p={confidence:.2f})"
    return scenario_id, confidence, justification


def compare_recommendations(observations: Iterable[Observation], model: Pipeline | None = None) -> dict:
    """Compare ML assistant recommendations against the manual threshold rule (A4)."""
    comparisons = []
    agreement = 0
    for observation in observations:
        ai_id, confidence, justification = ai_recommendation(observation, model=model)
        rule_id = rule_recommendation(observation)
        matches = ai_id == rule_id
        agreement += int(matches)
        comparisons.append({
            "scenario_id": ai_id,
            "rule_recommendation": rule_id,
            "confidence": round(confidence, 4),
            "justification": justification,
            "matches_rule": matches,
        })
    count = len(comparisons)
    return {
        "count": count,
        "agreement_rate": round(agreement / count, 4) if count else 0.0,
        "comparisons": comparisons,
    }
