"""R1/R2/R3 integration for the supplied, offline Red Team handoff."""

import hashlib
import importlib.util
import json
from collections import deque
from datetime import datetime, timedelta, timezone
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from .handoff_report import write_summary
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from .data_prep import (
    NUMERIC_FEATURES, RED_NETWORK_SCENARIO_ID, WORKSPACE_ROOT, _restore_red_network_trace,
)
from .detectors import evaluate_predictions
from .handoff_model import HandoffDetector, TTL_FEATURES, train_handoff_mlp
from .rl_triage import recommend_rl_action, train_rl_triage_agent
from .soar import DETECTION_THRESHOLD, process_alert

HANDOFF = WORKSPACE_ROOT / "data" / "red_handoff"
LOGIN_ID = "RT-A1-FAILED-LOGINS"
HTTP_ID = "RT-A1-SIMULATED-HTTP-LOGS"


def _read_proof(directory: Path, scenario_id: str) -> dict:
    path = directory / "scenarios" / f"{scenario_id}.json"
    scenario = json.loads(path.read_text(encoding="utf-8"))
    proof = scenario["proof"]
    if proof["scenario_id"] != scenario_id or not proof["events"]:
        raise ValueError(f"Invalid evidence in {path}")
    if scenario_id != RED_NETWORK_SCENARIO_ID:
        payload = json.dumps(proof["events"], sort_keys=True).encode("utf-8")
        if hashlib.sha256(payload).hexdigest() != proof["hash"]:
            raise ValueError(f"Event SHA-256 does not match {path}")
    return scenario


def load_handoff_split(csv_path: Path, network_scenario: dict) -> dict:
    """Keep the exact Red test split and reserve matching features from development."""
    # Both projects are launched as src.*. Load the shared Red module by path.
    spec = importlib.util.spec_from_file_location("red_dataset", WORKSPACE_ROOT / "src" / "dataset.py")
    shared = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(shared)
    if shared.UNSW_FEATURES != NUMERIC_FEATURES:
        raise ValueError("Red and Blue must agree on the order of the 19 UNSW-NB15 features")

    trace = _restore_red_network_trace(pd.read_csv(csv_path), csv_path, network_scenario)
    split = shared.load_unsw_split(csv_path, sample_size=6000, test_size=0.30, random_state=42)
    if len(split["X_train"]) != 4200 or len(split["X_test"]) != 1800:
        raise ValueError("Expected the 6,000-row Red split (4,200 development, 1,800 test)")

    columns = list(NUMERIC_FEATURES)
    reserved = pd.concat([trace[columns], split["X_test"]], ignore_index=True)
    train_pool = split["X_train"]
    keep = ~pd.MultiIndex.from_frame(train_pool).isin(pd.MultiIndex.from_frame(reserved))
    development = train_pool.loc[keep]
    train, val = train_test_split(
        development, test_size=0.20, stratify=split["y_train"].loc[development.index], random_state=42,
    )
    return {
        "train": train,
        "val": val,
        "y_train": split["y_train"].loc[train.index],
        "y_val": split["y_train"].loc[val.index],
        "test": split["X_test"],
        "y_test": split["y_test"],
        "trace": trace,
        "profile": {
            "source_sha256": split["profile"]["sha256"],
            "red_sample_size": 6000,
            "red_test_size": 0.30,
            "random_state": 42,
            "excluded_from_development": int((~keep).sum()),
            "train_count": len(train),
            "validation_count": len(val),
            "test_count": len(split["X_test"]),
        },
    }


def _alert(audit_path, q_table, event_id, event_type, probability, label=None, threshold=DETECTION_THRESHOLD):
    return process_alert(
        event_id=event_id,
        event_type=event_type,
        attack_prob=probability,
        anomaly_score=0.0,
        rl_action=recommend_rl_action(
            q_table, severity=probability, confidence=probability, high_cost_asset=False,
        ),
        true_label=label,
        category="Red handoff replay",
        threshold=threshold,
        audit_path=audit_path,
    )


def _replay_logs(events, scenario_id, q_table, audit_path):
    start = perf_counter()
    windows = {}
    first_alert = None
    first_delay = None
    login = scenario_id == LOGIN_ID
    parsed = [(datetime.fromisoformat(event["timestamp"]), event) for event in events]
    first_seen = min(timestamp for timestamp, _ in parsed)
    for timestamp, event in sorted(parsed, key=lambda record: record[0]):
        key = (event["source"], event["target"])
        if key not in windows:
            windows[key] = deque(maxlen=10)
        window = windows[key]
        suspicious = event["outcome"] == "failed" if login else event["status_code"] in (401, 403, 404)
        window.append((timestamp, suspicious))
        while timestamp - window[0][0] > timedelta(seconds=60):
            window.popleft()
        count = sum(flag for _, flag in window)
        if first_alert is None and count >= 5:
            event_type = "failed_login_burst" if login else "http_error_burst"
            first_alert = _alert(
                audit_path, q_table, event["event_id"], event_type, count / len(window),
            )
            first_delay = (timestamp - first_seen).total_seconds() * 1000
    return {
        "scenario_id": scenario_id,
        "detected": first_alert is not None,
        "delay_ms": first_delay,
        "delay_basis": "trace_timestamp",
        "playbooks": [first_alert["playbook"]] if first_alert else [],
        "first_alert_id": first_alert["event_id"] if first_alert else None,
        "events": len(events),
        "processing_ms": round((perf_counter() - start) * 1000, 3),
    }


def _replay_network(trace, detector, q_table, audit_path, *, features_in=NUMERIC_FEATURES,
                    threshold=DETECTION_THRESHOLD):
    start = perf_counter()
    results = []
    first_detection_ms = None
    playbooks = set()
    features = trace.loc[:, list(features_in)]
    for index, row in trace.iterrows():
        attack_probability = float(detector.predict_proba(features.iloc[[index]])[0])
        detected = attack_probability >= threshold
        label = int(row["label"])
        event_id = f"RED-TRACE-{index + 1:04d}"
        playbook = None
        if detected:
            if label == 1 and first_detection_ms is None:
                first_detection_ms = round((perf_counter() - start) * 1000, 3)
            alert = _alert(audit_path, q_table, event_id, "network_flow", attack_probability, label, threshold)
            playbook = alert["playbook"]
            playbooks.add(playbook)
        results.append({
            "event_id": event_id, "source_row_id": int(row["id"]), "label": label,
            "prediction": int(detected), "attack_probability": attack_probability, "playbook": playbook,
        })
    return {
        "scenario_id": RED_NETWORK_SCENARIO_ID,
        "detected": first_detection_ms is not None,
        "delay_ms": first_detection_ms,
        "delay_basis": "local_replay_to_first_true_positive",
        "playbooks": sorted(playbooks),
        "events": len(results),
        "processing_ms": round((perf_counter() - start) * 1000, 3),
        "metrics": evaluate_predictions(
            trace["label"], [event["prediction"] for event in results],
            [event["attack_probability"] for event in results],
        ),
        "network_events": results,
    }


def _replay_summary_csv(path, q_table, audit_path):
    probabilities, predictions, labels = [], [], []
    for index, row in enumerate(pd.read_csv(path).itertuples(index=False), start=1):
        login_rate, http_rate = row.failed_login_rate, row.http_error_rate
        score = max(login_rate, http_rate)
        detected = score >= 0.25
        if detected:
            kind = "failed_login_burst" if login_rate >= http_rate else "http_error_burst"
            _alert(audit_path, q_table, f"RED-CSV-{index:04d}", kind, score, int(row.label))
        probabilities.append(score)
        predictions.append(int(detected))
        labels.append(int(row.label))
    return evaluate_predictions(labels, predictions, probabilities)


def run_handoff(csv_path: Path, output: Path, directory: Path = HANDOFF) -> Path:
    scenarios = {key: _read_proof(directory, key) for key in (LOGIN_ID, RED_NETWORK_SCENARIO_ID, HTTP_ID)}
    http_path = directory / "blue_team_http_logs.jsonl"
    http = [json.loads(line) for line in http_path.read_text(encoding="utf-8").splitlines()]
    if http != scenarios[HTTP_ID]["proof"]["events"]:
        raise ValueError("HTTP JSONL does not reproduce the supplied scenario evidence")
    split = load_handoff_split(csv_path, scenarios[RED_NETWORK_SCENARIO_ID])
    scaler = StandardScaler().fit(split["train"])
    train = scaler.transform(split["train"]).astype(np.float32)
    val = scaler.transform(split["val"]).astype(np.float32)
    now = datetime.now(timezone.utc)
    output = output / now.strftime("%Y%m%dT%H%M%S%fZ")
    output.mkdir(parents=True)

    test_metrics = {}
    for name, defended in (("blue_mlp", False), ("e5_detector", True)):
        model = train_handoff_mlp(train, split["y_train"], val, split["y_val"], defended=defended)
        detector = HandoffDetector(model, scaler)
        probability = detector.predict_proba(split["test"])
        test_metrics[name] = evaluate_predictions(
            split["y_test"], (probability >= DETECTION_THRESHOLD).astype(int), probability,
        )
        model.save(output / f"{name}.keras")
    joblib.dump(scaler, output / "scaler.joblib")

    test = scaler.transform(split["test"]).astype(np.float32)
    logistic = LogisticRegression(max_iter=2000, random_state=42).fit(train, split["y_train"])
    scores = logistic.predict_proba(test)[:, 1]
    test_metrics["logistic_regression"] = evaluate_predictions(
        split["y_test"], (scores >= DETECTION_THRESHOLD).astype(int), scores,
    )
    # Novelty detection uses only normal training flows and never triggers containment.
    normal = train[split["y_train"].to_numpy() == 0]
    isolation = IsolationForest(random_state=42).fit(normal)
    test_metrics["isolation_forest_triage"] = evaluate_predictions(
        split["y_test"], isolation.predict(test) == -1, -isolation.decision_function(test),
    )

    forest_metrics = {}
    ablated = [name for name in NUMERIC_FEATURES if name not in TTL_FEATURES]
    for name, features in (("all_features", list(NUMERIC_FEATURES)), ("without_ttl", ablated)):
        forest = RandomForestClassifier(n_estimators=150, random_state=42, class_weight="balanced")
        forest.fit(split["train"][features], split["y_train"])
        probability = forest.predict_proba(split["test"][features])[:, 1]
        forest_metrics[name] = evaluate_predictions(
            split["y_test"], (probability >= DETECTION_THRESHOLD).astype(int), probability,
        )

    q_table, rl_summary = train_rl_triage_agent(episodes=3000, eval_episodes=600, random_state=42)
    audit = output / "soar_audit.jsonl"
    audit.touch()
    defended_detector = HandoffDetector.load(output)
    replay = [
        _replay_logs(scenarios[LOGIN_ID]["proof"]["events"], LOGIN_ID, q_table, audit),
        _replay_network(split["trace"], defended_detector, q_table, audit),
        _replay_logs(http, HTTP_ID, q_table, audit),
    ]
    report = {
        "generated_at": now.isoformat(),
        "split": split["profile"],
        "raw_features": NUMERIC_FEATURES,
        "e5_excluded_features": TTL_FEATURES,
        "detection_threshold": DETECTION_THRESHOLD,
        "test_metrics": test_metrics,
        "triage": rl_summary,
        "random_forest_ablation": forest_metrics,
        "scenarios": replay,
        "summary_csv_replay": _replay_summary_csv(directory / "red_team_trace.csv", q_table, audit),
    }
    report_path = output / "blue_handoff_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    write_summary(output, report)
    return report_path
