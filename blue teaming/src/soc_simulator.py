"""End-to-end Blue Team SOC Simulator replaying Red Team & UNSW-NB15 events."""

from collections import Counter
from pathlib import Path

import numpy as np

from .detectors import BlueDetectionSuite, evaluate_predictions
from .rl_triage import recommend_rl_action
from .soar import DETECTION_THRESHOLD, PLAYBOOKS, process_alert


def _score_and_log_flows(
    dataset: dict,
    suite: BlueDetectionSuite,
    q_table: np.ndarray,
    audit_path: Path,
    start_idx: int,
    count: int,
    id_prefix: str = "SOC-FLOW",
) -> list[dict]:
    scores = _score_flows(dataset, suite, q_table, start_idx, count, id_prefix)
    return [process_alert(audit_path=audit_path, **score) for score in scores]


def _score_flows(
    dataset: dict,
    suite: BlueDetectionSuite,
    q_table: np.ndarray,
    start_idx: int,
    count: int,
    id_prefix: str,
) -> list[dict]:
    X_all = dataset["X_test"]
    y_all = dataset["y_test"]
    cats_all = dataset["cats_test"]
    X_raw_all = dataset["X_test_raw"]

    end_idx = min(start_idx + count, len(X_all))
    if start_idx >= end_idx:
        return []

    X_slice = X_all[start_idx:end_idx]
    ens_probs = suite.predict_ensemble_proba(X_slice)
    anom_scores = suite.anomaly_score(X_slice)
    fam_preds = suite.predict_attack_family(X_slice)

    scores = []
    for offset in range(len(X_slice)):
        idx = start_idx + offset
        prob = float(ens_probs[offset])
        anom = float(anom_scores[offset])
        pred_family = fam_preds[offset]
        reasons = suite.explain_flow(X_slice[offset], top_k=3)
        proto = str(X_raw_all.iloc[idx]["proto"])
        service = str(X_raw_all.iloc[idx]["service"])
        high_cost = service in ("http", "ssh", "ftp", "ssl")
        rl_action = recommend_rl_action(
            q_table,
            severity=max(prob, anom),
            confidence=max(prob, 1.0 - prob),
            high_cost_asset=high_cost,
        )

        scores.append(dict(
            event_id=f"{id_prefix}-{idx + 1:04d}",
            event_type=f"network_flow ({proto}/{service})",
            attack_prob=prob,
            anomaly_score=anom,
            rl_action=rl_action,
            true_label=int(y_all[idx]),
            category=str(cats_all.iloc[idx]),
            predicted_family=pred_family,
            top_reasons=reasons,
        ))
    return scores


def replay_red_network_trace(
    trace: dict,
    suite: BlueDetectionSuite,
    q_table: np.ndarray,
    audit_path: Path,
) -> tuple[dict, list[dict]]:
    """Score reserved Red flows and send positive detections to the simulated SOAR."""
    scores = _score_flows(trace, suite, q_table, 0, len(trace["X_test"]), "RED-TRACE")
    probabilities = np.array([score["attack_prob"] for score in scores])
    predictions = (probabilities >= DETECTION_THRESHOLD).astype(int)
    metrics = evaluate_predictions(trace["y_test"], predictions, probabilities)
    outcomes = {
        (1, 1): "detected_attack",
        (1, 0): "missed_attack",
        (0, 1): "false_alert",
        (0, 0): "correctly_ignored",
    }

    events = []
    alerts = []
    for score, source_id, prediction in zip(scores, trace["source_row_ids"], predictions, strict=True):
        event = {
            "event_id": score["event_id"],
            "source_row_id": source_id,
            "true_label": score["true_label"],
            "true_family": score["category"],
            "predicted_family": score["predicted_family"],
            "prediction": int(prediction),
            "attack_probability": score["attack_prob"],
            "outcome": outcomes[score["true_label"], prediction],
        }
        if prediction:
            alert = process_alert(audit_path=audit_path, **score)
            alerts.append(alert)
            event["priority"] = alert["priority"]
            event["playbook"] = alert["playbook"]
        events.append(event)

    return {
        "scenario_id": trace["scenario_id"],
        "source_sha256": trace["source_sha256"],
        "detector": "SOC_Ensemble",
        "threshold": DETECTION_THRESHOLD,
        "total_events": len(events),
        "metrics": metrics,
        "events": events,
    }, alerts


def run_soc_simulation(
    dataset: dict,
    suite: BlueDetectionSuite,
    q_table: np.ndarray,
    red_scenarios: dict,
    audit_path: Path,
    flow_limit: int = 60,
) -> dict:
    """Simulate live SOC ingestion -> AI detection -> XAI -> RL triage -> SOAR playbooks."""
    if audit_path.exists():
        audit_path.unlink()

    alerts = _score_and_log_flows(
        dataset=dataset,
        suite=suite,
        q_table=q_table,
        audit_path=audit_path,
        start_idx=0,
        count=flow_limit,
        id_prefix="SOC-FLOW",
    )

    login_scenario = red_scenarios.get("RT-A1-FAILED-LOGINS")
    if login_scenario:
        login_events = login_scenario.get("proof", {}).get("events", [])[:5]
        for idx, ev in enumerate(login_events):
            rl_action = recommend_rl_action(q_table, severity=0.88, confidence=0.90, high_cost_asset=True)
            alert = process_alert(
                event_id=ev.get("event_id", f"RED-LOGIN-{idx + 1:04d}"),
                event_type="failed_login_burst",
                attack_prob=0.91,
                anomaly_score=0.84,
                rl_action=rl_action,
                true_label=1,
                category="BruteForce-Simulated",
                audit_path=audit_path,
                predicted_family="BruteForce",
                top_reasons=["failed_login_rate (+0.91)", "auth_burst_window (+0.78)", "single_source (+0.45)"],
            )
            alerts.append(alert)

    red_trace = dataset.get("red_trace")
    if red_trace is None:
        return summarize_soc_alerts(alerts, audit_path, cursor=flow_limit)

    replay, red_alerts = replay_red_network_trace(red_trace, suite, q_table, audit_path)
    summary = summarize_soc_alerts(alerts + red_alerts, audit_path, cursor=flow_limit)
    summary["red_trace_replay"] = replay
    summary["total_events_processed"] = len(alerts) + replay["total_events"]
    return summary


def summarize_soc_alerts(alerts: list[dict], audit_path: Path, cursor: int = 60) -> dict:
    priority_counts = Counter(a["priority"] for a in alerts)
    rl_counts = Counter(a["rl_action"] for a in alerts)
    playbook_counts = Counter(a["playbook"] for a in alerts)

    priority_rank = {"P1-CRITICAL": 0, "P2-HIGH": 1, "P3-MEDIUM": 2, "P4-LOW": 3}
    sorted_alerts = sorted(alerts, key=lambda a: (priority_rank.get(a["priority"], 9), -a["risk_score"]))

    return {
        "simulation_mode": "SIMULATION_ONLY (human approval required for enforcement)",
        "total_events_processed": len(alerts),
        "stream_cursor": cursor,
        "priority_counts": dict(priority_counts),
        "rl_action_counts": dict(rl_counts),
        "playbook_counts": dict(playbook_counts),
        "playbooks": PLAYBOOKS,
        "alerts_preview": sorted_alerts[:35],
        "audit_log": str(audit_path),
    }
