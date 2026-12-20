"""Module D (D1-D5): SOAR prioritization, playbooks, analyst decisions, and audit log."""

import json
from datetime import datetime, timezone
from pathlib import Path

DETECTION_THRESHOLD = 0.5

PLAYBOOKS = {
    "PB-01-BRUTE-FORCE": {
        "name": "Enquete sur connexions suspectes",
        "trigger": "Failed-login bursts / authentication anomalies (RT-A1-FAILED-LOGINS)",
        "simulated_steps": [
            "Correlate failed login bursts across source window",
            "Open simulated SOC ticket",
            "Propose simulated temporary account/IP rate-limit",
            "Request human analyst validation before enforcement",
        ],
    },
    "PB-02-DOS-MITIGATION": {
        "name": "Mitigation DoS / Fuzzing",
        "trigger": "Predicted DoS or Fuzzers traffic spike",
        "simulated_steps": [
            "Inspect packet rate & inter-packet arrival burst",
            "Propose simulated SYN-cookie / rate-shaping policy",
            "Open simulated Tier-2 incident ticket",
        ],
    },
    "PB-03-EXPLOIT-CONTAINMENT": {
        "name": "Confinement Exploit / Malware",
        "trigger": "Predicted Exploits, Backdoor, Shellcode, or Worms",
        "simulated_steps": [
            "Snapshot host & flow telemetry for forensics",
            "Propose simulated micro-segmentation quarantine",
            "Escalate immediately to Tier-2 / IR lead for approval",
        ],
    },
    "PB-04-RECON-TRIAGE": {
        "name": "Triage Reconnaissance & Anomalies",
        "trigger": "Reconnaissance, Analysis, Generic, or general anomaly alerts",
        "simulated_steps": [
            "Enrich flow with IsolationForest anomaly score and XAI drivers",
            "Open simulated SOC watch ticket",
            "Monitor source IP across sliding 100-flow window",
        ],
    },
    "PB-05-HTTP-ERROR-TRIAGE": {
        "name": "Triage des erreurs HTTP",
        "trigger": "Burst of 401, 403, or 404 responses in HTTP replay",
        "simulated_steps": [
            "Correlate HTTP response codes by source and target",
            "Review requested paths and timestamps in the archived logs",
            "Open a simulated web telemetry investigation ticket",
        ],
    },
}


def compute_priority(
    attack_prob: float,
    anomaly_score: float,
    event_type: str = "network_flow",
    predicted_family: str = "Normal",
) -> tuple[str, float, str]:
    """Assign documented priority level (D2) from model probability, anomaly score, and family."""
    base_risk = 0.70 * float(attack_prob) + 0.30 * float(anomaly_score)
    if event_type == "failed_login_burst":
        base_risk = max(base_risk, 0.74)
    if predicted_family in ("Exploits", "Backdoor", "Shellcode", "Worms", "DoS") and attack_prob >= 0.5:
        base_risk = max(base_risk, 0.68)
    risk_score = round(min(max(base_risk, 0.0), 1.0), 4)

    if risk_score >= 0.80:
        priority = "P1-CRITICAL"
    elif risk_score >= 0.60:
        priority = "P2-HIGH"
    elif risk_score >= 0.35:
        priority = "P3-MEDIUM"
    else:
        priority = "P4-LOW"

    justification = (
        f"Combined risk={risk_score:.2f} (prob={attack_prob:.2f}, "
        f"anomaly={anomaly_score:.2f}, family={predicted_family})"
    )
    return priority, risk_score, justification


def select_playbook(
    event_type: str,
    priority: str,
    rl_action: str,
    predicted_family: str = "Normal",
) -> tuple[str, str]:
    """Select specialized SOAR playbook (D3) and simulated response action (D4)."""
    if event_type == "failed_login_burst":
        playbook_id = "PB-01-BRUTE-FORCE"
    elif event_type == "http_error_burst":
        playbook_id = "PB-05-HTTP-ERROR-TRIAGE"
    elif predicted_family in ("DoS", "Fuzzers"):
        playbook_id = "PB-02-DOS-MITIGATION"
    elif predicted_family in ("Exploits", "Backdoor", "Shellcode", "Worms"):
        playbook_id = "PB-03-EXPLOIT-CONTAINMENT"
    else:
        playbook_id = "PB-04-RECON-TRIAGE"

    if rl_action == "ignorer" and priority in ("P3-MEDIUM", "P4-LOW"):
        simulated_action = "log_and_close_simulated"
    elif rl_action == "escalader" or priority == "P1-CRITICAL":
        simulated_action = (
            "open_ticket + propose_simulated_containment + escalate_tier2 (awaiting human approval)"
        )
    else:
        simulated_action = "open_ticket + request_analyst_triage (simulated)"
    return playbook_id, simulated_action


def append_soar_audit(audit_path: Path, entry: dict) -> None:
    """Append a timestamped SOAR audit record (D5)."""
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    with audit_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, sort_keys=True) + "\n")


def process_alert(
    event_id: str,
    event_type: str,
    attack_prob: float,
    anomaly_score: float,
    rl_action: str,
    true_label: int | None,
    category: str,
    audit_path: Path,
    predicted_family: str = "Normal",
    top_reasons: list[str] | None = None,
    threshold: float = DETECTION_THRESHOLD,
) -> dict:
    """Run D1-D5 pipeline on one alert in simulation-only mode."""
    priority, risk_score, justification = compute_priority(
        attack_prob, anomaly_score, event_type, predicted_family
    )
    playbook_id, simulated_action = select_playbook(event_type, priority, rl_action, predicted_family)
    human_decision = (
        "pending_human_validation"
        if priority in ("P1-CRITICAL", "P2-HIGH") or rl_action == "escalader"
        else "simulated_auto_triage"
    )

    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event_id": event_id,
        "event_type": event_type,
        "category": category,
        "predicted_family": predicted_family,
        "top_reasons": top_reasons or [],
        "prediction": int(attack_prob >= threshold),
        "threshold": threshold,
        "attack_probability": round(float(attack_prob), 4),
        "anomaly_score": round(float(anomaly_score), 4),
        "priority": priority,
        "risk_score": risk_score,
        "rl_action": rl_action,
        "playbook": playbook_id,
        "justification": justification,
        "human_decision": human_decision,
        "simulated_result": simulated_action,
        "true_label": true_label,
    }
    append_soar_audit(audit_path, record)
    return record


def record_analyst_decision(
    event_id: str,
    decision: str,
    audit_path: Path,
) -> dict:
    """Record an interactive human analyst decision (approve_containment / false_positive)."""
    status_map = {
        "approve": "approved_simulated_containment",
        "reject": "marked_false_positive",
    }
    human_status = status_map.get(decision, "reviewed_by_analyst")
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event_id": event_id,
        "event_type": "analyst_action",
        "priority": "ANALYST-REVIEW",
        "playbook": "HUMAN-IN-THE-LOOP",
        "human_decision": human_status,
        "simulated_result": f"Analyst selected '{human_status}' for {event_id} (simulation-only)",
    }
    append_soar_audit(audit_path, entry)
    return entry
