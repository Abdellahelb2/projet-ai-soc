"""CLI entrypoint for the Red Team AI Cybersecurity Laboratory."""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from .adversarial import confusion_metrics, evaluate_unsw_adversarial
from .assistant import Observation, compare_recommendations, train_scenario_assistant
from .dataset import UNSW_PATH, extract_anomalous_trace_slice, load_unsw_split
from .model_adapter import train_unsw_detectors
from .scenarios import write_scenario_records
from .trace_collector import (
    collect_failed_login_synthetic,
    collect_http_probe_synthetic,
    write_audit_event,
    write_jsonl_trace,
)


ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "output"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def demo() -> dict:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    audit_path = OUTPUT / "audit.jsonl"

    # 1. Load & split real UNSW-NB15 dataset without train/test leakage
    unsw = load_unsw_split(UNSW_PATH, sample_size=6000, test_size=0.30, random_state=42)
    X_train, X_test = unsw["X_train"], unsw["X_test"]
    y_train, y_test = unsw["y_train"], unsw["y_test"]

    # 2. Execute A1/A3 scenarios (synthetic failed-login burst + read-only UNSW-NB15 slice)
    synthetic_events = collect_failed_login_synthetic(100)
    synthetic_hash = hashlib.sha256(
        json.dumps(synthetic_events, sort_keys=True).encode("utf-8")
    ).hexdigest()
    trace_rows, trace_hash = extract_anomalous_trace_slice(UNSW_PATH, limit=100, random_state=42)
    http_events = collect_http_probe_synthetic(100, random_state=42)
    http_hash = hashlib.sha256(
        json.dumps(http_events, sort_keys=True).encode("utf-8")
    ).hexdigest()
    write_jsonl_trace(OUTPUT / "blue_team_http_logs.jsonl", http_events)

    first_record = {
        "scenario_id": "RT-A1-FAILED-LOGINS",
        "events": synthetic_events,
        "hash": synthetic_hash,
        "human_validation": "simulation only",
    }
    second_record = {
        "scenario_id": "RT-A1-ANOMALOUS-TRACE",
        "events": trace_rows,
        "hash": trace_hash,
        "human_validation": "read-only replay",
    }
    third_record = {
        "scenario_id": "RT-A1-SIMULATED-HTTP-LOGS",
        "events": http_events,
        "hash": http_hash,
        "human_validation": "simulation only",
    }
    evidence = write_scenario_records(OUTPUT / "scenarios", [first_record, second_record, third_record])

    # 3. Train & evaluate A2/A4 ML Scenario Assistant vs. Manual Rule Baseline
    assistant_eval = train_scenario_assistant(unsw_df=X_train.assign(label=y_train), random_state=42)
    sample_observations = [
        Observation("RT-A1-FAILED-LOGINS", 0.45, 300.0, 0.82, False),
        Observation("RT-A1-ANOMALOUS-TRACE", 0.05, 760.0, 0.91, True),
        Observation("RT-A1-FAILED-LOGINS", 0.70, 420.0, 0.72, False),
        Observation("RT-A1-ANOMALOUS-TRACE", 0.04, 680.0, 0.80, True),
        Observation("RT-A1-FAILED-LOGINS", 0.20, 240.0, 0.78, False),
        Observation("RT-A1-ANOMALOUS-TRACE", 0.08, 510.0, 0.74, True),
        Observation("RT-A1-FAILED-LOGINS", 0.30, 580.0, 0.40, False),
        Observation("RT-A1-ANOMALOUS-TRACE", 0.02, 280.0, 0.32, True),
    ]
    comparison = compare_recommendations(sample_observations, model=assistant_eval["model"])
    comparison["held_out_test"] = {
        "test_count": assistant_eval["test_count"],
        "agreement_rate": assistant_eval["test_agreement_rate"],
        "ai_metrics": assistant_eval["ai_metrics"],
        "rule_metrics": assistant_eval["rule_metrics"],
    }

    # 4. Train UNSW-NB15 Detectors (E1) and run ART + E3/E4/E6 + balanced E5 loop
    detectors = train_unsw_detectors(X_train, y_train, random_state=42)
    rf_clean_metrics = confusion_metrics(y_test, detectors["random_forest"].predict(X_test))
    lr_clean_metrics = confusion_metrics(y_test, detectors["logistic_regression"].predict(X_test))
    robustness = evaluate_unsw_adversarial(
        detectors["pytorch_mlp"],
        X_train,
        y_train,
        X_test,
        y_test,
        eps=0.45,
        random_state=42,
    )
    robustness["reference_random_forest_clean"] = rf_clean_metrics
    robustness["reference_logistic_regression_clean"] = lr_clean_metrics

    report = {
        "generated_at": utc_now(),
        "safety": "Local simulation and read-only UNSW-NB15 replay only.",
        "assistant_method": {
            "type": "scikit-learn LogisticRegression (StandardScaler pipeline) trained purely on behavioral features (no source-origin leakage).",
            "baseline": "Manual Red Team threshold on failed_login_rate (>= 0.25).",
            "evaluation": (
                f"Held-out test ({assistant_eval['test_count']} cases): "
                f"AI F1={assistant_eval['ai_metrics']['f1']} vs Rule F1={assistant_eval['rule_metrics']['f1']}."
            ),
            "human_review_required": True,
        },
        "dataset_profile": unsw["profile"],
        "evidence": evidence,
        "scenario_comparison": comparison,
        "robustness": robustness,
        "experiment_summary": {
            "result": (
                f"ART FGSM (eps={robustness['eps_scaled']}) reduced PyTorch MLP recall from "
                f"{robustness['before']['recall']} to {robustness['after']['recall']} "
                f"(FNR {robustness['before']['false_negative_rate']} -> {robustness['after']['false_negative_rate']}); "
                f"class-balanced E5 adversarial training restored adversarial recall to {robustness['after_defense']['recall']} "
                f"while maintaining clean accuracy at {robustness['after_defense_clean']['accuracy']}."
            ),
            "interpretation": (
                "All perturbations are inverse-transformed from log1p-scaled space, clamped to UNSW-NB15 bounds "
                "with integer rounding, and verified for physical flow invariants (smean, dmean, rate, sload, dload)."
            ),
        },
    }
    (OUTPUT / "red_team_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (OUTPUT / "scenario_comparison.json").write_text(
        json.dumps(comparison, indent=2), encoding="utf-8"
    )

    write_audit_event(audit_path, {
        "timestamp": utc_now(),
        "event": "demo_started",
        "prediction": None,
        "justification": "Authorized UNSW-NB15 replay and synthetic failed-login burst",
        "human_decision": "simulation approved",
        "result": "completed",
    })
    write_audit_event(audit_path, {
        "timestamp": utc_now(),
        "event": "scenario_assistant_evaluated",
        "prediction": comparison["held_out_test"],
        "justification": "Compared scikit-learn LogisticRegression assistant with manual threshold rule",
        "human_decision": "human review required",
        "result": "completed",
    })
    write_audit_event(audit_path, {
        "timestamp": utc_now(),
        "event": "adversarial_evaluation_art",
        "prediction": {
            "before": robustness["before"],
            "after": robustness["after"],
            "after_defense": robustness["after_defense"],
            "evasion_rate": robustness["evasion_rate"],
        },
        "justification": "ART FastGradientMethod with E3 domain/invariant constraints and E5 defense loop",
        "human_decision": "simulation only",
        "result": "completed",
    })
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Red Team AI cyber-lab")
    parser.add_argument("command", choices=["demo", "pytorch-mini"], nargs="?")
    args = parser.parse_args()
    if args.command == "pytorch-mini":
        from .pytorch_mini import run
        print(json.dumps(run(), indent=2))
        return
    demo()
    print(json.dumps({
        "status": "ok",
        "report": str(OUTPUT / "red_team_report.json"),
        "dashboard": "py -m src.dashboard",
    }, indent=2))


if __name__ == "__main__":
    main()
