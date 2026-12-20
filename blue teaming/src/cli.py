"""CLI entrypoint for the Blue Team AI SOC Simulator & SOAR."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from .data_prep import RED_NETWORK_SCENARIO_ID, load_blue_dataset, load_red_team_scenarios
from .detectors import train_detection_suite
from .rl_triage import train_rl_triage_agent
from .soc_simulator import replay_red_network_trace, run_soc_simulation

BLUE_ROOT = Path(__file__).resolve().parent.parent
OUTPUT = BLUE_ROOT / "output"


def _train_blue_models(dataset: dict):
    suite, detection_report = train_detection_suite(
        dataset["X_train"],
        dataset["y_train"],
        dataset["X_val"],
        dataset["y_val"],
        dataset["X_test"],
        dataset["y_test"],
        cats_train=dataset["cats_train"],
        cats_test=dataset["cats_test"],
        feature_names=dataset["feature_names"],
        random_state=42,
    )

    q_table, rl_summary = train_rl_triage_agent(episodes=3000, eval_episodes=600, random_state=42)
    return suite, detection_report, q_table, rl_summary


def run_demo() -> dict:
    from .defense import evaluate_e5_defense

    OUTPUT.mkdir(parents=True, exist_ok=True)
    audit_path = OUTPUT / "soar_audit.jsonl"

    red_scenarios = load_red_team_scenarios()
    dataset = load_blue_dataset(red_scenario=red_scenarios.get(RED_NETWORK_SCENARIO_ID))
    suite, detection_report, q_table, rl_summary = _train_blue_models(dataset)

    soc_summary = run_soc_simulation(
        dataset=dataset,
        suite=suite,
        q_table=q_table,
        red_scenarios=red_scenarios,
        audit_path=audit_path,
        flow_limit=60,
    )

    defense_report = evaluate_e5_defense(dataset, suite, eps=0.45, random_state=42)

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "safety": "SOC Simulator & SOAR run in SIMULATION_ONLY mode; human approval required.",
        "dataset_profile": dataset["profile"],
        "red_scenarios_ingested": list(red_scenarios.keys()),
        "detection": detection_report,
        "rl_triage": rl_summary,
        "soc_simulation": soc_summary,
        "e5_defense": defense_report,
    }

    report_path = OUTPUT / "blue_team_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def run_red_replay() -> dict:
    red_scenario = load_red_team_scenarios().get(RED_NETWORK_SCENARIO_ID)
    if red_scenario is None:
        raise FileNotFoundError(f"Missing Red scenario artifact: {RED_NETWORK_SCENARIO_ID}.json")
    dataset = load_blue_dataset(red_scenario=red_scenario)
    suite, _, q_table, _ = _train_blue_models(dataset)

    now = datetime.now(timezone.utc)
    run_dir = OUTPUT / "red_replay" / now.strftime("%Y%m%dT%H%M%S%fZ")
    run_dir.mkdir(parents=True)
    audit_path = run_dir / "soar_audit.jsonl"
    audit_path.touch()
    replay, _ = replay_red_network_trace(dataset["red_trace"], suite, q_table, audit_path)
    report_path = run_dir / "red_trace_report.json"
    report = {
        "generated_at": now.isoformat(),
        "dataset_profile": dataset["profile"],
        **replay,
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return {"status": "ok", "report": str(report_path), "audit_log": str(audit_path), **replay["metrics"]}


def main() -> None:
    parser = argparse.ArgumentParser(description="Blue Team AI SOC Simulator & SOAR")
    parser.add_argument("command", choices=["demo", "red-replay", "handoff", "handoff-v2"], nargs="?", default="handoff")
    parser.add_argument("--dataset", type=Path, help="UNSW-NB15 testing CSV for handoff or handoff-v2")
    parser.add_argument("--train-dataset", type=Path, help="Official UNSW-NB15 training CSV for handoff-v2")
    args = parser.parse_args()
    if args.command == "handoff-v2":
        from .data_prep import DEFAULT_UNSW_PATH, DEFAULT_UNSW_TRAIN_PATH
        from .handoff_v2 import run_v2
        print(run_v2(args.dataset or DEFAULT_UNSW_PATH, OUTPUT / "handoff",
                     train_path=args.train_dataset or DEFAULT_UNSW_TRAIN_PATH))
        return
    if args.train_dataset is not None:
        parser.error("--train-dataset is available only with handoff-v2")
    if args.command == "handoff":
        from .data_prep import DEFAULT_UNSW_PATH
        from .handoff import run_handoff

        print(run_handoff(args.dataset or DEFAULT_UNSW_PATH, OUTPUT / "handoff"))
        return
    if args.dataset is not None:
        parser.error("--dataset is available only with handoff")
    if args.command == "red-replay":
        print(json.dumps(run_red_replay(), indent=2))
        return

    run_demo()
    print(json.dumps({
        "status": "ok",
        "report": str(OUTPUT / "blue_team_report.json"),
        "audit_log": str(OUTPUT / "soar_audit.jsonl"),
        "dashboard": "py -m src.dashboard",
    }, indent=2))


if __name__ == "__main__":
    main()
