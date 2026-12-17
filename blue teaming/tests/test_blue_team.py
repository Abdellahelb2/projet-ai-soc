import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pandas as pd

from src.dashboard import render_dashboard
from src.data_prep import DEFAULT_UNSW_PATH, RED_NETWORK_SCENARIO_ID, load_blue_dataset, load_red_team_scenarios
from src.defense import check_flow_invariants, evaluate_e5_defense
from src.detectors import train_detection_suite
from src.rl_triage import recommend_rl_action, train_rl_triage_agent
from src.soar import compute_priority, process_alert, record_analyst_decision, select_playbook
from src.soc_simulator import replay_red_network_trace, run_soc_simulation


class BlueTeamTests(unittest.TestCase):
    def test_red_network_replay_holds_out_flows_and_audits_only_detections(self):
        scenario = load_red_team_scenarios().get(RED_NETWORK_SCENARIO_ID)
        if not DEFAULT_UNSW_PATH.is_file() or scenario is None:
            self.skipTest("Red network replay fixtures not present")

        dataset = load_blue_dataset(sample_size=1500, red_scenario=scenario)
        trace = dataset["red_trace"]
        self.assertGreater(dataset["profile"]["red_trace_exclusion"]["matching_rows_excluded"], 0)
        red_keys = pd.MultiIndex.from_frame(trace["X_test_raw"])
        for split in ("train", "val", "test"):
            split_keys = pd.MultiIndex.from_frame(dataset[f"X_{split}_raw"])
            self.assertFalse(split_keys.isin(red_keys).any())

        labels = trace["y_test"]
        self.assertEqual(labels.tolist(), [event["label"] for event in scenario["proof"]["events"]])
        probs = np.where(labels == 1, 0.75, 0.25)
        missed_index = int(np.flatnonzero(labels == 1)[0])
        false_alert_index = int(np.flatnonzero(labels == 0)[0])
        probs[missed_index] = 0.49
        probs[false_alert_index] = 0.50
        suite = Mock()
        suite.predict_ensemble_proba.return_value = probs
        suite.anomaly_score.return_value = np.full(len(labels), 0.80)
        suite.predict_attack_family.return_value = ["Normal"] * len(labels)
        suite.explain_flow.return_value = []

        with tempfile.TemporaryDirectory() as tmp:
            audit_path = Path(tmp) / "audit.jsonl"
            replay, alerts = replay_red_network_trace(trace, suite, np.zeros((18, 3)), audit_path)
            audited = [json.loads(line)["event_id"] for line in audit_path.read_text().splitlines()]
            soc = run_soc_simulation(dataset, suite, np.zeros((18, 3)), {}, audit_path, flow_limit=0)

        self.assertEqual(replay["metrics"]["fn"], 1)
        self.assertEqual(replay["metrics"]["fp"], 1)
        self.assertEqual(replay["events"][missed_index]["outcome"], "missed_attack")
        self.assertEqual(replay["events"][false_alert_index]["outcome"], "false_alert")
        self.assertEqual(audited, [event["event_id"] for event in replay["events"] if event["prediction"]])
        self.assertEqual(audited, [alert["event_id"] for alert in alerts])
        self.assertEqual(soc["red_trace_replay"], replay)
        self.assertEqual(soc["total_events_processed"], len(labels))
        self.assertIn("1 attacks missed", render_dashboard({"soc_simulation": soc}, []))

    def test_rl_triage_beats_baseline(self):
        q_table, summary = train_rl_triage_agent(episodes=3000, eval_episodes=400, random_state=42)
        self.assertGreater(summary["rl_avg_reward"], summary["baseline_avg_reward"])
        action = recommend_rl_action(q_table, severity=0.92, confidence=0.90, high_cost_asset=True)
        self.assertIn(action, ("ignorer", "analyser", "escalader"))

    def test_soar_four_playbooks_and_analyst_decisions(self):
        prio, _, _ = compute_priority(0.90, 0.85, "failed_login_burst", "BruteForce")
        self.assertEqual(prio, "P1-CRITICAL")

        self.assertEqual(select_playbook("failed_login_burst", prio, "escalader")[0], "PB-01-BRUTE-FORCE")
        self.assertEqual(select_playbook("network_flow", prio, "escalader", "DoS")[0], "PB-02-DOS-MITIGATION")
        self.assertEqual(select_playbook("network_flow", prio, "escalader", "Exploits")[0], "PB-03-EXPLOIT-CONTAINMENT")
        self.assertEqual(select_playbook("network_flow", "P3-MEDIUM", "analyser", "Reconnaissance")[0], "PB-04-RECON-TRIAGE")

        with tempfile.TemporaryDirectory() as tmp:
            audit = Path(tmp) / "soar_audit.jsonl"
            rec = process_alert("EVT-1", "network_flow", 0.88, 0.72, "escalader", 1, "Exploits", audit, "Exploits", ["sttl (+0.5)"])
            self.assertEqual(rec["playbook"], "PB-03-EXPLOIT-CONTAINMENT")
            decision = record_analyst_decision("EVT-1", "approve", audit)
            self.assertEqual(decision["human_decision"], "approved_simulated_containment")
            self.assertEqual(len(audit.read_text(encoding="utf-8").splitlines()), 2)

    def test_end_to_end_multiclass_xai_and_robustness_curve(self):
        if not DEFAULT_UNSW_PATH.is_file():
            self.skipTest("UNSW-NB15 dataset not present")
        dataset = load_blue_dataset(DEFAULT_UNSW_PATH, sample_size=1500, random_state=42)
        suite, det_report = train_detection_suite(
            dataset["X_train"], dataset["y_train"],
            dataset["X_val"], dataset["y_val"],
            dataset["X_test"], dataset["y_test"],
            cats_train=dataset["cats_train"],
            cats_test=dataset["cats_test"],
            feature_names=dataset["feature_names"],
            random_state=42,
        )
        self.assertGreater(det_report["supervised"]["RandomForest"]["f1"], 0.80)
        self.assertGreater(det_report["multiclass_attack_family"]["accuracy"], 0.60)
        reasons = suite.explain_flow(dataset["X_test"][0], top_k=3)
        self.assertEqual(len(reasons), 3)

        inv = check_flow_invariants(dataset["X_test_raw"].iloc[:50])
        self.assertEqual(inv["checked_flows"], 50)

        e5 = evaluate_e5_defense(dataset, suite, eps=0.45, eps_curve=(0.25, 0.70), random_state=42)
        self.assertEqual(len(e5["robustness_curve"]), 2)
        self.assertGreaterEqual(e5["after_e5_adversarial"]["recall"], e5["under_attack"]["recall"])
        self.assertGreater(e5["after_e5_clean"]["accuracy"], 0.80)

        q_table, rl_sum = train_rl_triage_agent(episodes=1000, eval_episodes=200, random_state=42)
        with tempfile.TemporaryDirectory() as tmp:
            soc = run_soc_simulation(dataset, suite, q_table, load_red_team_scenarios(), Path(tmp) / "audit.jsonl", flow_limit=20)
            self.assertGreaterEqual(soc["total_events_processed"], 20)
            html = render_dashboard({"dataset_profile": dataset["profile"], "detection": det_report, "rl_triage": rl_sum, "soc_simulation": soc, "e5_defense": e5}, [])
            self.assertIn("<svg", html)


if __name__ == "__main__":
    unittest.main()
