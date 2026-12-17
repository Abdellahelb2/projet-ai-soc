import unittest

import numpy as np

from src.adversarial import (
    clamp_features,
    confusion_metrics,
    enforce_unsw_constraints,
    evaluate_perturbations,
    evaluate_unsw_adversarial,
    perturb_example,
)
from src.assistant import (
    FEATURE_NAMES,
    Observation,
    ai_recommendation,
    rule_recommendation,
    train_scenario_assistant,
)
from src.dataset import UNSW_FEATURES, UNSW_PATH, load_unsw_split
from src.model_adapter import predict_label, train_unsw_detectors
from src.trace_collector import collect_failed_login_synthetic, collect_http_probe_synthetic


class RedTeamTests(unittest.TestCase):
    def test_failed_login_scenario_is_bounded(self):
        events = collect_failed_login_synthetic(500)
        self.assertEqual(len(events), 100)
        self.assertTrue(all(event["network_action"] == "none" for event in events))

    def test_simulated_http_logs_are_bounded_and_safe(self):
        events = collect_http_probe_synthetic(500, random_state=42)
        self.assertEqual(len(events), 100)
        self.assertTrue(all(event["network_action"] == "none" for event in events))
        self.assertTrue(all(event["event_type"] == "synthetic_http_log" for event in events))
        self.assertTrue(all("status_code" in event and "path" in event for event in events))

    def test_assistant_uses_no_leaky_replay_flag(self):
        self.assertNotIn("replay_trace", FEATURE_NAMES)

    def test_ai_and_rule_agree_on_clear_login_burst(self):
        observation = Observation("RT-A1-FAILED-LOGINS", 0.70, 300.0, 0.85, False)
        ai_id, confidence, _ = ai_recommendation(observation)
        self.assertEqual(ai_id, rule_recommendation(observation))
        self.assertGreaterEqual(confidence, 0.0)
        self.assertLessEqual(confidence, 1.0)

    def test_ml_assistant_trains_on_held_out_split(self):
        result = train_scenario_assistant(random_state=42)
        self.assertGreater(result["ai_metrics"]["f1"], result["rule_metrics"]["f1"])
        self.assertGreater(result["test_count"], 50)

    def test_perturbation_stays_in_domains(self):
        original = {
            "failed_login_rate": 0.02,
            "packet_rate": 10.0,
            "http_error_rate": 0.02,
            "bytes_sent": 99000.0,
        }
        result = perturb_example(original)
        self.assertEqual(result.perturbed, clamp_features(result.perturbed))
        self.assertGreaterEqual(result.perturbed["packet_rate"], 0.0)
        self.assertGreaterEqual(result.perturbed["failed_login_rate"], 0.0)

    def test_bounded_perturbation_can_flip_boundary_case(self):
        examples = [{
            "failed_login_rate": 0.36,
            "packet_rate": 650.0,
            "http_error_rate": 0.42,
            "bytes_sent": 18000.0,
        }]
        result = evaluate_perturbations(examples, [1], predict_label)
        self.assertEqual(result["before"]["recall"], 1.0)
        self.assertEqual(result["after"]["recall"], 0.0)
        self.assertEqual(result["after"]["false_negative_rate"], 1.0)

    def test_unsw_flow_invariants_are_preserved(self):
        row = np.zeros((1, len(UNSW_FEATURES)), dtype=float)
        idx = {name: i for i, name in enumerate(UNSW_FEATURES)}
        row[0, idx["dur"]] = 2.0
        row[0, idx["spkts"]] = 10.2
        row[0, idx["dpkts"]] = 4.7
        row[0, idx["sbytes"]] = 1000.4
        row[0, idx["dbytes"]] = 500.1
        mins = np.zeros(len(UNSW_FEATURES))
        maxs = np.full(len(UNSW_FEATURES), 1e7)

        constrained = enforce_unsw_constraints(row, UNSW_FEATURES, mins, maxs)
        self.assertEqual(constrained[0, idx["spkts"]], 10.0)
        self.assertEqual(constrained[0, idx["dpkts"]], 5.0)
        self.assertAlmostEqual(constrained[0, idx["rate"]], (10.0 + 5.0) / 2.0)
        self.assertEqual(constrained[0, idx["smean"]], 100.0)

    def test_art_unsw_adversarial_and_defense_loop(self):
        if not UNSW_PATH.is_file():
            self.skipTest("UNSW-NB15 dataset not present")
        split = load_unsw_split(UNSW_PATH, sample_size=1000, test_size=0.30, random_state=42)
        detectors = train_unsw_detectors(split["X_train"], split["y_train"], random_state=42)
        res = evaluate_unsw_adversarial(
            detectors["pytorch_mlp"],
            split["X_train"],
            split["y_train"],
            split["X_test"],
            split["y_test"],
            eps=0.45,
        )
        self.assertGreater(res["before"]["accuracy"], 0.80)
        self.assertGreater(res["evasion_rate"], 0.0)
        self.assertGreaterEqual(res["after_defense"]["recall"], res["after"]["recall"])
        self.assertGreater(res["after_defense_clean"]["accuracy"], 0.80)

    def test_metrics_include_false_negatives(self):
        metrics = confusion_metrics([1, 1, 0, 0], [1, 0, 0, 1])
        self.assertEqual(metrics["tp"], 1)
        self.assertEqual(metrics["fn"], 1)
        self.assertEqual(metrics["fp"], 1)
        self.assertEqual(metrics["recall"], 0.5)


if __name__ == "__main__":
    unittest.main()
