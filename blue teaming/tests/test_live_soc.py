import tempfile
import unittest
from pathlib import Path
import pandas as pd
from src.live_soc import ModelComparison, Session
from src.soar import process_alert


class LiveSessionTests(unittest.TestCase):
    def test_comparison_recovers_and_keeps_model_decisions_separate(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            frame = pd.DataFrame({"e5": [0.9, 0.1, 0.9], "random_forest": [0.2, 0.9, 0.9]})
            labels = pd.Series([0, 1, 1])

            def make_session(model, threshold):
                def classify(path, key, score, label):
                    return process_alert(key, "network_flow", score, 0, "escalader",
                                         label, "test", path, threshold=threshold)

                return Session(directory, {}, frame, labels, lambda batch: batch[model], classify,
                               model=model, threshold=threshold)

            e5 = make_session("e5", 0.7)
            e5.stream(1)
            forest = make_session("random_forest", 0.8)
            comparison = ModelComparison({"e5": e5, "random_forest": forest})
            self.assertEqual(len(forest.flows), 1)
            comparison.stream(5)
            pairs = comparison.state("random_forest")["comparison"]
            self.assertEqual([pair["event_id"] for pair in pairs], [f"LIVE-{n:06d}" for n in (1, 2, 3)])
            self.assertEqual([(p["e5_alert"], p["random_forest_alert"]) for p in pairs],
                             [(True, False), (False, True), (True, True)])
            forest.decide("LIVE-000003", "approve")
            self.assertEqual(e5.alerts["LIVE-000003"]["human_decision"], "pending_human_validation")
            restored = make_session("random_forest", 0.8)
            self.assertEqual(restored.alerts["LIVE-000003"]["human_decision"], "approved_simulated_containment")

    def test_replay_and_review(self):
        with tempfile.TemporaryDirectory() as tmp:
            def classify(path, key, prob, label):
                return process_alert(key, "network_flow", prob, 0, "escalader", label, "test", path)

            def restore():
                return Session(Path(tmp), {}, pd.DataFrame({"x": [0.1, 0.95, 0.8]}),
                               pd.Series([0, 1, 0]), lambda batch: batch.x, classify)

            session = restore()
            session.stream(5)
            self.assertEqual(len(session.alerts), 2)
            session.decide("LIVE-000002", "approve")
            session.decide("LIVE-000003", "reject")
            restored = restore()
            self.assertEqual(restored.state()["streamed"], 3)
            self.assertEqual(restored.alerts["LIVE-000002"]["human_decision"], "approved_simulated_containment")
            self.assertEqual(restored.alerts["LIVE-000003"]["human_decision"], "marked_false_positive")
            with self.assertRaises(ValueError):
                restored.decide("LIVE-000002", "reject")
            with self.assertRaises(ValueError):
                restored.stream(5)
