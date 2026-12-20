import tempfile
import unittest
from pathlib import Path
import pandas as pd
from src.live_soc import Session
from src.soar import process_alert


class LiveSessionTests(unittest.TestCase):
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
