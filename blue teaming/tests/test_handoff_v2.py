"""Regression checks for the Blue v2 operating point and stream."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.handoff_v2 import operating_point, prepare, FIELDS
from src.live_soc import Session
from src.soar import process_alert


class V2Tests(unittest.TestCase):
    def test_tied_scores_respect_budget(self):
        y = np.array([0] * 20 + [1, 1, 1])
        scores = np.array([0.2] * 18 + [0.7, 0.8, 0.7, 0.8, 0.9])
        point = operating_point(y, scores)
        self.assertEqual(point["threshold"], 0.8)
        self.assertEqual(point["validation_fpr"], 0.05)
        self.assertAlmostEqual(point["validation_recall"], 2 / 3)

    def test_unseen_protocol(self):
        frame = pd.DataFrame([{key: 0 for key in FIELDS}])
        frame["proto"] = "unseen"
        self.assertEqual(prepare(frame, ["tcp"]).proto.iloc[0], "other")
        self.assertEqual(frame.proto.iloc[0], "unseen")

    def test_live_threshold(self):
        with tempfile.TemporaryDirectory() as tmp:
            def classify(path, key, score, label):
                return process_alert(key, "network_flow", score, 0, "escalader", label,
                                     "test", path, threshold=0.7)
            session = Session(Path(tmp), {"detection_threshold": 0.7},
                              pd.DataFrame({"p": [0.65, 0.7]}), pd.Series([0, 1]),
                              lambda frame: frame.p, classify)
            session.stream(5)
            self.assertEqual(list(session.alerts), ["LIVE-000002"])
            self.assertEqual(session.alerts["LIVE-000002"]["threshold"], 0.7)
