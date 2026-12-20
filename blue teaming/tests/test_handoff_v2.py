"""Regression checks for the Blue v2 operating point and stream."""
import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.handoff_v2 import FIELDS, load_official_split, operating_point, prepare
from src.live_soc import Session
from src.soar import process_alert


class V2Tests(unittest.TestCase):
    def test_official_test_rows_are_kept_in_order_and_out_of_training(self):
        train = pd.DataFrame([{key: row for key in FIELDS} | {"label": row % 2}
                              for row in range(40)])
        test = pd.DataFrame([{key: row for key in FIELDS} | {"label": row % 2}
                             for row in [107, 104, 105, 106, 107, 104, 105, 106]])
        trace, _ = train_test_split(test, train_size=2, stratify=test.label, random_state=42)
        with tempfile.TemporaryDirectory() as tmp:
            train_path = Path(tmp) / "training.csv"
            test_path = Path(tmp) / "testing.csv"
            train.to_csv(train_path, index=False)
            test.to_csv(test_path, index=False)
            proof = {"hash": hashlib.sha256(test_path.read_bytes()).hexdigest(),
                     "events": trace[["dur"]].to_dict("records")}
            split = load_official_split(train_path, test_path, {"proof": proof})

        self.assertListEqual(split["test"].dur.tolist(), test.dur.tolist())
        self.assertListEqual(split["y_test"].tolist(), test.label.tolist())
        self.assertEqual(len(split["val"]), 6)
        self.assertEqual(set(split["train"].dur) | set(split["val"].dur), set(train.dur))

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
