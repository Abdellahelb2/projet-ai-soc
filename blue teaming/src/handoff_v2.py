"""Blue v2 training and evaluation on the official UNSW-NB15 partitions."""
from datetime import datetime, timezone
import hashlib
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from tensorflow import keras

from .data_prep import DEFAULT_UNSW_TRAIN_PATH, NUMERIC_FEATURES, CATEGORICAL_FEATURES, _restore_red_network_trace
from .detectors import evaluate_predictions
from .handoff import (HANDOFF, LOGIN_ID, HTTP_ID, RED_NETWORK_SCENARIO_ID, _read_proof,
                      _replay_logs, _replay_network, _replay_summary_csv)
from .handoff_model import TTL_FEATURES, train_handoff_mlp
from .handoff_report import write_summary
from .rl_triage import train_rl_triage_agent

FIELDS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
BUDGET = 0.05
OFFICIAL_SPLIT = "unsw-nb15-official"
RANDOM_FOREST_FILE = "random_forest.joblib"


def load_split(path, scenario):
    """Reproduce the testing-set-only split used by archived Blue v2 reports."""
    raw = pd.read_csv(path)
    trace = _restore_red_network_trace(raw, path, scenario)
    columns = list(FIELDS)
    clean = raw[columns + ["label"]].replace([np.inf, -np.inf], np.nan).dropna()
    # Reserve replay vectors even when labels disagree.
    clean = clean.drop_duplicates(subset=columns)
    reserved = pd.MultiIndex.from_frame(clean[columns]).isin(pd.MultiIndex.from_frame(trace[columns]))
    pool = clean.loc[~reserved]
    dev, test = train_test_split(pool, test_size=0.30, stratify=pool.label, random_state=42)
    train, val = train_test_split(dev, test_size=0.15, stratify=dev.label, random_state=42)
    split = {"trace": trace, "profile": {
        "source_sha256": scenario["proof"]["hash"], "random_state": 42,
        "deduplicated": len(clean), "excluded_replay": int(reserved.sum()),
    }}
    for name, frame in (("train", train), ("val", val), ("test", test)):
        split[name] = frame[columns].reset_index(drop=True)
        split["y_" + name] = frame.label.astype(int).reset_index(drop=True)
        split["profile"]["validation_count" if name == "val" else name + "_count"] = len(frame)
    return split


def read_official_partition(path):
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
        file.seek(0)
        frame = pd.read_csv(file)
    columns = list(FIELDS) + ["label"]
    missing = set(columns).difference(frame.columns)
    if missing:
        raise ValueError(f"Missing UNSW-NB15 columns in {path}: {', '.join(sorted(missing))}")
    if frame[columns].isna().any().any() or not np.isfinite(frame[list(NUMERIC_FEATURES)]).all().all():
        raise ValueError(f"Missing or non-finite UNSW-NB15 values in {path}")
    if set(frame.label.unique()) != {0, 1}:
        raise ValueError(f"Expected both binary UNSW-NB15 labels in {path}")
    return frame, {"file": path.name, "sha256": digest, "rows": len(frame)}


def load_official_split(train_path, test_path, scenario):
    training, train_source = read_official_partition(train_path)
    test, test_source = read_official_partition(test_path)
    if train_source["sha256"] == test_source["sha256"]:
        raise ValueError("Provide separate official training and testing CSVs")
    trace = _restore_red_network_trace(test, test_path, scenario)
    train, val = train_test_split(training, test_size=0.15, stratify=training.label, random_state=42)
    split = {"trace": trace, "profile": {
        "protocol": OFFICIAL_SPLIT, "train_source": train_source, "test_source": test_source,
        "random_state": 42, "validation_fraction": 0.15,
        "train_count": len(train), "validation_count": len(val), "test_count": len(test),
    }}
    for name, frame in (("train", train), ("val", val), ("test", test)):
        split[name] = frame[list(FIELDS)].reset_index(drop=True)
        split["y_" + name] = frame.label.astype(int).reset_index(drop=True)
    return split


def operating_point(labels, scores):
    fpr, recall, thresholds = roc_curve(labels, scores, drop_intermediate=False)
    feasible = np.flatnonzero(fpr <= BUDGET)
    i = feasible[np.argmax(recall[feasible])]
    threshold = thresholds[i] if i else np.nextafter(float(np.max(scores)), np.inf)
    return dict(threshold=float(threshold), validation_fpr=float(fpr[i]), validation_recall=float(recall[i]))


def prepare(frame, protocols):
    frame = frame.loc[:, list(FIELDS)].copy()
    frame["proto"] = frame.proto.where(frame.proto.isin(protocols), "other")
    return frame


class DetectorV2:
    def __init__(self, model, encoder, protocols, threshold):
        self.model, self.encoder = model, encoder
        self.protocols, self.threshold = protocols, threshold

    @classmethod
    def load(cls, directory):
        model = keras.models.load_model(directory / "e5_detector.keras", compile=False)
        return cls(model, **joblib.load(directory / "preprocessing.joblib"))

    def transform(self, frame):
        values = self.encoder.transform(prepare(frame, self.protocols)).astype(np.float32)
        if not np.isfinite(values).all():
            raise ValueError("Non-finite inputs")
        return values

    def predict_proba(self, frame):
        return self.model(self.transform(frame), training=False).numpy().ravel()

    def predict(self, frame):
        return (self.predict_proba(frame) >= self.threshold).astype(int)


def run_v2(csv_path, output, *, train_path=DEFAULT_UNSW_TRAIN_PATH):
    login, network, http = [_read_proof(HANDOFF, key) for key in (LOGIN_ID, RED_NETWORK_SCENARIO_ID, HTTP_ID)]
    events = [json.loads(line) for line in (HANDOFF / "blue_team_http_logs.jsonl").read_text().splitlines()]
    if events != http["proof"]["events"]:
        raise ValueError("HTTP replay does not match the evidence")
    reference = json.loads((HANDOFF / "training_v2.json").read_text(encoding="utf8"))
    split = load_official_split(train_path, csv_path, network)
    protocols = split["train"].proto.value_counts().head(8).index.tolist()
    encoder = ColumnTransformer([
        ("numeric", StandardScaler(), list(NUMERIC_FEATURES)),
        ("categories", OneHotEncoder(handle_unknown="ignore", sparse_output=False), list(CATEGORICAL_FEATURES)),
    ], verbose_feature_names_out=False)
    encoder.fit(prepare(split["train"], protocols))
    features = encoder.get_feature_names_out().tolist()
    train, val, test = [encoder.transform(prepare(split[k], protocols)).astype(np.float32)
                        for k in ("train", "val", "test")]
    y, vy, ty = (split[k] for k in ("y_train", "y_val", "y_test"))
    now = datetime.now(timezone.utc)
    output = output / now.strftime("%Y%m%dT%H%M%S%fZ")
    output.mkdir(parents=True)
    metrics, points = {}, {}

    def measure(name, predict):
        points[name] = operating_point(vy, predict(val))
        scores = predict(test)
        metrics[name] = evaluate_predictions(ty, scores >= points[name]["threshold"], scores)
        print(name, points[name], metrics[name]["recall"], flush=True)

    weights = dict(enumerate(compute_class_weight("balanced", classes=np.array([0, 1]), y=y)))
    for name in ("e5_detector", "blue_mlp"):
        model = train_handoff_mlp(train, y, val, vy, defended=name == "e5_detector",
                                  features=features, class_weight=weights)
        measure(name, lambda x: model(x, training=False).numpy().ravel())
        model.save(output / (name + ".keras"))
    threshold = points["e5_detector"]["threshold"]
    joblib.dump(dict(encoder=encoder, protocols=protocols, threshold=threshold), output / "preprocessing.joblib")
    lr = LogisticRegression(class_weight="balanced", max_iter=2000, random_state=42).fit(train, y)
    measure("logistic_regression", lambda x: lr.predict_proba(x)[:, 1])
    for name in ("all_features", "without_ttl"):
        keep = [i for i, f in enumerate(features) if name == "all_features" or f not in TTL_FEATURES]
        rf = RandomForestClassifier(n_estimators=150, class_weight="balanced", random_state=42, n_jobs=2)
        rf.fit(train[:, keep], y)
        measure(name, lambda x: rf.predict_proba(x[:, keep])[:, 1])
        if name == "all_features":
            joblib.dump(rf, output / RANDOM_FOREST_FILE, compress=3)
    iso = IsolationForest(random_state=42).fit(train[y.to_numpy() == 0])
    metrics["isolation_forest_triage"] = evaluate_predictions(ty, iso.predict(test) == -1, -iso.decision_function(test))
    q, triage = train_rl_triage_agent(episodes=3000, eval_episodes=600, random_state=42)
    audit = output / "soar_audit.jsonl"
    audit.touch()
    detector = DetectorV2.load(output)
    scenarios = [
        _replay_logs(login["proof"]["events"], LOGIN_ID, q, audit),
        _replay_network(split["trace"], detector, q, audit, features_in=FIELDS, threshold=threshold),
        _replay_logs(events, HTTP_ID, q, audit),
    ]
    report = dict(version=2, generated_at=now.isoformat(), split=split["profile"], raw_features=FIELDS,
                  encoded_features=features, e5_excluded_features=TTL_FEATURES, detection_threshold=threshold,
                  validation_fpr_budget=BUDGET, operating_points=points, supplied_training=reference,
                  random_forest_ablation={k: metrics.pop(k) for k in ("all_features", "without_ttl")},
                  test_metrics=metrics, triage=triage, scenarios=scenarios,
                  summary_csv_replay=_replay_summary_csv(HANDOFF / "red_team_trace.csv", q, audit))
    write_summary(output, report)
    path = output / "blue_handoff_report.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf8")
    return path
