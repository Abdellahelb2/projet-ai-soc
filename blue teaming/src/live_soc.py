"""Loopback-only SOC console for a completed Blue Team handoff."""
import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock
from pathlib import Path
from string import Template
from datetime import datetime, timezone
from urllib.parse import parse_qs, urlsplit

from .soar import DETECTION_THRESHOLD, append_soar_audit, record_analyst_decision

ROOT = Path(__file__).resolve().parents[1]
MODEL_NAMES = {"e5": "E5", "random_forest": "Random Forest"}


def records(path):
    if path.exists():
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    yield json.loads(line)


class Session:
    def __init__(self, directory, report, features, labels, score, classify, *, model="e5", threshold=None):
        self.directory = directory
        self.report = report
        self.features = features
        self.labels = labels
        self.score = score
        self.classify = classify
        self.threshold = report.get("detection_threshold", DETECTION_THRESHOLD) if threshold is None else threshold
        self.replay = directory / "soar_audit.jsonl" if model == "e5" else None
        journal_name = "live_audit.jsonl" if model == "e5" else f"live_audit_{model}.jsonl"
        self.journal = directory / journal_name
        self.alerts = {}
        self.flows = []
        if self.replay is not None:
            for entry in records(self.replay):
                self.apply(entry)
        for entry in records(self.journal):
            self.apply(entry)

    def apply(self, entry):
        key = entry["event_id"]
        if entry["event_type"] == "analyst_action":
            self.alerts[key]["human_decision"] = entry["human_decision"]
            self.alerts[key]["reviewed_at"] = entry["timestamp"]
            return
        if key.startswith("LIVE-"):
            self.flows.append({field: entry[field] for field in
                               ("event_id", "attack_probability", "timestamp")})
        if entry["event_type"] != "below_threshold":
            self.alerts[key] = entry

    def stream(self, count):
        start = len(self.flows)
        batch = self.features.iloc[start:start + count]
        if batch.empty:
            raise ValueError("All test flows have been processed.")
        for offset, value in enumerate(self.score(batch)):
            index = start + offset
            key = f"LIVE-{index + 1:06d}"
            probability = float(value)
            if probability >= self.threshold:
                entry = self.classify(self.journal, key, probability, int(self.labels.iloc[index]))
            else:
                entry = dict(event_id=key, event_type="below_threshold",
                             timestamp=datetime.now(timezone.utc).isoformat(),
                             attack_probability=probability)
                append_soar_audit(self.journal, entry)
            self.apply(entry)

    def decide(self, key, decision):
        if decision not in ("approve", "reject") or not isinstance(key, str) or key not in self.alerts:
            raise ValueError("Invalid alert or decision.")
        if self.alerts[key]["human_decision"] != "pending_human_validation":
            raise ValueError("This alert is no longer pending.")
        self.apply(record_analyst_decision(key, decision, self.journal))

    def state(self):
        return dict(alerts=list(reversed(self.alerts.values())), recent=self.flows[-100:],
                    streamed=len(self.flows), total=len(self.features))

    def page(self, state=None):
        source = Path(__file__).with_name("handoff_report.html")
        payload = json.dumps(dict(report=self.report, audit=[], live=self.state() if state is None else state))
        return Template(source.read_text(encoding="utf-8")).substitute(
            data=payload.replace("<", r"\u003c"),
            css=source.with_name("dashboard.css").read_text(encoding="utf-8"),
            script=source.with_suffix(".js").read_text(encoding="utf-8"))


class ModelComparison:
    def __init__(self, sessions):
        self.sessions = sessions
        self.total = len(sessions["e5"].features)
        self.stream_to(max(len(session.flows) for session in sessions.values()))

    def stream_to(self, end):
        for session in self.sessions.values():
            while len(session.flows) < end:
                session.stream(min(1000, end - len(session.flows)))

    def stream(self, count):
        start = max(len(session.flows) for session in self.sessions.values())
        if start >= self.total:
            self.stream_to(self.total)
            raise ValueError("All test flows have been processed.")
        self.stream_to(min(start + count, self.total))

    def state(self, model):
        session = self.sessions[model]
        state = session.state()
        state.update(model=model, models={key: MODEL_NAMES[key] for key in self.sessions},
                     threshold=session.threshold)
        if "random_forest" not in self.sessions:
            return state
        e5 = self.sessions["e5"]
        forest = self.sessions["random_forest"]
        end = min(len(e5.flows), len(forest.flows))
        start = max(0, end - 10)
        state["comparison"] = [
            {"event_id": first["event_id"],
             "e5": first["attack_probability"], "e5_alert": first["event_id"] in e5.alerts,
             "random_forest": second["attack_probability"], "random_forest_alert": second["event_id"] in forest.alerts}
            for first, second in zip(e5.flows[start:end], forest.flows[start:end])
        ]
        return state


class Handler(BaseHTTPRequestHandler):
    def route(self):
        url = urlsplit(self.path)
        model = parse_qs(url.query).get("model", ["e5"])[0]
        return url.path, model, self.server.comparison.sessions.get(model)

    def reply(self, data, mime="application/json", status=200):
        if not isinstance(data, bytes):
            data = (data if isinstance(data, str) else json.dumps(data)).encode()
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(data)

    def allowed(self):
        return self.headers.get("Host") in (
            f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}")

    def do_GET(self):
        with self.server.lock:
            self.read_page()

    def read_page(self):
        if not self.allowed():
            return self.send_error(403)
        path, model, session = self.route()
        if session is None:
            return self.reply({"error": "Unknown detector."}, status=400)
        if path in ("/", "/index.html"):
            return self.reply(session.page(self.server.comparison.state(model)), "text/html")
        if path == "/api/state":
            return self.reply(self.server.comparison.state(model))
        if path == "/soar_audit.jsonl":
            original = session.replay.read_bytes() if session.replay is not None else b""
            extra = session.journal.read_bytes() if session.journal.exists() else b""
            return self.reply(b"\n".join(part for part in (original.rstrip(), extra) if part), "application/x-ndjson")
        if path == "/blue_handoff_report.json":
            return self.reply(session.report)
        self.send_error(404)

    def do_POST(self):
        self.connection.settimeout(10)
        with self.server.lock:
            self.update()

    def update(self):
        if (not self.allowed() or self.headers.get("Origin") != "http://" + self.headers["Host"]
                or self.headers.get_content_type() != "application/json"):
            return self.send_error(403)
        path, model, session = self.route()
        if session is None:
            return self.reply({"error": "Unknown detector."}, status=400)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 1024:
                raise ValueError("Invalid request size.")
            body = json.loads(self.rfile.read(length))
            if not isinstance(body, dict):
                raise ValueError("Expected an object.")
            if path == "/api/stream" and type(body.get("count")) is int and body["count"] in (5, 10):
                self.server.comparison.stream(body["count"])
            elif path == "/api/action":
                session.decide(body.get("event_id"), body.get("decision"))
            else:
                return self.send_error(404)
        except ValueError as exc:
            return self.reply({"error": str(exc)}, status=400)
        self.reply(self.server.comparison.state(model))


def main():
    from .handoff import load_handoff_split, _alert, _read_proof, HANDOFF, RED_NETWORK_SCENARIO_ID
    from .handoff_model import HandoffDetector
    from .data_prep import DEFAULT_UNSW_PATH
    from .rl_triage import train_rl_triage_agent

    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8792)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_UNSW_PATH, help="UNSW-NB15 testing CSV")
    args = parser.parse_args()
    directory = args.run or max((p.parent for p in (ROOT / "output/handoff").glob("*/blue_handoff_report.json")), default=None)
    if not directory:
        parser.error("Run python -m src.cli handoff-v2 first")
    report = json.loads((directory / "blue_handoff_report.json").read_text(encoding="utf-8"))
    forest_path = None
    if report.get("version") == 2:
        from .handoff_v2 import DetectorV2, OFFICIAL_SPLIT, RANDOM_FOREST_FILE, load_split, read_official_partition

        detector = DetectorV2.load(directory)
        profile = report["split"]
        if profile.get("protocol") == OFFICIAL_SPLIT:
            test, source = read_official_partition(args.dataset)
            if source["sha256"] != profile["test_source"]["sha256"] or len(test) != profile["test_count"]:
                parser.error("The testing CSV differs from the selected run.")
            split = {"test": test, "y_test": test.label.astype(int), "profile": profile}
            forest_path = directory / RANDOM_FOREST_FILE
        else:
            scenario = _read_proof(HANDOFF, RED_NETWORK_SCENARIO_ID)
            split = load_split(args.dataset, scenario)
    else:
        scenario = _read_proof(HANDOFF, RED_NETWORK_SCENARIO_ID)
        split = load_handoff_split(args.dataset, scenario)
        detector = HandoffDetector.load(directory)
    if report["split"] != split["profile"]:
        parser.error("The data split differs from the selected run.")
    q, _ = train_rl_triage_agent(episodes=3000, eval_episodes=600, random_state=42)

    def make_session(model, score, threshold):
        def classify(path, key, probability, label):
            return _alert(path, q, key, "network_flow", probability, label, threshold)

        return Session(directory, report, split["test"], split["y_test"], score, classify,
                       model=model, threshold=threshold)

    sessions = {"e5": make_session("e5", detector.predict_proba, report["detection_threshold"])}
    if forest_path is not None and forest_path.is_file():
        import joblib

        forest = joblib.load(forest_path)
        threshold = report["operating_points"]["all_features"]["threshold"]

        def score_forest(frame):
            return forest.predict_proba(detector.transform(frame))[:, 1]

        sessions["random_forest"] = make_session("random_forest", score_forest, threshold)

    # Serialize mutations so simultaneous decisions cannot both succeed.
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.lock = Lock()
        server.comparison = ModelComparison(sessions)
        print(f"Live SOC simulation at http://127.0.0.1:{args.port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
