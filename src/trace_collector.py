import csv
import hashlib
import json
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect_failed_login_synthetic(count: int = 20) -> list[dict]:
    count = max(1, min(count, 100))
    now = datetime.now(timezone.utc)
    events = []
    for index in range(count):
        events.append({
            "event_id": f"SYN-LOGIN-{index + 1:04d}",
            "timestamp": (now + timedelta(seconds=index)).isoformat(),
            "event_type": "synthetic_failed_login",
            "source": "LAB-SYNTH-ONLY",
            "target": "LOCAL-SIMULATED-SERVICE",
            "outcome": "failed",
            "network_action": "none",
        })
    return events


def collect_http_probe_synthetic(count: int = 20, random_state: int = 42) -> list[dict]:
    """Generate bounded offline HTTP access-log records for Blue Team triage."""
    count = max(1, min(count, 100))
    rng = random.Random(random_state)
    now = datetime.now(timezone.utc)
    endpoints = ("/login", "/search", "/profile", "/admin", "/api/status")
    methods = ("GET", "POST")
    statuses = (200, 401, 403, 404, 500)
    weights = (0.20, 0.25, 0.15, 0.30, 0.10)

    events = []
    error_count = 0
    for index in range(count):
        status = rng.choices(statuses, weights=weights, k=1)[0]
        if status >= 400:
            error_count += 1
        events.append({
            "event_id": f"SYN-HTTP-{index + 1:04d}",
            "timestamp": (now + timedelta(seconds=index)).isoformat(),
            "event_type": "synthetic_http_log",
            "source": "LAB-SYNTH-ONLY",
            "target": "LOCAL-SIMULATED-WEBAPP",
            "method": rng.choice(methods),
            "path": rng.choice(endpoints),
            "status_code": status,
            "response_bytes": rng.randint(180, 4200),
            "http_error_rate": round(error_count / (index + 1), 4),
            "network_action": "none",
        })
    return events


def write_jsonl_trace(path: Path, events: Iterable[dict]) -> Path:
    """Write a clean JSONL trace file for Blue Team ingestion."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(event, sort_keys=True) for event in events]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return path


def replay_trace(csv_path: Path, limit: int = 100) -> tuple[list[dict], str]:
    if not csv_path.is_file():
        raise FileNotFoundError(csv_path)
    rows = []
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for index, row in enumerate(reader):
            if index >= limit:
                break
            rows.append(row)
    digest = sha256_file(csv_path)
    return rows, digest


def write_audit_event(path: Path, event: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, sort_keys=True) + "\n")
