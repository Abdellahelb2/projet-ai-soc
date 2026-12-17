from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class Scenario:
    scenario_id: str
    name: str
    hypothesis: str
    context: str
    expected_events: tuple[str, ...]
    evidence: tuple[str, ...]
    limitations: tuple[str, ...]
    safety_perimeter: str


SCENARIOS = (
    Scenario(
        scenario_id="RT-A1-FAILED-LOGINS",
        name="Simulated failed-login burst",
        hypothesis="Repeated synthetic failed logins from an isolated lab source indicate a brute-force pattern.",
        context="Local synthetic event generator; no real credentials, accounts, or network sockets.",
        expected_events=(
            "multiple 401-equivalent authentication failures",
            "rising failed-login rate above 0.25",
            "bounded single-source identifier (LAB-SYNTH-ONLY)",
        ),
        evidence=("generated trace", "timestamped event count", "SHA-256 event digest"),
        limitations=(
            "Synthetic pattern only; not evidence of a real attacker",
            "No network traffic or real account access performed",
        ),
        safety_perimeter="Synthetic in-memory events only (max 100 events per run)",
    ),
    Scenario(
        scenario_id="RT-A1-ANOMALOUS-TRACE",
        name="Replayed UNSW-NB15 anomalous traffic trace",
        hypothesis="Replayed UNSW-NB15 network flows containing Reconnaissance, DoS, and Exploits exhibit distinct rate/TTL/connection signatures.",
        context="Read-only stratified slice from public benchmark data/UNSW_NB15_testing-set.csv.",
        expected_events=(
            "elevated packet rate or state-TTL anomaly",
            "known attack categories (Generic, Exploits, DoS, Reconnaissance)",
            "reproducible SHA-256 source digest",
        ),
        evidence=("UNSW-NB15 source CSV", "stratified replay log", "feature & category snapshot"),
        limitations=(
            "Offline benchmark replay; timing is not live telemetry",
            "Benchmark labels do not replace analyst validation in production",
        ),
        safety_perimeter="Read-only data replay from data/UNSW_NB15_testing-set.csv",
    ),
    Scenario(
        scenario_id="RT-A1-SIMULATED-HTTP-LOGS",
        name="Simulated HTTP access-log anomaly trace",
        hypothesis="Elevated 401/403/404 status rates across simulated web endpoints indicate automated probing patterns.",
        context="Local synthetic HTTP access-log generator for Blue Team ingestion; no live web requests or sockets.",
        expected_events=(
            "elevated 401/403/404 HTTP error rate",
            "repeated requests to sensitive paths (/login, /admin)",
            "bounded single-source identifier (LAB-SYNTH-ONLY)",
        ),
        evidence=("generated JSONL HTTP access log", "timestamped event count", "SHA-256 event digest"),
        limitations=(
            "Synthetic log pattern only; no live HTTP server or website contacted",
            "Status codes and paths are simulated for Blue Team triage testing",
        ),
        safety_perimeter="Synthetic in-memory HTTP log records only (max 100 events per run; network_action=none)",
    ),
)


def scenario_by_id(scenario_id: str) -> Scenario:
    for scenario in SCENARIOS:
        if scenario.scenario_id == scenario_id:
            return scenario
    raise KeyError(scenario_id)


def _render_scenario_markdown(scenario: Scenario, proof: dict, recorded_at: str) -> str:
    expected = "\n".join(f"- {item}" for item in scenario.expected_events)
    evidence_items = "\n".join(f"- {item}" for item in scenario.evidence)
    limitations = "\n".join(f"- {item}" for item in scenario.limitations)
    events = proof.get("events", [])
    return (
        f"# Scenario Sheet: {scenario.scenario_id}\n\n"
        f"**Name:** {scenario.name}  \n"
        f"**Recorded at (UTC):** {recorded_at}  \n"
        f"**Safety perimeter:** {scenario.safety_perimeter}  \n"
        f"**Human validation:** {proof.get('human_validation', 'simulation only')}\n\n"
        f"## Hypothesis\n{scenario.hypothesis}\n\n"
        f"## Context\n{scenario.context}\n\n"
        f"## Expected Events\n{expected}\n\n"
        f"## Observed Evidence\n"
        f"- Recorded event count: `{len(events)}`\n"
        f"- SHA-256 digest: `{proof.get('hash', 'n/a')}`\n"
        f"{evidence_items}\n\n"
        f"## Limitations\n{limitations}\n"
    )


def write_scenario_records(output_dir: Path, records: Iterable[dict]) -> list[dict]:
    """Write machine-readable JSON and Markdown scenario evidence sheets (A3)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for record in records:
        scenario = scenario_by_id(record["scenario_id"])
        recorded_at = datetime.now(timezone.utc).isoformat()
        payload = {
            "scenario": asdict(scenario),
            "recorded_at": recorded_at,
            "proof": record,
        }
        json_path = output_dir / f"{scenario.scenario_id}.json"
        json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        md_path = output_dir / f"{scenario.scenario_id}.md"
        md_path.write_text(_render_scenario_markdown(scenario, record, recorded_at), encoding="utf-8")
        written.append(payload)
    return written
