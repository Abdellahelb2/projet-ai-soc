"""Interactive Blue Team SOC & SOAR Console (http://127.0.0.1:8081)."""

import html
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

from .data_prep import RED_NETWORK_SCENARIO_ID, load_blue_dataset, load_red_team_scenarios
from .detectors import train_detection_suite
from .rl_triage import recommend_rl_action, train_rl_triage_agent
from .soar import process_alert, record_analyst_decision
from .soc_simulator import _score_and_log_flows, summarize_soc_alerts

BLUE_ROOT = Path(__file__).resolve().parent.parent
OUTPUT = BLUE_ROOT / "output"

# Lazy runtime state for interactive "Stream +10 Flows" & "Inject Attack Wave"
_LIVE_STATE: dict = {}


def _get_live_state(red_trace_reserved: bool) -> dict:
    if red_trace_reserved not in _LIVE_STATE:
        red_scenario = None
        if red_trace_reserved:
            red_scenario = load_red_team_scenarios()[RED_NETWORK_SCENARIO_ID]
        dataset = load_blue_dataset(red_scenario=red_scenario)
        suite, _ = train_detection_suite(
            dataset["X_train"], dataset["y_train"],
            dataset["X_val"], dataset["y_val"],
            dataset["X_test"], dataset["y_test"],
            cats_train=dataset["cats_train"],
            cats_test=dataset["cats_test"],
            feature_names=dataset["feature_names"],
            random_state=42,
        )
        q_table, _ = train_rl_triage_agent(episodes=3000, eval_episodes=600, random_state=42)
        _LIVE_STATE[red_trace_reserved] = {"dataset": dataset, "suite": suite, "q_table": q_table}
    return _LIVE_STATE[red_trace_reserved]


def escape(value) -> str:
    return html.escape(str(value), quote=True)


def load_json(name: str) -> dict:
    path = OUTPUT / name
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def save_report(report: dict) -> None:
    (OUTPUT / "blue_team_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def _render_robustness_svg(curve: list[dict]) -> str:
    if not curve:
        return '<p class="muted">No robustness measurements in this report.</p>'
    w, h, pad = 540, 220, 36
    inner_w, inner_h = w - 2 * pad, h - 2 * pad
    n = len(curve)

    def coords(key: str) -> str:
        pts = []
        for i, row in enumerate(curve):
            x = pad + (i / max(n - 1, 1)) * inner_w
            y = pad + (1.0 - float(row.get(key, 0.0))) * inner_h
            pts.append(f"{x:.1f},{y:.1f}")
        return " ".join(pts)

    grid = "".join(
        f'<line x1="{pad}" y1="{pad + (1 - v) * inner_h:.1f}" x2="{w - pad}" y2="{pad + (1 - v) * inner_h:.1f}" stroke="#d5dde3"/>'
        f'<text x="2" y="{pad + (1 - v) * inner_h + 4:.1f}" fill="#586675" font-size="10">{v:.0%}</text>'
        for v in (0.0, 0.25, 0.5, 0.75, 1.0)
    )
    x_labels = "".join(
        f'<text x="{pad + (i / max(n - 1, 1)) * inner_w:.1f}" y="{h - 10}" text-anchor="middle" fill="#586675" font-size="10">ε {escape(row["eps"])}</text>'
        for i, row in enumerate(curve)
    )

    return (
        f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Recall by perturbation level before and after hardening" style="width:100%;height:auto;display:block">'
        f"{grid}{x_labels}"
        f'<polyline fill="none" stroke="#a34d45" stroke-width="2.5" points="{coords("fgsm_before_recall")}"/>'
        f'<polyline fill="none" stroke="#8f631e" stroke-width="2.5" stroke-dasharray="5,4" points="{coords("pgd_before_recall")}"/>'
        f'<polyline fill="none" stroke="#137766" stroke-width="3" points="{coords("fgsm_after_e5_recall")}"/>'
        f'<polyline fill="none" stroke="#3b6294" stroke-width="2.5" stroke-dasharray="5,4" points="{coords("pgd_after_e5_recall")}"/>'
        "</svg>"
        '<div class="legend">'
        '<span><i style="color:#137766">━━</i> Hardened MLP (FGSM)</span>'
        '<span><i style="color:#3b6294">┅┅</i> Hardened MLP (PGD)</span>'
        '<span><i style="color:#a34d45">━━</i> Initial MLP (FGSM)</span>'
        '<span><i style="color:#8f631e">┅┅</i> Initial MLP (PGD)</span>'
        "</div>"
    )


STATUS_LABELS = {
    "pending_human_validation": "Needs review",
    "simulated_auto_triage": "Auto-triaged",
    "approved_simulated_containment": "Approved",
    "marked_false_positive": "False positive",
    "reviewed_by_analyst": "Reviewed",
}
TRIAGE_LABELS = {"ignorer": "Ignore", "analyser": "Analyze", "escalader": "Escalate"}


def _status_label(value: str) -> str:
    return STATUS_LABELS.get(value, value.replace("_", " ").capitalize())


def _format_percent(value) -> str:
    return f"{value:.1%}" if isinstance(value, (int, float)) else "—"


def _render_alert_row(alert: dict) -> str:
    priority = alert.get("priority", "P4").split("-", 1)[0]
    status = alert.get("human_decision", "—")
    payload = {
        "id": str(alert.get("event_id", "—")),
        "type": str(alert.get("event_type", "—")),
        "family": str(alert.get("predicted_family", alert.get("category", "—"))),
        "priority": priority,
        "probability": _format_percent(alert.get("attack_probability")),
        "anomaly": _format_percent(alert.get("anomaly_score")),
        "playbook": str(alert.get("playbook", "—")),
        "triage": TRIAGE_LABELS.get(alert.get("rl_action"), "—"),
        "status": _status_label(status),
        "pending": status == "pending_human_validation",
        "reasons": alert.get("top_reasons") or [alert.get("justification", "—")],
    }
    pending = " pending" if payload["pending"] else ""
    return (
        f'<tr class="queue-row" data-alert="{escape(json.dumps(payload))}">'
        f'<td><span class="priority {escape(priority.lower())}">{escape(priority)}</span></td>'
        f'<td><button class="event-button" type="button" aria-pressed="false">{escape(payload["id"])}</button>'
        f'<span class="row-secondary">{escape(payload["type"])}</span></td>'
        f'<td>{escape(payload["family"])}</td>'
        f'<td class="num">{payload["probability"]}</td>'
        f'<td class="status nowrap{pending}">{escape(payload["status"])}</td></tr>'
    )


def render_dashboard(report: dict, audit_events: list[dict]) -> str:
    detection = report.get("detection", {})
    supervised = detection.get("supervised", {})
    rl = report.get("rl_triage", {})
    soc = report.get("soc_simulation", {})
    e5 = report.get("e5_defense", {})
    alerts_by_id = {}
    for alert in soc.get("alerts_preview", []):
        alerts_by_id.setdefault(alert["event_id"], alert)
    alerts = list(alerts_by_id.values())
    priority_counts = soc.get("priority_counts", {})
    p1 = priority_counts.get("P1-CRITICAL", 0)
    p2 = priority_counts.get("P2-HIGH", 0)
    pending = sum(alert.get("human_decision") == "pending_human_validation" for alert in alerts)
    updated = str(report.get("generated_at") or "")[:16].replace("T", " ")
    updated = f"{updated} UTC" if updated else "—"

    replay = soc.get("red_trace_replay")
    replay_summary = ""
    if replay:
        metrics = replay["metrics"]
        replay_summary = (
            f'<p class="notice"><strong>{escape(replay["scenario_id"])}</strong> · '
            f'{replay["total_events"]} flows · {metrics["tp"]} attacks detected · '
            f'{metrics["fn"]} attacks missed · {metrics["fp"]} false alerts</p>'
        )

    model_rows = "".join(
        "<tr>"
        f"<td><strong>{escape(name)}</strong></td>"
        f"<td>{_format_percent(metrics.get('accuracy'))}</td>"
        f"<td>{_format_percent(metrics.get('precision'))}</td>"
        f"<td>{_format_percent(metrics.get('recall'))}</td>"
        f"<td>{escape(metrics.get('f1', '—'))}</td>"
        f"<td>{_format_percent(metrics.get('false_negative_rate'))}</td>"
        f"<td>{escape(metrics.get('roc_auc', '—'))}</td>"
        f"<td>{escape(metrics.get('operational_cost', '—'))}</td></tr>"
        for name, metrics in supervised.items()
    )
    top_features = detection.get("top_global_features", [])
    multiclass = detection.get("multiclass_attack_family", {})
    feature_max = max((item["importance"] for item in top_features), default=1.0) or 1.0
    feature_rows = "".join(
        f'<div class="feature"><code>{escape(item["feature"])}</code>'
        f'<meter aria-label="{escape(item["feature"])} importance" min="0" max="{feature_max}" '
        f'value="{item["importance"]}"></meter><span class="num">{item["importance"]:.3f}</span></div>'
        for item in top_features
    )
    audit_rows = "".join(
        "<tr>"
        f'<td class="num nowrap">{escape(str(event.get("timestamp", "—"))[:19].replace("T", " "))}</td>'
        f'<td><code>{escape(event.get("event_id", "—"))}</code></td>'
        f'<td>{escape(event.get("priority", "—"))}</td>'
        f'<td>{escape(event.get("playbook", "—"))}</td>'
        f'<td>{escape(_status_label(event.get("human_decision", "—")))}</td>'
        f'<td>{escape(event.get("simulated_result", "—"))}</td></tr>'
        for event in reversed(audit_events[-25:])
    )
    alert_rows = "".join(_render_alert_row(alert) for alert in alerts)
    css = Path(__file__).with_suffix(".css").read_text(encoding="utf-8")
    script = Path(__file__).with_suffix(".js").read_text(encoding="utf-8")

    return f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Blue Team SOC</title><style>{css}</style></head>
<body><div class="layout">
<aside class="rail">
  <div class="brand"><span class="brand-symbol" aria-hidden="true">BT</span><div><strong>Blue Team</strong><small>SOC console</small></div></div>
  <nav class="nav" aria-label="SOC workspace">
    <a href="#soc" data-view="Alert queue" aria-current="page"><span class="nav-icon" aria-hidden="true">≡</span>Alert queue</a>
    <a href="#detectors" data-view="Detection"><span class="nav-icon" aria-hidden="true">⊙</span>Detection</a>
    <a href="#defense" data-view="Model robustness"><span class="nav-icon" aria-hidden="true">◇</span>Model robustness</a>
    <a href="#audit" data-view="Audit log"><span class="nav-icon" aria-hidden="true">▤</span>Audit log</a>
  </nav>
  <div class="rail-footer"><strong>Local lab</strong>UNSW-NB15 replay</div>
</aside>
<div class="workspace">
<header class="topbar"><span class="path" id="current-view">Alert queue</span>
  <div class="top-actions"><span class="mode">Simulation only</span><button type="button" class="button" id="refresh">Refresh</button></div>
</header>
<main>
<section id="soc">
  <div class="page-head"><div><h1>Alert queue</h1><p class="subtitle">Report generated {escape(updated)}</p></div>
    <div class="actions"><button type="button" class="button" data-endpoint="/api/inject-attack">Replay flagged flows</button>
      <button type="button" class="button primary" data-endpoint="/api/stream">Load 10 flows</button></div>
  </div>
  <dl class="stats">
    <div class="stat"><dt>Events processed</dt><dd>{soc.get("total_events_processed", 0)}</dd><small>Current simulation</small></div>
    <div class="stat"><dt>Critical / high</dt><dd class="attention">{p1 + p2}</dd><small>{p1} P1 · {p2} P2 in report</small></div>
    <div class="stat"><dt>Awaiting review</dt><dd>{pending}</dd><small>In the current queue</small></div>
    <div class="stat"><dt>Ensemble recall</dt><dd>{_format_percent(supervised.get("SOC_Ensemble", {}).get("recall"))}</dd><small>Benchmark test split</small></div>
  </dl>
  {replay_summary}
  <div class="queue-layout">
    <section class="panel" aria-label="Alerts">
      <div class="panel-head filters"><div class="filter-group" role="group" aria-label="Filter alerts">
        <button type="button" class="filter" data-filter="all" aria-pressed="true">All</button>
        <button type="button" class="filter" data-filter="review" aria-pressed="false">Needs review</button>
        <button type="button" class="filter" data-filter="priority" aria-pressed="false">P1 / P2</button>
      </div><input type="search" class="search" id="queue-search" aria-label="Search alerts" placeholder="Search alerts"></div>
      <div class="table-wrap queue-scroll" tabindex="0" aria-label="Alert results">
        <table><thead><tr><th scope="col">Priority</th><th scope="col">Event</th><th scope="col">Family</th><th scope="col">Score</th><th scope="col">Status</th></tr></thead>
        <tbody>{alert_rows}</tbody></table>
        <p id="queue-empty" class="empty" hidden>No alerts match the current filters.</p>
      </div>
      <p class="table-foot" id="row-count" role="status">{len(alerts)} queue entries</p>
    </section>
    <aside class="panel" aria-label="Alert details">
      <div class="panel-head"><h2>Alert details</h2></div>
      <p class="empty" id="detail-empty">Select an alert to inspect it.</p>
      <div class="panel-body" id="alert-detail" hidden>
        <h3 class="num" data-field="id"></h3><p class="subtitle" data-field="type"></p>
        <p style="margin-top:9px"><span data-field="priority"></span><span class="status detail-status" data-field="status"></span></p>
        <dl class="detail-grid">
          <div><dt>Attack score</dt><dd class="num" data-field="probability"></dd></div>
          <div><dt>Anomaly score</dt><dd class="num" data-field="anomaly"></dd></div>
          <div><dt>Predicted family</dt><dd data-field="family"></dd></div>
          <div><dt>Triage recommendation</dt><dd data-field="triage"></dd></div>
          <div class="full"><dt>Playbook</dt><dd class="num" data-field="playbook"></dd></div>
        </dl>
        <div class="signals"><h3>Model signals</h3><ul></ul></div>
        <div class="actions review-actions" hidden>
          <button type="button" class="button primary" data-decision="approve">Approve simulation</button>
          <button type="button" class="button danger" data-decision="reject">False positive</button>
        </div>
      </div>
    </aside>
  </div>
</section>
<section id="detectors" hidden>
  <div class="page-head"><div><h1>Detection</h1><p class="subtitle">Model comparison on the held-out UNSW-NB15 split</p></div></div>
  <div class="two-col">
    <section class="panel"><div class="panel-head"><h2>Benchmark results</h2></div><div class="table-wrap">
      <table><thead><tr><th>Model</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1</th><th>FNR</th><th>AUC</th><th>Cost</th></tr></thead>
      <tbody>{model_rows}</tbody></table></div>
      <p class="note">{escape(detection.get("unsupervised_triage", {}).get("c3_policy", "Anomaly scores support alert triage."))}</p>
    </section>
    <section class="panel"><div class="panel-head"><h2>Top model features</h2></div><div class="panel-body">{feature_rows}</div>
      <p class="note">Family classifier · {len(multiclass.get("classes", []))} classes · macro F1 {escape(multiclass.get("macro_f1", "—"))} · weighted F1 {escape(multiclass.get("weighted_f1", "—"))}</p>
    </section>
  </div>
</section>
<section id="defense" hidden>
  <div class="page-head"><div><h1>Model robustness</h1><p class="subtitle">MLP recall across perturbation levels and triage policy results</p></div></div>
  <div class="two-col">
    <section class="panel"><div class="panel-head"><h2>Recall under perturbation</h2></div><div class="panel-body">{_render_robustness_svg(e5.get("robustness_curve", []))}</div></section>
    <section class="panel"><div class="panel-head"><h2>Triage evaluation</h2></div>
      <div class="table-wrap"><table><thead><tr><th>Policy</th><th>Catch rate</th><th>Avg. reward</th></tr></thead><tbody>
      <tr><td>Q-learning</td><td>{_format_percent(rl.get("rl_attack_catch_rate"))}</td><td>{escape(rl.get("rl_avg_reward", "—"))}</td></tr>
      <tr><td>Severity rule</td><td>{_format_percent(rl.get("baseline_attack_catch_rate"))}</td><td>{escape(rl.get("baseline_avg_reward", "—"))}</td></tr>
      </tbody></table></div>
      <p class="note">Input validation · {escape(e5.get("invariant_guard_check", {}).get("status", "—"))}</p>
    </section>
  </div>
</section>
<section id="audit" hidden>
  <div class="page-head"><div><h1>Audit log</h1><p class="subtitle">Latest 25 records · UTC</p></div></div>
  <div class="panel table-wrap"><table><thead><tr><th>Timestamp</th><th>Event</th><th>Priority</th><th>Playbook</th><th>Decision</th><th>Result</th></tr></thead>
    <tbody>{audit_rows}</tbody></table></div>
</section>
</main></div></div><div id="toast" role="status" hidden></div>
<script>{script}</script></body></html>'''


class Handler(BaseHTTPRequestHandler):
    def _send_json(self, payload: dict, code: int = 200):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/api/report":
            self._send_json(load_json("blue_team_report.json"))
        elif path == "/":
            audit_path = OUTPUT / "soar_audit.jsonl"
            events = []
            if audit_path.exists():
                events = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            body = render_dashboard(load_json("blue_team_report.json"), events).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_error(404)

    def do_POST(self):
        path = urlparse(self.path).path
        length = int(self.headers.get("Content-Length", 0))
        payload = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
        report = load_json("blue_team_report.json")
        audit_path = OUTPUT / "soar_audit.jsonl"
        red_trace_reserved = "red_trace_exclusion" in report.get("dataset_profile", {})

        if path == "/api/action":
            event_id = payload.get("event_id", "")
            decision = payload.get("decision", "approve")
            entry = record_analyst_decision(event_id, decision, audit_path)
            for alert in report.get("soc_simulation", {}).get("alerts_preview", []):
                if alert.get("event_id") == event_id:
                    alert["human_decision"] = entry["human_decision"]
            save_report(report)
            self._send_json({"status": "ok", "message": f"{event_id}: {entry['human_decision']}"})

        elif path == "/api/stream":
            state = _get_live_state(red_trace_reserved)
            soc = report.get("soc_simulation", {})
            cursor = int(soc.get("stream_cursor", 60))
            new_alerts = _score_and_log_flows(
                state["dataset"], state["suite"], state["q_table"], audit_path, start_idx=cursor, count=10
            )
            existing = soc.get("alerts_preview", [])
            updated = summarize_soc_alerts(new_alerts + existing, audit_path, cursor=cursor + len(new_alerts))
            updated["total_events_processed"] = int(soc.get("total_events_processed", 0)) + len(new_alerts)
            soc.update(updated)
            report["soc_simulation"] = soc
            save_report(report)
            self._send_json({"status": "ok", "message": f"Streamed +{len(new_alerts)} live UNSW-NB15 flows"})

        elif path == "/api/inject-attack":
            state = _get_live_state(red_trace_reserved)
            ds, suite, q_table = state["dataset"], state["suite"], state["q_table"]
            atk_indices = np.where(ds["y_test"] == 1)[0][:5]
            injected = []
            for idx in atk_indices:
                x_row = ds["X_test"][idx]
                prob = float(suite.predict_ensemble_proba(x_row.reshape(1, -1))[0])
                anom = float(suite.anomaly_score(x_row.reshape(1, -1))[0])
                fam = suite.predict_attack_family(x_row.reshape(1, -1))[0]
                reasons = suite.explain_flow(x_row, top_k=3)
                rl_act = recommend_rl_action(q_table, severity=max(prob, anom, 0.82), confidence=0.88, high_cost_asset=True)
                injected.append(process_alert(
                    event_id=f"RED-WAVE-{idx + 1:04d}",
                    event_type="red_team_attack_wave",
                    attack_prob=max(prob, 0.78),
                    anomaly_score=max(anom, 0.75),
                    rl_action=rl_act,
                    true_label=1,
                    category=str(ds["cats_test"].iloc[idx]),
                    audit_path=audit_path,
                    predicted_family=fam,
                    top_reasons=reasons,
                ))
            soc = report.get("soc_simulation", {})
            updated = summarize_soc_alerts(injected + soc.get("alerts_preview", []), audit_path, cursor=int(soc.get("stream_cursor", 60)))
            updated["total_events_processed"] = int(soc.get("total_events_processed", 0)) + len(injected)
            soc.update(updated)
            report["soc_simulation"] = soc
            save_report(report)
            self._send_json({"status": "ok", "message": f"Injected {len(injected)} Red Team attack flows into SOC queue"})
        else:
            self.send_error(404)

    def log_message(self, format: str, *args):
        return


def main() -> None:
    if not (OUTPUT / "blue_team_report.json").exists():
        from .cli import run_demo
        run_demo()
    server = ThreadingHTTPServer(("127.0.0.1", 8081), Handler)
    print("Blue Team SOC dashboard: http://127.0.0.1:8081")
    server.serve_forever()


if __name__ == "__main__":
    main()
