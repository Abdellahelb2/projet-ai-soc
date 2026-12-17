import html
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse


ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "output"
METRICS = ("recall", "false_negative_rate", "precision", "f1")


def load_json(name: str):
    path = OUTPUT / name
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def escape(value) -> str:
    return html.escape(str(value), quote=True)


def percent(value) -> float:
    try:
        return max(0.0, min(float(value) * 100.0, 100.0))
    except (TypeError, ValueError):
        return 0.0


def metric_card(title: str, value, note: str, accent: str = "violet") -> str:
    return (
        f'<article class="metric-card {accent}"><p class="eyebrow">{escape(title)}</p>'
        f'<strong>{escape(value)}</strong><span>{escape(note)}</span></article>'
    )


def render_dashboard(report: dict, audit_events: list[dict]) -> str:
    comparison = report.get("scenario_comparison", {})
    held_out = comparison.get("held_out_test", {})
    robustness = report.get("robustness", {})
    before = robustness.get("before", {})
    after = robustness.get("after", {})
    after_defense = robustness.get("after_defense", {})
    after_defense_clean = robustness.get("after_defense_clean", {})
    profile = report.get("dataset_profile", {})
    class_distribution = profile.get("class_distribution", {})
    normal_count = int(class_distribution.get("normal_like", 0))
    suspicious_count = int(class_distribution.get("suspicious_like", 0))
    total_rows = normal_count + suspicious_count
    normal_width = (normal_count / total_rows * 100) if total_rows else 50

    metrics = "".join(
        "<tr>"
        f"<th scope=\"row\">{escape(metric.replace('_', ' ').title())}</th>"
        f"<td>{escape(before.get(metric, '-'))}</td>"
        f"<td>{escape(after.get(metric, '-'))}</td>"
        f"<td>{escape(after_defense.get(metric, '-'))}</td>"
        f"<td>{escape(after_defense_clean.get(metric, '-'))}</td>"
        f"<td><div class=\"meter\"><span style=\"width:{percent(after_defense.get(metric, after.get(metric, 0))):.1f}%\"></span></div></td>"
        "</tr>"
        for metric in METRICS
    )

    scenario_cards = []
    for item in report.get("evidence", []):
        scenario = item.get("scenario", {})
        proof = item.get("proof", {})
        expected = "".join(f"<li>{escape(value)}</li>" for value in scenario.get("expected_events", []))
        limitations = "".join(f"<li>{escape(value)}</li>" for value in scenario.get("limitations", []))
        event_count = len(proof.get("events", []))
        scenario_cards.append(
            '<article class="scenario-card">'
            f'<div class="scenario-top"><span class="tag">{escape(scenario.get("scenario_id", "Scenario"))}</span>'
            f'<span class="status"><i></i> SIMULATED</span></div>'
            f'<h3>{escape(scenario.get("name", "Unnamed scenario"))}</h3>'
            f'<p class="muted">{escape(scenario.get("hypothesis", ""))}</p>'
            f'<dl><dt>Context</dt><dd>{escape(scenario.get("context", ""))}</dd>'
            f'<dt>Safety perimeter</dt><dd>{escape(scenario.get("safety_perimeter", ""))}</dd>'
            f'<dt>Evidence</dt><dd>{event_count} recorded events · SHA-256 {escape(proof.get("hash", "n/a"))[:16]}</dd></dl>'
            f'<details><summary>Expected signals & limitations</summary><div class="detail-grid">'
            f'<div><b>Expected</b><ul>{expected}</ul></div><div><b>Limitations</b><ul>{limitations}</ul></div>'
            '</div></details></article>'
        )

    recommendation_rows = []
    for result in comparison.get("comparisons", []):
        agreement = bool(result.get("matches_rule"))
        recommendation_rows.append(
            "<tr>"
            f"<td>{escape(result.get('scenario_id', '-'))}</td>"
            f"<td>{escape(result.get('rule_recommendation', '-'))}</td>"
            f"<td><div class=\"confidence\"><span>{percent(result.get('confidence', 0)):.0f}%</span>"
            f"<div class=\"meter\"><span style=\"width:{percent(result.get('confidence', 0)):.1f}%\"></span></div></div></td>"
            f"<td>{escape(result.get('justification', ''))}</td>"
            f'<td><span class="match {"yes" if agreement else "no"}">{"Agree" if agreement else "Disagree"}</span></td>'
            "</tr>"
        )

    perturbation_rows = []
    for index, item in enumerate(robustness.get("perturbations", []), 1):
        original = item.get("original", {})
        perturbed = item.get("perturbed", {})
        delta = item.get("delta", {})
        feature_rows = "".join(
            f"<tr><td>{escape(name)}</td><td>{escape(value)}</td>"
            f"<td>{escape(perturbed.get(name, '-'))}</td><td>{escape(delta.get(name, '-'))}</td></tr>"
            for name, value in original.items()
        )
        perturbation_rows.append(
            f'<details class="perturbation"><summary>Test case {index} '
            f'· changed {escape(", ".join(item.get("changed_features", [])) or "none")}</summary>'
            f'<table class="compact"><thead><tr><th>Feature</th><th>Original</th>'
            f'<th>Perturbed</th><th>Delta</th></tr></thead><tbody>{feature_rows}</tbody></table></details>'
        )

    audit_rows = []
    for event in reversed(audit_events[-20:]):
        audit_rows.append(
            "<tr>"
            f"<td>{escape(event.get('timestamp', '-'))}</td>"
            f"<td>{escape(event.get('event', '-'))}</td>"
            f"<td>{escape(event.get('human_decision', '-'))}</td>"
            f"<td>{escape(event.get('result', '-'))}</td>"
            "</tr>"
        )

    method = report.get("assistant_method", {})
    summary = report.get("experiment_summary", {})
    normal_width = max(0.0, min(normal_width, 100.0))
    total_rows = max(0, total_rows)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="theme-color" content="#0b1017"><title>Red Team Lab · Project AI</title>
<style>
:root{{--bg:#0b1017;--panel:#111a24;--panel2:#16212d;--line:#253443;--text:#e9f0f6;--muted:#91a2b3;--cyan:#61e5d0;--blue:#8ebcff;--amber:#ffc66d;--red:#ff7f87}}
*{{box-sizing:border-box}}html{{scroll-behavior:smooth}}body{{margin:0;background:radial-gradient(ellipse at 75% -15%,#183b43 0,transparent 38%),var(--bg);color:var(--text);font:15px/1.55 Inter,Segoe UI,Arial,sans-serif}}
a{{color:inherit;text-decoration:none}}button{{font:inherit}}.shell{{max-width:1380px;margin:auto;padding:0 30px}}
header{{border-bottom:1px solid var(--line);background:#0b1017eF;position:sticky;top:0;z-index:5;backdrop-filter:blur(16px)}}
.topbar{{height:68px;display:flex;align-items:center;justify-content:space-between;gap:24px}}
.brand{{display:flex;align-items:center;gap:12px;font-weight:700;letter-spacing:.02em}}.brand-mark{{width:34px;height:34px;border-radius:10px;background:linear-gradient(145deg,#69efd5,#4f91dc);display:grid;place-items:center;color:#07141a;font-weight:900}}
.nav{{display:flex;gap:23px;color:var(--muted);font-size:13px}}.nav a:hover{{color:var(--cyan)}}.top-right{{display:flex;align-items:center;gap:14px}}
.live{{font-size:11px;color:var(--cyan);letter-spacing:.13em}}.live:before{{content:"";display:inline-block;width:7px;height:7px;background:var(--cyan);border-radius:50%;margin-right:8px;box-shadow:0 0 12px var(--cyan)}}
.button{{border:1px solid #344858;background:#15212b;color:var(--text);padding:8px 13px;border-radius:8px;cursor:pointer}}.button:hover{{border-color:var(--cyan)}}
main{{padding:38px 0 70px}}.hero{{display:flex;align-items:flex-end;justify-content:space-between;gap:24px;margin-bottom:26px}}
.eyebrow{{font-size:11px;text-transform:uppercase;letter-spacing:.14em;color:var(--cyan);margin:0 0 8px}}h1{{font-size:clamp(28px,4vw,40px);line-height:1.13;letter-spacing:-.04em;margin:0}}.subhead{{color:var(--muted);max-width:740px;margin:12px 0 0}}
.safety{{max-width:360px;padding:12px 15px;border:1px solid #66502f;border-radius:10px;background:#282114;color:#ffd88f;font-size:12px}}
.grid{{display:grid;gap:16px}}.metrics{{grid-template-columns:repeat(4,minmax(0,1fr));margin:24px 0 34px}}.metric-card,.panel,.scenario-card{{background:linear-gradient(150deg,#141f2a,#101720);border:1px solid var(--line);border-radius:13px}}
.metric-card{{padding:17px 19px;min-height:120px}}.metric-card .eyebrow{{color:var(--muted);font-size:10px}}.metric-card strong{{display:block;font-size:29px;letter-spacing:-.04em;margin:3px 0}}.metric-card span{{color:var(--muted);font-size:12px}}
.metric-card.cyan strong{{color:var(--cyan)}}.metric-card.blue strong{{color:var(--blue)}}.metric-card.amber strong{{color:var(--amber)}}.metric-card.red strong{{color:var(--red)}}
.section{{margin-top:42px;scroll-margin-top:90px}}.section-head{{display:flex;justify-content:space-between;align-items:flex-end;gap:20px;margin-bottom:16px}}h2{{margin:0;font-size:21px;letter-spacing:-.02em}}.section-note{{color:var(--muted);font-size:12px;margin:5px 0 0}}
.scenario-grid{{grid-template-columns:repeat(2,minmax(0,1fr))}}.scenario-card{{padding:19px}}.scenario-top{{display:flex;justify-content:space-between;align-items:center;gap:12px}}.tag{{font-size:10px;color:var(--blue);background:#1b2b3d;padding:5px 8px;border-radius:5px;letter-spacing:.06em}}.status{{font-size:10px;letter-spacing:.1em;color:var(--cyan)}}.status i{{display:inline-block;width:6px;height:6px;border-radius:50%;background:var(--cyan);margin:0 6px 1px 0}}
h3{{font-size:17px;margin:16px 0 7px}}.muted{{color:var(--muted)}}.scenario-card .muted{{min-height:44px;font-size:13px}}dl{{display:grid;grid-template-columns:130px 1fr;gap:8px 10px;font-size:12px;margin:18px 0}}dt{{color:var(--muted)}}dd{{margin:0;overflow-wrap:anywhere}}details{{border-top:1px solid var(--line);padding-top:12px}}summary{{cursor:pointer;color:var(--blue);font-size:12px}}.detail-grid{{display:grid;grid-template-columns:1fr 1fr;gap:12px;font-size:12px;color:var(--muted)}}ul{{padding-left:18px}}
.two-col{{grid-template-columns:1.2fr .8fr}}.panel{{padding:20px;min-width:0}}.panel h3{{margin:0 0 6px}}.panel p{{font-size:12px;color:var(--muted)}}
.table-wrap{{overflow-x:auto}}table{{border-collapse:collapse;width:100%;font-size:12px}}th,td{{text-align:left;padding:11px 10px;border-bottom:1px solid var(--line);vertical-align:middle}}th{{color:var(--muted);font-weight:500;white-space:nowrap}}td{{overflow-wrap:anywhere}}tbody tr:last-child td{{border-bottom:0}}
.confidence{{min-width:95px;display:flex;align-items:center;gap:8px}}.confidence>span{{min-width:32px}}.meter{{height:5px;min-width:55px;flex:1;background:#26333e;border-radius:10px;overflow:hidden}}.meter span{{height:100%;display:block;background:linear-gradient(90deg,#50bdb8,#8ebcff);border-radius:10px}}
.match{{border-radius:20px;padding:4px 8px;font-size:10px;white-space:nowrap}}.match.yes{{color:var(--cyan);background:#15302d}}.match.no{{color:var(--amber);background:#302717}}
.balance{{height:10px;border-radius:8px;background:#283744;overflow:hidden;display:flex;margin:14px 0 8px}}.balance span{{display:block;background:var(--blue)}}.balance b{{display:block;background:var(--amber)}}.legend{{display:flex;gap:18px;color:var(--muted);font-size:11px}}.legend i{{display:inline-block;width:7px;height:7px;border-radius:50%;margin-right:5px}}.legend .normal{{background:var(--blue)}}.legend .sus{{background:var(--amber)}}
.stat-pair{{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-top:18px}}.stat-pair div{{background:var(--panel2);padding:12px;border-radius:8px}}.stat-pair b{{display:block;font-size:19px}}.stat-pair small{{color:var(--muted)}}
.callout{{border-left:3px solid var(--amber);background:#241f17;padding:13px 15px;border-radius:0 9px 9px 0;color:#e3d2b3;font-size:12px;margin-top:14px}}.callout strong{{color:var(--amber)}}.result{{border-left-color:var(--cyan);background:#102320;color:#bcebe2}}.result strong{{color:var(--cyan)}}
.perturbation{{margin-top:9px;padding:12px;background:#121c26;border:1px solid var(--line);border-radius:8px}}.compact{{margin-top:12px}}.compact td,.compact th{{padding:7px}}
.audit-search{{max-width:240px;background:#0d141c;border:1px solid var(--line);color:var(--text);border-radius:7px;padding:8px 10px}}
.empty{{color:var(--muted);font-size:13px}}footer{{border-top:1px solid var(--line);padding:20px 0;color:var(--muted);font-size:11px}}
@media(max-width:900px){{.nav{{display:none}}.metrics{{grid-template-columns:repeat(2,1fr)}}.two-col{{grid-template-columns:1fr}}}}
@media(max-width:620px){{.shell{{padding:0 16px}}.topbar{{height:60px}}.top-right .live{{display:none}}main{{padding-top:25px}}.hero{{align-items:flex-start;flex-direction:column}}.safety{{max-width:none}}.scenario-grid{{grid-template-columns:1fr}}.metrics{{gap:9px}}.metric-card{{padding:13px;min-height:105px}}.metric-card strong{{font-size:24px}}.section-head{{align-items:flex-start;flex-direction:column}}.detail-grid{{grid-template-columns:1fr}}dl{{grid-template-columns:105px 1fr}}}}
@media(prefers-reduced-motion:reduce){{html{{scroll-behavior:auto}}}}
</style></head>
<body><header><div class="shell topbar"><a class="brand" href="#"><span class="brand-mark">RT</span><span>PROJECT AI <span class="muted">/ RED TEAM</span></span></a>
<nav class="nav" aria-label="Dashboard sections"><a href="#scenarios">Scenarios</a><a href="#assistant">Assistant</a><a href="#robustness">Robustness</a><a href="#evidence">Evidence</a></nav>
<div class="top-right"><span class="live">LOCAL LAB</span><button class="button" onclick="location.reload()">Refresh</button></div></div></header>
<main class="shell"><section class="hero"><div><p class="eyebrow">Controlled security experimentation</p><h1>Red Team Laboratory</h1>
<p class="subhead">A reproducible, simulation-only view of scenario selection, tabular robustness checks, and collected evidence. No network activity is performed.</p></div>
<div class="safety"><strong>SAFETY BOUNDARY</strong><br>Local synthetic fixtures and read-only CSV replay. All response decisions remain simulated and require human review.</div></section>
<section class="grid metrics" aria-label="Experiment overview">
{metric_card("Dataset sample", total_rows, f"UNSW-NB15 ({profile.get('raw_row_count', total_rows)} raw)", "blue")}
{metric_card("AI vs rule F1", f"{held_out.get('ai_metrics', {}).get('f1', 0):.2f} vs {held_out.get('rule_metrics', {}).get('f1', 0):.2f}", f"{held_out.get('test_count', 0)} held-out cases", "cyan")}
{metric_card("Recall before → attack", f"{before.get('recall', 0):.2f} → {after.get('recall', 0):.2f}", f"Defended: {after_defense.get('recall', 0):.2f}", "amber")}
{metric_card("ART evasion rate", f"{percent(robustness.get('evasion_rate', 0)):.1f}%", f"{robustness.get('evaded_attack_samples', 0)} evaded flows", "red")}
</section>
<section id="scenarios" class="section"><div class="section-head"><div><h2>Authorized scenarios</h2><p class="section-note">Scenario cards describe the hypothesis, fixture, safety boundary, and evidence.</p></div></div>
<div class="grid scenario-grid">{"".join(scenario_cards) or '<p class="empty">Run py -m src.cli demo to generate scenario evidence.</p>'}</div></section>
<section id="assistant" class="section"><div class="section-head"><div><h2>AI assistant evaluation</h2><p class="section-note">{escape(method.get("type", "Method details not available"))}</p></div></div>
<div class="panel table-wrap"><table><thead><tr><th>Weighted recommendation</th><th>Rule baseline</th><th>Score</th><th>Reason</th><th>Agreement</th></tr></thead>
<tbody>{"".join(recommendation_rows) or '<tr><td colspan="5">No comparison results yet.</td></tr>'}</tbody></table>
<div class="callout"><strong>Interpretation:</strong> {escape(method.get("evaluation", "Agreement is not accuracy."))}</div></div></section>
<section id="robustness" class="section"><div class="section-head"><div><h2>Robustness experiment</h2><p class="section-note">{escape(robustness.get("framework", "ART"))} · Target: {escape(robustness.get("target_model", "ML Detector"))}</p></div></div>
<div class="grid two-col"><article class="panel"><h3>Detection metrics (Before → Attack → E5 Defense)</h3><div class="table-wrap"><table><thead><tr><th>Metric</th><th>Before</th><th>After Attack</th><th>E5 (Adv)</th><th>E5 (Clean)</th><th>Defense scale</th></tr></thead><tbody>{metrics}</tbody></table></div>
<div class="callout result"><strong>Observed:</strong> {escape(summary.get("result", "No summary available."))}</div>
<div class="callout"><strong>Important limitation:</strong> {escape(robustness.get("constraint", "Feature-level values are illustrative."))}</div></article>
<article class="panel"><h3>Fixture profile</h3><p>{escape(profile.get("source", "Fixture unavailable"))} · {escape(profile.get("row_count", 0))} rows</p>
<div class="balance" role="img" aria-label="Class balance: {normal_count} normal-like, {suspicious_count} suspicious-like"><span style="width:{normal_width:.1f}%"></span><b style="width:{100-normal_width:.1f}%"></b></div>
<div class="legend"><span><i class="normal"></i>Normal-like {normal_count}</span><span><i class="sus"></i>Suspicious-like {suspicious_count}</span></div>
<div class="stat-pair"><div><b>{escape(robustness.get("before", {}).get("fn", 0))} → {escape(robustness.get("after", {}).get("fn", 0))}</b><small>False negatives</small></div>
<div><b>{escape(robustness.get("before", {}).get("fp", 0))} → {escape(robustness.get("after", {}).get("fp", 0))}</b><small>False positives</small></div></div>
<details style="margin-top:16px"><summary>Feature dictionary & data caveats</summary><ul>{"".join(f"<li><b>{escape(name)}</b>: {escape(description)}</li>" for name, description in profile.get("features", {}).items())}</ul>
<ul>{"".join(f"<li>{escape(value)}</li>" for value in profile.get("limitations", []))}</ul></details></article></div>
<div class="panel" style="margin-top:16px"><h3>Controlled feature perturbations</h3><p>{escape(robustness.get("method", {}).get("note", ""))}</p>
{"".join(perturbation_rows) or '<p class="empty">No perturbation cases available.</p>'}</div>
<p class="section-note">{escape(summary.get("interpretation", ""))}</p></section>
<section id="evidence" class="section"><div class="section-head"><div><h2>Audit evidence</h2><p class="section-note">Latest 20 events from the local JSON Lines audit log.</p></div>
<input id="audit-filter" class="audit-search" type="search" placeholder="Filter audit events" aria-label="Filter audit events"></div>
<div class="panel table-wrap"><table id="audit-table"><thead><tr><th>UTC timestamp</th><th>Event</th><th>Human decision</th><th>Result</th></tr></thead>
<tbody>{"".join(audit_rows) or '<tr><td colspan="4">No audit records yet; run the demo to create evidence.</td></tr>'}</tbody></table></div></section>
<p class="section-note" style="margin-top:22px">Report generated: {escape(report.get("generated_at", "not generated"))} · <a href="/api/report">Download report JSON</a></p>
</main><footer><div class="shell">Project AI · Red Team demonstration · Bind address 127.0.0.1 · Actions simulated only</div></footer>
<script>document.getElementById('audit-filter').addEventListener('input',function(){{const q=this.value.toLowerCase();document.querySelectorAll('#audit-table tbody tr').forEach(function(row){{row.hidden=!row.textContent.toLowerCase().includes(q)}})}});</script>
</body></html>"""


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/api/report":
            body = json.dumps(load_json("red_team_report.json")).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
        elif path == "/":
            audit_path = OUTPUT / "audit.jsonl"
            audit_events = []
            if audit_path.exists():
                audit_events = [
                    json.loads(line)
                    for line in audit_path.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
            body = render_dashboard(load_json("red_team_report.json"), audit_events).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
        else:
            self.send_error(404)
            return
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args):
        return


def main() -> None:
    if not (OUTPUT / "red_team_report.json").exists():
        from .cli import demo
        demo()
    server = ThreadingHTTPServer(("127.0.0.1", 8080), Handler)
    print("Red Team dashboard: http://127.0.0.1:8080")
    server.serve_forever()


if __name__ == "__main__":
    main()
