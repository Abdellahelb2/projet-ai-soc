"""Render the offline SOC workspace without requiring a local web server."""
import json
from pathlib import Path
from string import Template


def write_summary(output, report):
    with (output / "soar_audit.jsonl").open(encoding="utf-8") as stream:
        audit = [json.loads(line) for line in stream if line.strip()]
    payload = json.dumps({"report": report, "audit": audit}).replace("<", r"\u003c")
    source = Path(__file__)
    template = Template(source.with_suffix(".html").read_text(encoding="utf-8"))
    page = template.substitute(
        css=source.with_name("dashboard.css").read_text(encoding="utf-8"),
        data=payload,
        script=source.with_suffix(".js").read_text(encoding="utf-8"),
    )
    (output / "index.html").write_text(page, encoding="utf-8")
