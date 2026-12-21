# Scenario Sheet: RT-A1-FAILED-LOGINS

**Name:** Simulated failed-login burst  
**Recorded at (UTC):** 2026-12-11T14:26:37.524896+00:00  
**Safety perimeter:** Synthetic in-memory events only (max 100 events per run)  
**Human validation:** simulation only

## Hypothesis
Repeated synthetic failed logins from an isolated lab source indicate a brute-force pattern.

## Context
Local synthetic event generator; no real credentials, accounts, or network sockets.

## Expected Events
- multiple 401-equivalent authentication failures
- rising failed-login rate above 0.25
- bounded single-source identifier (LAB-SYNTH-ONLY)

## Observed Evidence
- Recorded event count: `100`
- SHA-256 digest: `f34051795ef952cd2346d464dbf0d446da5e8420833e4fbfbde3d46a107c8519`
- generated trace
- timestamped event count
- SHA-256 event digest

## Limitations
- Synthetic pattern only; not evidence of a real attacker
- No network traffic or real account access performed

## Observed Metrics
- Failed logins: `100/100` (rate `1.0`, above the 0.25 hypothesis threshold)
- Single source: `LAB-SYNTH-ONLY`; one event per second; `network_action=none` for all events

## Blue Team Response (R1 → R3)
- Blue run: `blue teaming/output/handoff/20261220T214818819742Z` (log replay through the Blue SOAR pipeline, simulation only)
- Detected: **yes**: first alert `SYN-LOGIN-0005` (5th event), 4 s after the first event (trace timestamps)
- Playbook: `PB-01-BRUTE-FORCE`
- Conclusion: hypothesis confirmed; detection after 5 failures is consistent with a brute-force rule
