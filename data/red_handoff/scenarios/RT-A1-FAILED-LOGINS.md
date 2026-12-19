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
