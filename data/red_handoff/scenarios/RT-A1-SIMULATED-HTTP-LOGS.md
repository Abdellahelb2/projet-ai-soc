# Scenario Sheet: RT-A1-SIMULATED-HTTP-LOGS

**Name:** Simulated HTTP access-log anomaly trace  
**Recorded at (UTC):** 2026-12-11T14:26:37.535121+00:00  
**Safety perimeter:** Synthetic in-memory HTTP log records only (max 100 events per run; network_action=none)  
**Human validation:** simulation only

## Hypothesis
Elevated 401/403/404 status rates across simulated web endpoints indicate automated probing patterns.

## Context
Local synthetic HTTP access-log generator for Blue Team ingestion; no live web requests or sockets.

## Expected Events
- elevated 401/403/404 HTTP error rate
- repeated requests to sensitive paths (/login, /admin)
- bounded single-source identifier (LAB-SYNTH-ONLY)

## Observed Evidence
- Recorded event count: `100`
- SHA-256 digest: `0ea9c6ae94239bb69555a49f72688516028dabc9daec66d0ae77e8fc214ddb59`
- generated JSONL HTTP access log
- timestamped event count
- SHA-256 event digest

## Limitations
- Synthetic log pattern only; no live HTTP server or website contacted
- Status codes and paths are simulated for Blue Team triage testing
