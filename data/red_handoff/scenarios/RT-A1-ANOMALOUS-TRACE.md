# Scenario Sheet: RT-A1-ANOMALOUS-TRACE

**Name:** Replayed UNSW-NB15 anomalous traffic trace  
**Recorded at (UTC):** 2026-12-11T14:26:37.528300+00:00  
**Safety perimeter:** Read-only data replay from data/UNSW_NB15_testing-set.csv  
**Human validation:** read-only replay

## Hypothesis
Replayed UNSW-NB15 network flows containing Reconnaissance, DoS, and Exploits exhibit distinct rate/TTL/connection signatures.

## Context
Read-only stratified slice from public benchmark data/UNSW_NB15_testing-set.csv.

## Expected Events
- elevated packet rate or state-TTL anomaly
- known attack categories (Generic, Exploits, DoS, Reconnaissance)
- reproducible SHA-256 source digest

## Observed Evidence
- Recorded event count: `100`
- SHA-256 digest: `734fe6642edf758f7c94d7d9149426b49d202fe8e7bf0bef47392489c3c0a559`
- UNSW-NB15 source CSV
- stratified replay log
- feature & category snapshot

## Limitations
- Offline benchmark replay; timing is not live telemetry
- Benchmark labels do not replace analyst validation in production

## Observed Metrics
- Flows: `55` attacks / `45` normal
- Attack categories: Generic 23, Exploits 11, Fuzzers 7, Reconnaissance 7, DoS 4, Shellcode 2, Analysis 1

## Blue Team Response (R1 → R3)
- Blue run: `blue teaming/output/handoff/20261220T214818819742Z` (detector `e5_detector`, threshold `0.6364`, simulation only)
- Detected: **yes**: first true positive 49 ms after replay start (local replay time, not live telemetry)
- Playbook: `PB-04-RECON-TRIAGE`
- Per-flow result: 49/55 attacks detected (recall `0.8909`), 2 false positives on 45 normal flows, ROC-AUC `0.9863`
- Missed attacks by category: 3 Reconnaissance, 3 Fuzzers.
