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
