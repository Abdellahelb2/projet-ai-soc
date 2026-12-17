# Blue Team - AI SOC Simulator & SOAR

This folder contains the standalone **Blue Team** half of the EMSI *AI-Powered Red Team & Blue Team* project (`../Projet-AI.docx`). It ingests `UNSW-NB15` and Red Team's scenario traces (`../output/scenarios/`), runs multi-model detection, triages alerts with a Q-learning agent, executes simulated SOAR playbooks, and defends against ART adversarial attacks.

## Implemented Requirements

| ID | Implementation |
|---|---|
| B1–B5 | Leak-free 60/20/20 Train/Val/Test pipeline on `UNSW_NB15_testing-set.csv` (`SimpleImputer`, `log1p`, `StandardScaler`, `OneHotEncoder` fit strictly on Train) + Red Team trace ingestion |
| C1–C4 | Supervised (`LogisticRegression`, `RandomForestClassifier`), Neural Network (`PyTorch` MLP), Weighted `SOC_Ensemble`, and Unsupervised (`IsolationForest` + `KMeans`) with FN/FP cost analysis & C3 triage-only policy |
| D1–D5 | Priority scoring (`P1-CRITICAL` to `P4-LOW`), two SOAR playbooks (`PB-01-BRUTE-FORCE`, `PB-02-NETWORK-ANOMALY`), simulation-only responses, and timestamped `output/soar_audit.jsonl` |
| 7.6 | Tabular Q-learning Mini-RL triage agent (`18` discrete states, actions `ignorer` / `analyser` / `escalader`) benchmarked against a static rule baseline |
| E5 / R3 | Two-layer defense: `E5-InputGuard` (physical flow invariant validator) + `E5-AdversarialTraining` (class-balanced adversarial retraining against ART FGSM) |

## Quick Start

Follow the [dataset setup](../README.md#quick-start) from the repository root first.

```powershell
cd "blue teaming"
py -m pip install -r requirements.txt
py -m unittest discover -s tests -v
py -m src.cli demo
py -m src.dashboard
```

Open **[http://127.0.0.1:8081](http://127.0.0.1:8081)** (runs alongside Red Team's dashboard on `:8080`).

## Replay the labeled Red network trace

```powershell
py -m src.cli red-replay
```

The command uses the `RT-A1-ANOMALOUS-TRACE` proof in `output/scenarios/` at the repository root and the original UNSW-NB15 CSV. Restore the existing Red Team scenario export or generate it with the Red Team demo described in the root README. The replay checks the source SHA-256 and the order of the exported events, recovers the complete source rows, and holds their feature vectors out of all Blue splits before fitting preprocessing or training. The labels are used to evaluate detections.

Each run writes `red_trace_report.json` and `soar_audit.jsonl` under `output/red_replay/`. The report includes the confusion matrix and the outcome and source row ID of every event. Only flows at or above the ensemble's 0.50 threshold generate replay entries in the simulated SOAR journal. The full `demo` command also includes this replay in the SOC report and dashboard.
