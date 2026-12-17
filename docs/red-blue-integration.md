# Red Team ↔ Blue Team Integration Guide

This diagram summarizes how the **Red Team** and **Blue Team** binômes connect according to `Projet-AI.docx` (Modules A–E, rules R1–R3, and the 5-step Section 9 final demonstration).

## End-to-End Architecture & Handoffs

```mermaid
flowchart TD
    subgraph RED["Red Team Binome (Already Built in This Repo)"]
        R_DATA["UNSW-NB15 & Synthetic Events\n(src/dataset.py, src/trace_collector.py)"]
        R_SCEN["A1/A3: 2 Scenarios & JSON/MD Sheets\n(RT-A1-FAILED-LOGINS, RT-A1-ANOMALOUS-TRACE)"]
        R_ASST["A2/A4: ML Scenario Assistant vs Rule\n(src/assistant.py)"]
        R_ATK["E1-E4/E6: ART FGSM + Flow Invariants\n(src/adversarial.py)"]
        R_MINI["7.7 Second Framework Mini-Example\n(src/pytorch_mini.py)"]
    end

    subgraph BLUE["Blue Team Binome (What Blue Needs to Build)"]
        B_PREP["Module B (B1-B5): Data Prep Pipeline\n(Train/Val/Test split, train-only scaler, no leakage)"]
        B_DET["Module C: Detectors\n(LogReg + RandomForest + K-Means/IsoForest + TensorFlow MLP)"]
        B_RL["7.6 Mini-RL Triage Agent\n(Q-learning: ignorer / analyser / escalader)"]
        B_SOAR["Module D (D1-D5): 2 Simulated SOAR Playbooks\n(1: Brute-force Login, 2: Network Anomaly + Audit Log)"]
        B_DEF["Module E5: Adversarial Defense\n(Input validation / Invariant check / Adversarial training)"]
    end

    subgraph DEMO["Joint Integration & Section 9 Final Demo"]
        D_ADAPT["Shared Model Adapter\n(src/model_adapter.py)"]
        D_DASH["Unified Dashboard & Audit Log\n(127.0.0.1:8080 + output/audit.jsonl)"]
    end

    R_DATA -->|"R1/R2: Unseen test traces & feature schema\n(never used in Blue training)"| B_PREP
    R_SCEN -->|"R1: Scenario triggers"| B_DET
    B_PREP --> B_DET
    B_DET -->|"Alerts & scores"| B_RL
    B_RL -->|"Triage decision"| B_SOAR
    B_DET -->|"Handoff 2: Initial trained model"| D_ADAPT
    D_ADAPT -->|"Target for ART evasion"| R_ATK
    R_ATK -->|"Degradation report (Recall / FNR / F1 drop)"| B_DEF
    B_DEF -->|"R3: Hardened model back to adapter"| D_ADAPT
    B_SOAR --> D_DASH
    R_ATK --> D_DASH
    R_ASST --> D_DASH
```

## Quick Checklist for the Group Meeting

### What Red Team Gives Blue Team (Ready Now)
1. **Shared Feature Schema & Split (`src/dataset.py`):** 19 `UNSW_FEATURES` from `data/UNSW_NB15_testing-set.csv` with `random_state=42` so both teams align on columns and avoid train/test leakage (**R2 / B5**).
2. **Scenario Artifacts (`output/scenarios/`):** `RT-A1-FAILED-LOGINS.json` and `RT-A1-ANOMALOUS-TRACE.json` to trigger Blue Team's two SOAR playbooks (**R1**).
3. **Adversarial Attack Harness (`src/adversarial.py`):** Ready to test any Blue detector plugged into `src/model_adapter.py` using ART + UNSW-NB15 physical flow invariants (**E1–E4, E6**).

### What Blue Team Must Provide for Integration
1. **Module B & C Detectors:** Cleaned pipeline (`B1–B5`), `LogisticRegression` + `RandomForest`, `K-Means` or `Isolation Forest`, and main **MLP in TensorFlow/Keras** (so Red's `src/pytorch_mini.py` covers Section 7.7's second framework).
2. **Module D & 7.6 SOAR + Mini-RL:** Two simulated playbooks matching Red's two scenarios (`failed logins` + `anomalous traffic`) + Q-learning triage (`ignorer` / `analyser` / `escalader`), writing timestamped human-validated decisions to `audit.jsonl`.
3. **Module E5 Defense:** A hardened detector (e.g., input invariant checks + adversarial training) exposed via the same `predict` / `predict_label` interface in `src/model_adapter.py` so Red Team can complete the **R3** re-attack loop.
