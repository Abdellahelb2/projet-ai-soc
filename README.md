# Red Team - AI Cybersecurity Laboratory

This repository implements a complete, reproducible **Red Team** laboratory for the EMSI *AI-Powered Red Team & Blue Team* project (`Projet-AI.docx`). It operates strictly on synthetic local events and read-only replay of the public **UNSW-NB15** benchmark dataset (`data/UNSW_NB15_testing-set.csv`).

## Implemented Requirements

| ID | Implementation |
|---|---|
| A1 | Two documented authorized scenarios: simulated failed-login burst (`RT-A1-FAILED-LOGINS`) and read-only UNSW-NB15 anomalous traffic replay (`RT-A1-ANOMALOUS-TRACE`) |
| A2 | `scikit-learn` `LogisticRegression` (`StandardScaler` pipeline) trained to classify scenario observations with feature-contribution explanations |
| A3 | Machine-readable JSON and Markdown scenario evidence sheets (`output/scenarios/*.json`, `output/scenarios/*.md`) |
| A4 | Quantitative comparison of the ML assistant against a deterministic manual threshold rule (`failed_login_rate >= 0.25`) on a held-out test split |
| E1–E3 | Real `log1p`-normalized `PyTorch` MLP + `LogisticRegression` + `RandomForestClassifier` detectors trained leak-free on UNSW-NB15, attacked with domain bounds, integer rounding, and recomputed physical flow invariants (`smean`, `dmean`, `rate`, `sload`, `dload`) |
| E4 | Before / After-Attack / After-Defense metrics (both adversarial and clean test splits): Recall, False-Negative Rate, Precision, F1, and ART Evasion Rate |
| E6 | **Adversarial Robustness Toolbox (ART)** `FastGradientMethod` (FGSM) via `PyTorchClassifier` |
| R3 | Class-balanced simulated Blue Team E5 adversarial training loop demonstrating recovery under attack without degrading clean accuracy |
| 7.7 | PyTorch MLP second-framework mini-example (`py -m src.cli pytorch-mini`) trained and evaluated on normalized UNSW-NB15 splits |

## Safety Boundary

- No network scan, exploit, credential attack, or real infrastructure integration is included.
- Scenario 1 uses bounded in-memory synthetic failed-login events (`network_action: "none"`).
- Scenario 2 replays a read-only stratified slice of `data/UNSW_NB15_testing-set.csv`.
- All response decisions remain simulated and require human review.
- The dashboard and API bind to `127.0.0.1:8080` only.

## Quick Start

From a fresh clone, download `UNSW_NB15_testing-set.csv` from the [official UNSW-NB15 dataset page](https://research.unsw.edu.au/projects/unsw-nb15-dataset) and place it in `data/`. Run the commands below from the repository root. The [Blue Team README](blue%20teaming/README.md) covers the SOC dashboard and trace replay.

For the supplied R1 handoff, see [Blue Team R1–R3](blue%20teaming/README.md#remise-red--blue-r1r3). For the five-round evaluation, see the [R3 defensive evaluation summary](docs/bilan-defensif-r3.md). The three evidence sheets, their replay files, and the original Red results are under `data/red_handoff/`.

```powershell
py -m pip install -r requirements.txt
py -m unittest discover -s tests -v
py -m src.cli demo
py -m src.cli pytorch-mini
py -m src.dashboard
```

Open `http://127.0.0.1:8080`.

## Project Structure

- `src/dataset.py` — UNSW-NB15 leak-free loader, deduplication, feature dictionary, and trace slicer
- `src/scenarios.py` — A1/A3 scenario definitions and JSON + Markdown evidence sheet writers
- `src/assistant.py` — A2/A4 `scikit-learn` scenario assistant and manual-rule comparison
- `src/trace_collector.py` — synthetic failed-login generator, CSV replay, and JSONL audit logger
- `src/model_adapter.py` — E1 UNSW-NB15 ML detectors (`LogisticRegression`, `RandomForest`) + replaceable `predict_label` contract
- `src/adversarial.py` — E2–E4/E6 ART FGSM attack, physical flow-invariant constraints, and simulated E5 defense loop
- `src/pytorch_mini.py` — Section 7.7 PyTorch MLP mini-example on UNSW-NB15
- `src/dashboard.py` — local dark-mode dashboard and `/api/report` endpoint
- `tests/test_red_team.py` — unit tests covering safety bounds, ML assistant, ART attacks, and flow invariants
