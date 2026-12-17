# Red Team Experiment Guide

## 1. Controlled Experiment Scope
- **Scenario 1 (`RT-A1-FAILED-LOGINS`):** Generates up to 100 synthetic failed-login events in memory (`network_action="none"`).
- **Scenario 2 (`RT-A1-ANOMALOUS-TRACE`):** Replays a stratified 100-flow slice from `data/UNSW_NB15_testing-set.csv` (82,332 raw flows across `Normal`, `Generic`, `Exploits`, `Fuzzers`, `DoS`, `Reconnaissance`, `Analysis`, `Backdoor`, `Shellcode`, and `Worms`).

## 2. Reproduce
```powershell
py -m unittest discover -s tests -v
py -m src.cli demo
py -m src.cli pytorch-mini
py -m src.dashboard
```

## 3. Data Quality & Leakage Prevention (B4/B5)
- Drops `id` and `attack_cat` from model inputs.
- Deduplicates exact feature+label rows before splitting.
- Splits 70% train / 30% test with `stratify=y` and fits `StandardScaler` strictly on the training set.

## 4. Adversarial Protocol (E1–E4, E6, R3)
- **Target Model (E1):** 2-hidden-layer `PyTorch` MLP trained on 19 `log1p`-scaled, `StandardScaler`-normalized UNSW-NB15 features (with `RandomForestClassifier` and `LogisticRegression` reported as clean references).
- **Attack (E6):** ART `FastGradientMethod` (`eps=0.45` in `log1p`-standardized space) via `PyTorchClassifier`, applied exclusively to attack flows (`label == 1`) in the held-out test set.
- **Physical Tabular Constraints (E3):** After `expm1` inverse-transformation back to network units, `enforce_unsw_constraints` clamps values to training min/max bounds, rounds integer counts (`spkts`, `dpkts`, `sbytes`, `dbytes`, `sttl`, `dttl`, `ct_*`), and recomputes derived invariants (`smean`, `dmean`, `rate`, `sload`, `dload`).
- **Balanced Defense Loop (E5/R3):** Replaces 50% of training attack rows with constrained adversarial variants (preserving exact class balance) and re-evaluates on both the adversarial and clean test sets to verify robustness recovery without degrading clean accuracy.
