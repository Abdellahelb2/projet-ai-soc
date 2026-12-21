# Blue Team - AI SOC Simulator & SOAR

## Remise Red → Blue R1–R3

La commande historique `handoff` reproduit la remise R3 v1 à partir des preuves archivées dans `../data/red_handoff/`. Pour les nouvelles mesures, utiliser la [remise Blue Team v2](#remise-blue-team-v2). Pour reproduire la v1, installer les dépendances et placer le CSV UNSW-NB15 de test dans `../data/`, puis lancer la commande depuis ce dossier.

```powershell
python -m src.cli handoff
```

La commande réutilise `../src/dataset.py` avec 6 000 lignes, une partition de test à 30 % et la graine 42. Les 1 800 lignes de test sont conservées dans leur ordre d’origine. Les vecteurs identiques à des flux de rejeu ou de test sont retirés de la partition de développement avant de réserver 20 % du reste à la validation. Le scaler et les modèles sont ajustés sur l’entraînement uniquement. Le CSV doit correspondre au SHA-256 de la fiche réseau.

La version utilisée pour le rejeu fourni correspond à cette [copie du CSV UNSW-NB15 vérifiée par SHA-256](https://github.com/Nir-J/ML-Projects/blob/master/UNSW-Network_Packet_Classification/UNSW_NB15_testing-set.csv).

Chaque exécution crée un dossier horodaté sous `output/handoff/`, avec les fichiers suivants.

| Fichier | Contenu |
| --- | --- |
| `blue_mlp.keras` | MLP principal TensorFlow avec 19 entrées. |
| `e5_detector.keras` | MLP TensorFlow défendu, avec neutralisation de `sttl` et `ct_state_ttl` intégrée au modèle. |
| `scaler.joblib` | StandardScaler commun aux deux modèles. |
| `blue_handoff_report.json` | Métriques de test, ablation du RandomForest et résultat des trois scénarios. |
| `soar_audit.jsonl` | Playbooks et décisions de triage simulés pour les alertes du rejeu. |

```python
from pathlib import Path
from src.handoff_model import HandoffDetector

detector = HandoffDetector.load(Path("output/handoff/<exécution>"))
labels = detector.predict(X)
attack_probabilities = detector.predict_proba(X)
```

`X` est une matrice de valeurs brutes dans l’ordre de `UNSW_FEATURES`, ou un DataFrame dont les 19 colonnes portent leurs noms UNSW-NB15. `predict_proba` renvoie une probabilité d’attaque par ligne. `predict` applique le seuil de 0,50 et renvoie des entiers 0 ou 1.

Les connexions et logs HTTP sont détectés par fenêtre de 60 secondes, après cinq événements suspects parmi les dix dernières observations d’une même source et cible. Le délai correspond à la chronologie des logs. Les flux UNSW utilisent le MLP E5 et le délai jusqu’au premier vrai positif est mesuré pendant le rejeu local. Le CSV synthétique de synthèse est évalué à part avec un seuil de 0,25 sur les taux d’échecs de connexion et d’erreurs HTTP. Les réactions SOAR sont simulées.

Le reste de ce document décrit les commandes explicites `demo` et `red-replay` du simulateur historique.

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

## Live SOC workspace

From the Blue Team directory, with the handoff dependencies installed and a completed handoff run, start the local simulation with `python -m src.live_soc --port 8793`. Open http://127.0.0.1:8793/ in one tab. Use `--run output/handoff/<run-id>` to select an older trusted run.

**Start stream** scores five held-out UNSW-NB15 flows per cycle. **Pause stream** stops scheduling batches. **+ 10 flows** processes one batch. Streaming stops when the tab closes or all test rows for the selected run have been scored. Reloading resumes at the saved position with streaming paused.

**Approve** records simulated containment. **Reject** marks a false positive. Decisions are final for that run and do not affect network traffic. The server appends flows and decisions to `live_audit.jsonl` alongside the original report. The audit download includes both journals. The scenario and model tables describe the original run.
## Remise Blue Team v2

Télécharger les [deux fichiers officiels UNSW-NB15](https://research.unsw.edu.au/projects/unsw-nb15-dataset) et placer `UNSW_NB15_training-set.csv` (175 341 flux) et `UNSW_NB15_testing-set.csv` (82 332 flux) dans le dossier `data/` du dépôt. Depuis `blue teaming`, avec les dépendances installées, lancer les commandes suivantes.

```powershell
python -m src.cli handoff-v2
python -m src.live_soc --port 8794
```

Ouvrir http://127.0.0.1:8794/. Le serveur sélectionne la dernière exécution complète. Utiliser `--run output/handoff/<exécution>` pour revenir à une session précise. La commande `handoff` reste disponible pour la v1.

Le sélecteur **Detector** alterne entre E5 et le Random Forest avec toutes les variables. Les deux modèles analysent les mêmes flux dans le même ordre, avec leurs seuils respectifs. Le tableau **Latest flows compared** affiche les scores et alertes des deux modèles pour chaque flux récent. Les décisions et les journaux du flux sont propres à chaque modèle. Les alertes du rejeu des scénarios restent dans la vue E5. Les nouvelles exécutions enregistrent `random_forest.joblib` avec les autres modèles. Relancer `handoff-v2` pour activer le comparatif sur une ancienne exécution sans ce fichier.

La validation utilise 15 % du fichier d’entraînement officiel, avec stratification et graine 42. Les 149 039 flux d’entraînement restants servent à ajuster le prétraitement et les modèles. Les seuils des classifieurs supervisés maximisent le rappel de validation avec au plus 5 % de faux positifs. L’évaluation finale conserve les 82 332 flux officiels de test dans l’ordre du fichier. Le rapport enregistre le nombre de lignes et le SHA-256 de chaque fichier. Le modèle E5 ignore les deux variables TTL. Son seuil est appliqué au rejeu et au flux simulé.

Pour utiliser des chemins personnalisés, passer `--train-dataset <train.csv> --dataset <test.csv>` à `handoff-v2` et `--dataset <test.csv>` au serveur live. Le test doit correspondre à la copie utilisée pour les preuves de rejeu, vérifiée par SHA-256.

Chaque exécution a son propre journal. Le champ `supplied_training` provient des agrégats de cinq essais du rapport fourni, conservés dans `data/red_handoff/training_v2.json` avec le SHA-256 du fichier source. Ces résultats sont distincts de la mesure locale TensorFlow. Les traces et scénarios communs aux deux versions sont réutilisés.

### Mesures historiques du détecteur E5

L’exécution du 20 décembre 2026 sur le commit `de4abbe` utilisait un redécoupage du seul fichier `testing-set`, avec 15 937 flux réservés à l’évaluation. Le seuil de 0,63645 a donné 4,97 % de faux positifs sur la validation. Sur ce découpage historique, le rappel était de 81,47 % et le taux de faux positifs de 6,04 % (614 faux positifs sur 10 168 flux bénins). Le bilan R3 en cinq tours utilise aussi ce découpage historique.

Le rapport source `data/red_handoff/red_team_v2_report.json` a le SHA-256 indiqué par `source_sha256` dans `training_v2.json`. Les cinq graines et les 24 agrégats des six configurations correspondent exactement. La règle dans `.gitattributes` préserve les octets du rapport lors des opérations Git.
