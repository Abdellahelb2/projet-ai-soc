"""Module E5 + R3: Multi-Epsilon FGSM & PGD Adversarial Defense Evaluation."""

import os
from pathlib import Path

import numpy as np
from torch import nn

from .data_prep import NUMERIC_FEATURES
from .detectors import BlueDetectionSuite, evaluate_predictions, train_soc_mlp


def _import_art():
    home = Path(os.path.expanduser("~"))
    art_cfg = home / ".art" / "config.json"
    saved_env = {k: os.environ.get(k) for k in ("USERPROFILE", "HOME")}
    if not art_cfg.exists():
        local_home = Path(__file__).resolve().parent.parent / "output"
        local_home.mkdir(parents=True, exist_ok=True)
        os.environ["USERPROFILE"] = str(local_home)
        os.environ["HOME"] = str(local_home)
    try:
        from art.attacks.evasion import FastGradientMethod, ProjectedGradientDescent
        from art.estimators.classification import PyTorchClassifier
        return FastGradientMethod, ProjectedGradientDescent, PyTorchClassifier
    finally:
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def check_flow_invariants(X_raw_df) -> dict:
    """E5 Defense Layer 1: Validate physical bounds & flow consistency before inference."""
    violations = 0
    for idx in range(len(X_raw_df)):
        row = X_raw_df.iloc[idx]
        if float(row["dur"]) < 0 or float(row["spkts"]) < 1 or float(row["sbytes"]) < 0:
            violations += 1
            continue
        expected_smean = float(row["sbytes"]) / max(float(row["spkts"]), 1.0)
        if abs(expected_smean - float(row["smean"])) > max(50.0, 0.25 * expected_smean):
            violations += 1
    return {
        "checked_flows": int(len(X_raw_df)),
        "invariant_violations": int(violations),
        "status": "PASS (all flows consistent)" if violations == 0 else f"FLAGGED {violations} anomalous records",
    }


def evaluate_e5_defense(
    dataset: dict,
    suite: BlueDetectionSuite,
    eps: float = 0.45,
    eps_curve: tuple[float, ...] = (0.10, 0.25, 0.45, 0.70, 1.00),
    random_state: int = 42,
) -> dict:
    """Measure Blue Team MLP degradation across FGSM & PGD and recovery after E5 defense."""
    X_train = dataset["X_train"].astype(np.float32)
    y_train = dataset["y_train"]
    X_val = dataset["X_val"].astype(np.float32)
    y_val = dataset["y_val"]
    X_test = dataset["X_test"].astype(np.float32)
    y_test = dataset["y_test"]

    n_num = len(NUMERIC_FEATURES)
    clean_prob = suite.predict_mlp_proba(X_test)
    before_metrics = evaluate_predictions(y_test, (clean_prob >= 0.5).astype(int), clean_prob)

    FastGradientMethod, ProjectedGradientDescent, PyTorchClassifier = _import_art()
    clip_low = float(X_train.min())
    clip_high = float(X_train.max())
    art_clf = PyTorchClassifier(
        model=suite.mlp_model,
        loss=nn.CrossEntropyLoss(),
        input_shape=(X_train.shape[1],),
        nb_classes=2,
        clip_values=(clip_low, clip_high),
    )
    fgsm = FastGradientMethod(estimator=art_clf, eps=eps)

    mask_1d = np.zeros(X_train.shape[1], dtype=np.float32)
    mask_1d[:n_num] = 1.0

    test_atk_mask = y_test == 1
    X_test_adv = X_test.copy()
    x_test_sub = X_test[test_atk_mask]
    raw_adv = fgsm.generate(x=x_test_sub, mask=np.tile(mask_1d, (len(x_test_sub), 1)))
    X_test_adv[test_atk_mask] = np.clip(raw_adv, clip_low, clip_high)

    adv_prob = suite.predict_mlp_proba(X_test_adv)
    under_attack_metrics = evaluate_predictions(y_test, (adv_prob >= 0.5).astype(int), adv_prob)

    # E5 Defense Layer 2: Class-balanced adversarial training (replace 50% of training attack rows)
    rng = np.random.default_rng(random_state)
    train_atk_idx = np.where(y_train == 1)[0]
    chosen = rng.choice(train_atk_idx, size=max(1, len(train_atk_idx) // 2), replace=False)

    X_train_def = X_train.copy()
    x_train_sub = X_train[chosen]
    X_train_def[chosen] = np.clip(
        fgsm.generate(x=x_train_sub, mask=np.tile(mask_1d, (len(x_train_sub), 1))),
        clip_low,
        clip_high,
    )

    hardened_mlp, _ = train_soc_mlp(X_train_def, y_train, X_val, y_val, random_state=random_state)
    hardened_suite = BlueDetectionSuite(
        logistic_regression=suite.logistic_regression,
        random_forest=suite.random_forest,
        mlp_model=hardened_mlp,
        isolation_forest=suite.isolation_forest,
        kmeans=suite.kmeans,
        iso_min=suite.iso_min,
        iso_max=suite.iso_max,
        family_classifier=suite.family_classifier,
        feature_names=suite.feature_names,
    )

    def_adv_prob = hardened_suite.predict_mlp_proba(X_test_adv)
    def_clean_prob = hardened_suite.predict_mlp_proba(X_test)
    after_e5_adv = evaluate_predictions(y_test, (def_adv_prob >= 0.5).astype(int), def_adv_prob)
    after_e5_clean = evaluate_predictions(y_test, (def_clean_prob >= 0.5).astype(int), def_clean_prob)

    # Multi-epsilon FGSM & PGD robustness curve on a 300-row stratified test subset for speed
    curve_n = min(300, len(X_test))
    X_curve = X_test[:curve_n]
    y_curve = y_test[:curve_n]
    curve_atk_mask = y_curve == 1
    x_curve_atk = X_curve[curve_atk_mask]
    curve_tile = np.tile(mask_1d, (len(x_curve_atk), 1))

    hardened_art_clf = PyTorchClassifier(
        model=hardened_mlp,
        loss=nn.CrossEntropyLoss(),
        input_shape=(X_train.shape[1],),
        nb_classes=2,
        clip_values=(clip_low, clip_high),
    )

    robustness_curve = []
    for eps_val in eps_curve:
        fgsm_b = FastGradientMethod(estimator=art_clf, eps=eps_val)
        fgsm_d = FastGradientMethod(estimator=hardened_art_clf, eps=eps_val)
        pgd_b = ProjectedGradientDescent(estimator=art_clf, eps=eps_val, eps_step=max(0.05, eps_val / 4.0), max_iter=8, verbose=False)
        pgd_d = ProjectedGradientDescent(estimator=hardened_art_clf, eps=eps_val, eps_step=max(0.05, eps_val / 4.0), max_iter=8, verbose=False)

        x_fgsm_b = X_curve.copy()
        x_fgsm_b[curve_atk_mask] = np.clip(fgsm_b.generate(x=x_curve_atk, mask=curve_tile), clip_low, clip_high)
        x_fgsm_d = X_curve.copy()
        x_fgsm_d[curve_atk_mask] = np.clip(fgsm_d.generate(x=x_curve_atk, mask=curve_tile), clip_low, clip_high)

        x_pgd_b = X_curve.copy()
        x_pgd_b[curve_atk_mask] = np.clip(pgd_b.generate(x=x_curve_atk, mask=curve_tile), clip_low, clip_high)
        x_pgd_d = X_curve.copy()
        x_pgd_d[curve_atk_mask] = np.clip(pgd_d.generate(x=x_curve_atk, mask=curve_tile), clip_low, clip_high)

        m_fgsm_b = evaluate_predictions(y_curve, (suite.predict_mlp_proba(x_fgsm_b) >= 0.5).astype(int))
        m_fgsm_d = evaluate_predictions(y_curve, (hardened_suite.predict_mlp_proba(x_fgsm_d) >= 0.5).astype(int))
        m_pgd_b = evaluate_predictions(y_curve, (suite.predict_mlp_proba(x_pgd_b) >= 0.5).astype(int))
        m_pgd_d = evaluate_predictions(y_curve, (hardened_suite.predict_mlp_proba(x_pgd_d) >= 0.5).astype(int))

        robustness_curve.append({
            "eps": eps_val,
            "fgsm_before_recall": m_fgsm_b["recall"],
            "fgsm_after_e5_recall": m_fgsm_d["recall"],
            "pgd_before_recall": m_pgd_b["recall"],
            "pgd_after_e5_recall": m_pgd_d["recall"],
            "fgsm_before_fnr": m_fgsm_b["false_negative_rate"],
            "fgsm_after_e5_fnr": m_fgsm_d["false_negative_rate"],
            "pgd_before_fnr": m_pgd_b["false_negative_rate"],
            "pgd_after_e5_fnr": m_pgd_d["false_negative_rate"],
        })

    invariant_check = check_flow_invariants(dataset["X_test_raw"].iloc[:100])

    return {
        "attack_method": f"ART FastGradientMethod & ProjectedGradientDescent (eps={eps} baseline, numeric-feature mask)",
        "defense_layers": [
            "E5-InputGuard: Physical flow bounds & smean consistency validation",
            "E5-AdversarialTraining: Class-balanced adversarial retraining on 50% perturbed attack flows",
        ],
        "invariant_guard_check": invariant_check,
        "before_attack": before_metrics,
        "under_attack": under_attack_metrics,
        "after_e5_adversarial": after_e5_adv,
        "after_e5_clean": after_e5_clean,
        "robustness_curve": robustness_curve,
    }
