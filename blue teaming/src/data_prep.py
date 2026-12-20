"""Module B (B1-B5): Leak-free data preparation and Red Team trace ingestion."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

BLUE_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = BLUE_ROOT.parent
DEFAULT_UNSW_PATH = WORKSPACE_ROOT / "data" / "UNSW_NB15_testing-set.csv"
DEFAULT_UNSW_TRAIN_PATH = WORKSPACE_ROOT / "data" / "UNSW_NB15_training-set.csv"
RED_SCENARIOS_DIR = WORKSPACE_ROOT / "output" / "scenarios"
RED_NETWORK_SCENARIO_ID = "RT-A1-ANOMALOUS-TRACE"

NUMERIC_FEATURES = (
    "dur",
    "spkts",
    "dpkts",
    "sbytes",
    "dbytes",
    "rate",
    "sttl",
    "dttl",
    "sload",
    "dload",
    "sinpkt",
    "dinpkt",
    "smean",
    "dmean",
    "ct_srv_src",
    "ct_state_ttl",
    "ct_dst_ltm",
    "ct_src_ltm",
    "ct_srv_dst",
)

CATEGORICAL_FEATURES = ("proto", "service", "state")

DATA_DICTIONARY = {
    "proto": "Network transport protocol (tcp, udp, arp, etc.).",
    "service": "Application service (http, dns, ssh, ftp, or '-').",
    "state": "Connection state (FIN, CON, INT, REQ, etc.).",
    "dur": "Flow duration in seconds.",
    "spkts": "Source-to-destination packet count.",
    "dpkts": "Destination-to-source packet count.",
    "sbytes": "Source-to-destination bytes.",
    "dbytes": "Destination-to-source bytes.",
    "rate": "Packets per second.",
    "sttl": "Source TTL.",
    "dttl": "Destination TTL.",
    "sload": "Source bits per second.",
    "dload": "Destination bits per second.",
    "sinpkt": "Source inter-packet arrival time (ms).",
    "dinpkt": "Destination inter-packet arrival time (ms).",
    "smean": "Mean source packet size.",
    "dmean": "Mean destination packet size.",
    "ct_srv_src": "Same service & source connection count (last 100 flows).",
    "ct_state_ttl": "Same state & TTL connection count.",
    "ct_dst_ltm": "Same destination connection count (last 100 flows).",
    "ct_src_ltm": "Same source connection count (last 100 flows).",
    "ct_srv_dst": "Same service & destination connection count (last 100 flows).",
    "label": "Binary target: 0 = Normal, 1 = Attack.",
}


def _log1p_clip(x: np.ndarray) -> np.ndarray:
    return np.log1p(np.maximum(0.0, np.asarray(x, dtype=float)))


def build_preprocessor() -> ColumnTransformer:
    """Create a B3/B4 preprocessing pipeline fit strictly on the training split."""
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("log1p", FunctionTransformer(_log1p_clip, validate=False, feature_names_out="one-to-one")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, list(NUMERIC_FEATURES)),
            ("cat", cat_pipe, list(CATEGORICAL_FEATURES)),
        ],
        remainder="drop",
    )


def _restore_red_network_trace(raw_df: pd.DataFrame, csv_path: Path, scenario: dict) -> pd.DataFrame:
    proof = scenario.get("proof", {})
    events = proof.get("events", [])
    if not events or not all(isinstance(event, dict) and event for event in events):
        raise ValueError("Red network scenario has no valid replay events")
    if hashlib.sha256(csv_path.read_bytes()).hexdigest() != proof.get("hash"):
        raise ValueError("UNSW-NB15 source SHA-256 does not match the Red network trace")

    # The legacy Red export omits row IDs and most Blue features. Reproduce the
    # Red collector's selection and verify its ordered projection before replay.
    if len(events) >= len(raw_df) or not set(events[0]).issubset(raw_df.columns):
        raise ValueError("Red network trace cannot be resolved to source rows")
    trace, _ = train_test_split(
        raw_df, train_size=len(events), stratify=raw_df["label"], random_state=42
    )
    if trace[list(events[0])].to_dict("records") != events:
        raise ValueError("Source rows do not reproduce the ordered Red network events")
    return trace.reset_index(drop=True)


def load_blue_dataset(
    csv_path: Path = DEFAULT_UNSW_PATH,
    sample_size: int = 8000,
    random_state: int = 42,
    *,
    red_scenario: dict | None = None,
) -> dict:
    """Load UNSW-NB15, deduplicate, and create 60/20/20 Train/Val/Test splits (B1-B5)."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"UNSW-NB15 dataset not found at {csv_path}")

    raw_df = pd.read_csv(csv_path)
    feature_cols = list(NUMERIC_FEATURES) + list(CATEGORICAL_FEATURES)
    clean_df = raw_df[feature_cols + ["attack_cat", "label"]].copy()
    clean_df[list(NUMERIC_FEATURES)] = clean_df[list(NUMERIC_FEATURES)].replace([np.inf, -np.inf], np.nan)
    clean_df = clean_df.dropna(subset=list(NUMERIC_FEATURES))
    clean_df = clean_df.drop_duplicates(subset=feature_cols + ["label"]).reset_index(drop=True)
    deduplicated_rows = len(clean_df)
    red_trace = None
    if red_scenario is not None:
        red_rows = _restore_red_network_trace(raw_df, csv_path, red_scenario)
        red_features = red_rows[feature_cols].replace([np.inf, -np.inf], np.nan)
        red_keys = pd.MultiIndex.from_frame(red_features)
        blue_keys = pd.MultiIndex.from_frame(clean_df[feature_cols])
        clean_df = clean_df.loc[~blue_keys.isin(red_keys)].reset_index(drop=True)
        red_trace = {
            "scenario_id": RED_NETWORK_SCENARIO_ID,
            "source_sha256": red_scenario["proof"]["hash"],
            "source_row_ids": red_rows["id"].astype(int).tolist(),
            "X_test_raw": red_features,
            "y_test": red_rows["label"].to_numpy(dtype=int),
            "cats_test": red_rows["attack_cat"],
        }

    if sample_size and sample_size < len(clean_df):
        sampled_df, _ = train_test_split(
            clean_df,
            train_size=sample_size,
            stratify=clean_df["label"],
            random_state=random_state,
        )
        sampled_df = sampled_df.reset_index(drop=True)
    else:
        sampled_df = clean_df

    X = sampled_df[feature_cols]
    y = sampled_df["label"].astype(int)
    cats = sampled_df["attack_cat"].astype(str)

    # 60% train, 20% val, 20% test (stratified)
    X_train, X_temp, y_train, y_temp, cats_train, cats_temp = train_test_split(
        X, y, cats, test_size=0.40, stratify=y, random_state=random_state
    )
    X_val, X_test, y_val, y_test, cats_val, cats_test = train_test_split(
        X_temp, y_temp, cats_temp, test_size=0.50, stratify=y_temp, random_state=random_state
    )

    preprocessor = build_preprocessor()
    X_train_t = preprocessor.fit_transform(X_train)
    X_val_t = preprocessor.transform(X_val)
    X_test_t = preprocessor.transform(X_test)
    transformed_names = tuple(preprocessor.get_feature_names_out())

    profile = {
        "source": str(csv_path.name),
        "raw_rows": int(len(raw_df)),
        "deduplicated_rows": deduplicated_rows,
        "sampled_rows": int(len(sampled_df)),
        "splits": {
            "train": int(len(X_train)),
            "val": int(len(X_val)),
            "test": int(len(X_test)),
        },
        "transformed_feature_count": int(X_train_t.shape[1]),
        "class_balance": {
            "normal": int((y == 0).sum()),
            "attack": int((y == 1).sum()),
        },
        "leakage_controls": [
            "Dropped 'id' and 'attack_cat' from model features.",
            "Deduplicated exact feature+label rows prior to splitting.",
            "Fit SimpleImputer, log1p, StandardScaler, and OneHotEncoder strictly on X_train.",
        ],
    }
    if red_trace is not None:
        red_trace["X_test"] = preprocessor.transform(red_trace["X_test_raw"])
        profile["red_trace_exclusion"] = {
            "scenario_id": RED_NETWORK_SCENARIO_ID,
            "replay_events": len(red_trace["X_test"]),
            "matching_rows_excluded": deduplicated_rows - len(clean_df),
        }
        profile["leakage_controls"].append(
            "Excluded feature vectors matching the Red trace before sampling and splitting."
        )

    return {
        "X_train_raw": X_train.reset_index(drop=True),
        "X_val_raw": X_val.reset_index(drop=True),
        "X_test_raw": X_test.reset_index(drop=True),
        "X_train": X_train_t,
        "X_val": X_val_t,
        "X_test": X_test_t,
        "y_train": y_train.to_numpy(dtype=int),
        "y_val": y_val.to_numpy(dtype=int),
        "y_test": y_test.to_numpy(dtype=int),
        "cats_train": cats_train.reset_index(drop=True),
        "cats_val": cats_val.reset_index(drop=True),
        "cats_test": cats_test.reset_index(drop=True),
        "feature_names": transformed_names,
        "preprocessor": preprocessor,
        "profile": profile,
        "red_trace": red_trace,
    }


def load_red_team_scenarios(scenarios_dir: Path = RED_SCENARIOS_DIR) -> dict:
    """Ingest Red Team scenario artifacts (R1/R2) for Blue Team SOC replay."""
    loaded = {}
    for scenario_id in ("RT-A1-FAILED-LOGINS", RED_NETWORK_SCENARIO_ID):
        path = scenarios_dir / f"{scenario_id}.json"
        if path.is_file():
            loaded[scenario_id] = json.loads(path.read_text(encoding="utf-8"))
    return loaded
