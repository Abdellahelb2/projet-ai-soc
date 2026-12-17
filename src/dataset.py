"""Dataset loading, profiling, and leak-free splitting for UNSW-NB15."""

from pathlib import Path
import hashlib

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
UNSW_PATH = ROOT / "data" / "UNSW_NB15_testing-set.csv"
FALLBACK_TRACE_PATH = ROOT / "data" / "red_team_trace.csv"

UNSW_FEATURES = (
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

INTEGER_FEATURES = {
    "spkts",
    "dpkts",
    "sbytes",
    "dbytes",
    "sttl",
    "dttl",
    "ct_srv_src",
    "ct_state_ttl",
    "ct_dst_ltm",
    "ct_src_ltm",
    "ct_srv_dst",
}

FEATURE_DICTIONARY = {
    "dur": "Record total duration in seconds.",
    "spkts": "Source-to-destination packet count (integer >= 1).",
    "dpkts": "Destination-to-source packet count (integer >= 0).",
    "sbytes": "Source-to-destination transaction bytes (integer >= 0).",
    "dbytes": "Destination-to-source transaction bytes (integer >= 0).",
    "rate": "Packets per second across the flow.",
    "sttl": "Source-to-destination time-to-live value.",
    "dttl": "Destination-to-source time-to-live value.",
    "sload": "Source bits per second.",
    "dload": "Destination bits per second.",
    "sinpkt": "Source inter-packet arrival time (ms).",
    "dinpkt": "Destination inter-packet arrival time (ms).",
    "smean": "Mean packet size transmitted by the source.",
    "dmean": "Mean packet size transmitted by the destination.",
    "ct_srv_src": "Connections with same service and source address in last 100 flows.",
    "ct_state_ttl": "Connections sharing state and TTL range.",
    "ct_dst_ltm": "Connections to same destination address in last 100 flows.",
    "ct_src_ltm": "Connections from same source address in last 100 flows.",
    "ct_srv_dst": "Connections with same service and destination address in last 100 flows.",
    "attack_cat": "UNSW-NB15 traffic category (Normal, Generic, Exploits, DoS, etc.).",
    "label": "Binary target: 0 = Normal, 1 = Attack.",
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_unsw_split(
    csv_path: Path = UNSW_PATH,
    sample_size: int = 6000,
    test_size: float = 0.30,
    random_state: int = 42,
) -> dict:
    """Load UNSW-NB15, deduplicate, and split without train/test leakage."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"UNSW-NB15 dataset not found at {csv_path}")

    raw_df = pd.read_csv(csv_path)
    total_raw_rows = len(raw_df)
    raw_attack_cats = {
        str(k): int(v) for k, v in raw_df["attack_cat"].value_counts().to_dict().items()
    }

    cols = list(UNSW_FEATURES) + ["attack_cat", "label"]
    clean_df = raw_df[cols].replace([np.inf, -np.inf], np.nan).dropna()
    clean_df = clean_df.drop_duplicates(subset=list(UNSW_FEATURES) + ["label"]).reset_index(drop=True)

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

    X = sampled_df[list(UNSW_FEATURES)].astype(float)
    y = sampled_df["label"].astype(int)
    cats = sampled_df["attack_cat"].astype(str)

    X_train, X_test, y_train, y_test, cats_train, cats_test = train_test_split(
        X, y, cats, test_size=test_size, stratify=y, random_state=random_state
    )

    profile = {
        "source": f"data/{csv_path.name}",
        "sha256": sha256_file(csv_path),
        "raw_row_count": total_raw_rows,
        "deduplicated_row_count": len(clean_df),
        "row_count": len(sampled_df),
        "train_count": len(X_train),
        "test_count": len(X_test),
        "class_distribution": {
            "normal_like": int((y == 0).sum()),
            "suspicious_like": int((y == 1).sum()),
        },
        "attack_categories": raw_attack_cats,
        "features": FEATURE_DICTIONARY,
        "limitations": [
            "Public benchmark dataset (UNSW-NB15); represents synthetic/lab-captured traffic from 2015.",
            "Train/test split is stratified after dropping 'id' and deduplicating feature rows to prevent leakage.",
            "All scalers and detectors are fit strictly on the training split.",
        ],
    }

    return {
        "X_train": X_train.reset_index(drop=True),
        "X_test": X_test.reset_index(drop=True),
        "y_train": y_train.reset_index(drop=True),
        "y_test": y_test.reset_index(drop=True),
        "cats_train": cats_train.reset_index(drop=True),
        "cats_test": cats_test.reset_index(drop=True),
        "profile": profile,
    }


def extract_anomalous_trace_slice(
    csv_path: Path = UNSW_PATH,
    limit: int = 100,
    random_state: int = 42,
) -> tuple[list[dict], str]:
    """Return a read-only stratified slice of real UNSW-NB15 flows for scenario replay."""
    if not csv_path.is_file():
        raise FileNotFoundError(csv_path)
    df = pd.read_csv(csv_path)
    selected_cols = ["dur", "proto", "service", "spkts", "dpkts", "sbytes", "rate", "sttl", "attack_cat", "label"]
    available_cols = [c for c in selected_cols if c in df.columns]
    slice_df, _ = train_test_split(
        df[available_cols],
        train_size=min(limit, len(df)),
        stratify=df["label"],
        random_state=random_state,
    )
    rows = slice_df.to_dict(orient="records")
    return rows, sha256_file(csv_path)
