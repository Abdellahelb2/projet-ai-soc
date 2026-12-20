"""TensorFlow models and raw-input interface for the Blue Team handoff."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from tensorflow import keras

from .data_prep import NUMERIC_FEATURES
from .soar import DETECTION_THRESHOLD

TTL_FEATURES = ("sttl", "ct_state_ttl")


class HandoffDetector:
    def __init__(self, model: keras.Model, scaler):
        self.model = model
        self.scaler = scaler

    @classmethod
    def load(cls, directory: Path, model_name: str = "e5_detector.keras"):
        """Load the Keras model and the scaler from a trusted handoff directory."""
        return cls(
            keras.models.load_model(directory / model_name, compile=False),
            joblib.load(directory / "scaler.joblib"),
        )

    def predict_proba(self, X) -> np.ndarray:
        """Return a one-dimensional array of attack probabilities for raw flows."""
        if isinstance(X, pd.DataFrame):
            if not X.columns.is_unique or set(X.columns) != set(NUMERIC_FEATURES):
                raise ValueError("Expected the 19 UNSW-NB15 feature columns")
            raw = X.loc[:, list(NUMERIC_FEATURES)]
        else:
            values = np.asarray(X, dtype=float)
            if values.ndim != 2 or values.shape[1] != len(NUMERIC_FEATURES):
                raise ValueError("Expected a matrix with 19 raw features per row")
            raw = pd.DataFrame(values, columns=list(NUMERIC_FEATURES))
        if not np.isfinite(raw.to_numpy(dtype=float)).all():
            raise ValueError("UNSW-NB15 inputs must be finite")
        if raw.empty:
            return np.empty(0, dtype=np.float32)
        scaled = self.scaler.transform(raw).astype(np.float32)
        if not np.isfinite(scaled).all():
            raise ValueError("UNSW-NB15 inputs exceed the supported numeric range")
        return self.model(scaled, training=False).numpy().ravel()

    def predict(self, X) -> np.ndarray:
        return (self.predict_proba(X) >= DETECTION_THRESHOLD).astype(int)


def train_handoff_mlp(X_train, y_train, X_val, y_val, *, defended: bool = False,
                      features=NUMERIC_FEATURES, class_weight=None):
    keras.utils.set_random_seed(42)
    layers = [keras.Input(shape=(len(features),))]
    if defended:
        mask = [0.0 if feature in TTL_FEATURES else 1.0 for feature in features]
        layers.append(keras.layers.Rescaling(scale=mask, name="exclude_ttl_features"))
    layers.extend([
        keras.layers.Dense(128, activation="relu"),
        keras.layers.Dropout(0.15),
        keras.layers.Dense(64, activation="relu"),
        keras.layers.Dropout(0.10),
        keras.layers.Dense(1, activation="sigmoid"),
    ])
    model = keras.Sequential(layers)
    model.compile(optimizer=keras.optimizers.Adam(0.001), loss="binary_crossentropy")
    model.fit(
        X_train, y_train, validation_data=(X_val, y_val), epochs=40, batch_size=128,
        class_weight=class_weight,
        callbacks=[keras.callbacks.EarlyStopping(patience=6, restore_best_weights=True)],
        verbose=0,
    )
    return model
