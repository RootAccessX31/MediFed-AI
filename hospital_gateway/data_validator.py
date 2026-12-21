import numpy as np
import pandas as pd

def validate_training_frame(frame: pd.DataFrame, feature_columns: tuple[str, ...], label_column: str):
    required = list(feature_columns) + [label_column]
    if frame.empty:
        raise ValueError("Training dataset is empty")
    if list(frame.columns) != required:
        raise ValueError("Dataset columns do not exactly match the configured feature and label allowlist")

    values = frame[required].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Dataset contains non-finite values")

    labels = frame[label_column].to_numpy(dtype=float)
    if not set(np.unique(labels)).issubset({0.0, 1.0}):
        raise ValueError("Current binary classifier requires labels 0 and 1 only")
    if len(np.unique(labels)) != 2:
        raise ValueError("Training dataset must contain both label classes")

    return frame
