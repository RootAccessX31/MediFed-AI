import numpy as np
import pandas as pd

def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z))

def train_logistic_regression(frame: pd.DataFrame, feature_columns: tuple[str, ...],
                              label_column: str, initial_weights=None, initial_bias=0.0,
                              epochs=5, learning_rate=0.01):
    X = frame[list(feature_columns)].to_numpy(dtype=float)
    y = frame[label_column].to_numpy(dtype=float)

    if X.ndim != 2 or X.shape[1] != 8:
        raise ValueError("Current MediFed model expects exactly 8 features")

    weights = np.zeros(8, dtype=float) if initial_weights is None else np.asarray(initial_weights, dtype=float).copy()
    if weights.shape != (8,) or not np.isfinite(weights).all():
        raise ValueError("Initial model weights must be 8 finite values")
    bias = float(initial_bias)

    for _ in range(int(epochs)):
        errors = sigmoid(X @ weights + bias) - y
        weights -= float(learning_rate) * ((X.T @ errors) / len(y))
        bias -= float(learning_rate) * float(np.mean(errors))

    return weights, bias

def accuracy(frame, feature_columns, label_column, weights, bias):
    X = frame[list(feature_columns)].to_numpy(dtype=float)
    y = frame[label_column].to_numpy(dtype=float)
    prediction = (sigmoid(X @ weights + bias) >= 0.5).astype(int)
    return float(np.mean(prediction == y))
