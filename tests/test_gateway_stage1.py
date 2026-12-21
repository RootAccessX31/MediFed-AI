import numpy as np
import pandas as pd
import pytest
from hospital_gateway.data_validator import validate_training_frame
from hospital_gateway.local_trainer import train_logistic_regression, accuracy

FEATURES = tuple(f"feature_{i}" for i in range(1, 9))

def sample_frame():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(80, 8))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    data = {name: X[:, i] for i, name in enumerate(FEATURES)}
    data["label"] = y
    return pd.DataFrame(data)

def test_valid_frame_and_training():
    frame = sample_frame()
    validate_training_frame(frame, FEATURES, "label")
    weights, bias = train_logistic_regression(frame, FEATURES, "label")
    assert weights.shape == (8,)
    assert np.isfinite(weights).all()
    assert np.isfinite(bias)
    assert 0.0 <= accuracy(frame, FEATURES, "label", weights, bias) <= 1.0

def test_missing_column_rejected():
    frame = sample_frame().drop(columns=["feature_8"])
    with pytest.raises(ValueError):
        validate_training_frame(frame, FEATURES, "label")

def test_non_finite_values_rejected():
    frame = sample_frame()
    frame.loc[0, "feature_1"] = np.nan
    with pytest.raises(ValueError):
        validate_training_frame(frame, FEATURES, "label")

def test_non_binary_label_rejected():
    frame = sample_frame()
    frame.loc[0, "label"] = 2
    with pytest.raises(ValueError):
        validate_training_frame(frame, FEATURES, "label")
