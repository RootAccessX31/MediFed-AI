
import os
import numpy as np
import pandas as pd

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = "models/secure_global_model.npz"
OUTPUT_PATH = "experiments/secure_global_model_evaluation.csv"

HOSPITAL_SEEDS = {
    "Hospital_A": 101,
    "Hospital_B": 202,
    "Hospital_C": 303
}

FEATURES = 8


# ============================================================
# LOAD GLOBAL MODEL
# ============================================================

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

model = np.load(MODEL_PATH)

weights = np.asarray(model["weights"], dtype=float)
bias = float(model["bias"])

if weights.shape != (FEATURES,):
    raise ValueError("Global model has incorrect weight dimensions")

if not np.all(np.isfinite(weights)) or not np.isfinite(bias):
    raise ValueError("Global model contains invalid values")


def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1 / (1 + np.exp(-z))


# ============================================================
# EVALUATION
# ============================================================

results = []

print("\n========== SECURE GLOBAL MODEL EVALUATION ==========")
print("Model:", MODEL_PATH)

for hospital, seed in HOSPITAL_SEEDS.items():

    X, y = make_classification(
        n_samples=1000,
        n_features=FEATURES,
        n_informative=5,
        n_redundant=2,
        n_classes=2,
        weights=[0.65, 0.35],
        random_state=seed
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    probabilities = sigmoid(X_test @ weights + bias)
    predictions = (probabilities >= 0.5).astype(int)

    metrics = {
        "Hospital": hospital,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1 Score": f1_score(
            y_test, predictions, zero_division=0
        )
    }

    results.append(metrics)

    print(f"\n{hospital}")
    for metric, value in metrics.items():
        if metric != "Hospital":
            print(f"{metric:12}: {value:.4f}")


# ============================================================
# SAVE RESULTS
# ============================================================

os.makedirs("experiments", exist_ok=True)

df = pd.DataFrame(results)

df.to_csv(OUTPUT_PATH, index=False)

print("\n========== AVERAGE PERFORMANCE ==========")
print(df[["Accuracy", "Precision", "Recall", "F1 Score"]].mean().round(4))

print("\nEvaluation completed.")
print("Saved:", OUTPUT_PATH)
