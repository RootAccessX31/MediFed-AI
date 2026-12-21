
import os
import numpy as np
import pandas as pd

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


# 1. Load the global model
global_data = np.load("models/api_global_model.npz")

global_weights = global_data["weights"]
global_bias = float(global_data["bias"])


# 2. Hospital configurations
hospital_seeds = {
    "Hospital_A": 101,
    "Hospital_B": 202,
    "Hospital_C": 303
}


def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1 / (1 + np.exp(-z))


results = []


# 3. Compare models at each hospital
for hospital, seed in hospital_seeds.items():

    print(f"\nEvaluating {hospital}...")

    # Generate the same synthetic dataset used by the API client
    X, y = make_classification(
        n_samples=1000,
        n_features=8,
        n_informative=5,
        n_redundant=2,
        n_classes=2,
        weights=[0.65, 0.35],
        random_state=seed
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # 4. Train the hospital's local model
    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    local_model = LogisticRegression(max_iter=1000)
    local_model.fit(X_train_scaled, y_train)

    local_predictions = local_model.predict(X_test_scaled)

    # 5. Predict using the global model
    global_logits = X_test @ global_weights + global_bias

    global_probabilities = sigmoid(global_logits)

    global_predictions = (
        global_probabilities >= 0.5
    ).astype(int)

    # 6. Calculate metrics for both models
    for model_name, predictions in [
        ("Local Model", local_predictions),
        ("Global Model", global_predictions)
    ]:

        results.append({
            "Hospital": hospital,
            "Model": model_name,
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
        })


# 7. Create comparison table
df = pd.DataFrame(results)

print("\n========== LOCAL VS GLOBAL COMPARISON ==========")

print(
    df.round(4).to_string(index=False)
)


# 8. Calculate average metrics
average_results = (
    df.groupby("Model")[
        ["Accuracy", "Precision", "Recall", "F1 Score"]
    ]
    .mean()
)

print("\n========== AVERAGE PERFORMANCE ==========")

print(average_results.round(4))


# 9. Save results
os.makedirs("experiments", exist_ok=True)

df.to_csv(
    "experiments/local_vs_global_comparison.csv",
    index=False
)

average_results.to_csv(
    "experiments/average_model_comparison.csv"
)

print("\nComparison completed!")
print("Saved files:")
print("experiments/local_vs_global_comparison.csv")
print("experiments/average_model_comparison.csv")
