
import numpy as np
import pandas as pd
import os

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score


# Configuration
HOSPITALS = {
    "Hospital_A": 101,
    "Hospital_B": 202,
    "Hospital_C": 303
}

ROUNDS = 10
LOCAL_EPOCHS = 5
LEARNING_RATE = 0.01


def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1 / (1 + np.exp(-z))


def load_hospital_data(seed):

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
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    return X_train, X_test, y_train, y_test


# Prepare all hospital datasets
hospital_data = {}

for hospital, seed in HOSPITALS.items():
    hospital_data[hospital] = load_hospital_data(seed)


# Initialize global model
global_weights = np.zeros(8)
global_bias = 0.0

history = []


# Iterative FedAvg
for round_number in range(1, ROUNDS + 1):

    print(f"\n========== ROUND {round_number} ==========")

    local_updates = []

    for hospital, data in hospital_data.items():

        X_train, X_test, y_train, y_test = data

        # Every hospital starts from the same global parameters
        local_weights = global_weights.copy()
        local_bias = global_bias

        # Local training
        for epoch in range(LOCAL_EPOCHS):

            predictions = sigmoid(
                X_train @ local_weights + local_bias
            )

            error = predictions - y_train

            weight_gradient = (
                X_train.T @ error
            ) / len(y_train)

            bias_gradient = np.mean(error)

            local_weights -= (
                LEARNING_RATE * weight_gradient
            )

            local_bias -= (
                LEARNING_RATE * bias_gradient
            )

        local_updates.append({
            "weights": local_weights,
            "bias": local_bias,
            "samples": len(X_train)
        })

    # Server performs weighted FedAvg
    total_samples = sum(
        update["samples"] for update in local_updates
    )

    new_weights = np.zeros(8)
    new_bias = 0.0

    for update in local_updates:

        proportion = update["samples"] / total_samples

        new_weights += proportion * update["weights"]
        new_bias += proportion * update["bias"]

    global_weights = new_weights
    global_bias = new_bias

    # Evaluate global model on all hospital test datasets
    accuracies = []

    for data in hospital_data.values():

        X_train, X_test, y_train, y_test = data

        probabilities = sigmoid(
            X_test @ global_weights + global_bias
        )

        predictions = (probabilities >= 0.5).astype(int)

        accuracy = accuracy_score(y_test, predictions)

        accuracies.append(accuracy)

    average_accuracy = np.mean(accuracies)

    history.append({
        "Round": round_number,
        "Hospital_A_Accuracy": accuracies[0],
        "Hospital_B_Accuracy": accuracies[1],
        "Hospital_C_Accuracy": accuracies[2],
        "Average_Accuracy": average_accuracy
    })

    print("Average global accuracy:", round(average_accuracy, 4))


# Save final model and history
os.makedirs("models", exist_ok=True)
os.makedirs("experiments", exist_ok=True)

np.savez(
    "models/iterative_api_global_model.npz",
    weights=global_weights,
    bias=global_bias
)

df = pd.DataFrame(history)

df.to_csv(
    "experiments/iterative_api_rounds.csv",
    index=False
)

print("\n========== TRAINING COMPLETE ==========")
print(df.to_string(index=False))

print("\nSaved model:")
print("models/iterative_api_global_model.npz")

print("\nSaved training history:")
print("experiments/iterative_api_rounds.csv")
