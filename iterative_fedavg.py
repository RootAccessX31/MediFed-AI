
import os
import numpy as np
import pandas as pd

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

# ==========================================
# 1. CONFIGURATION
# ==========================================

NUM_HOSPITALS = 3
NUM_ROUNDS = 10
LOCAL_EPOCHS = 5
LEARNING_RATE = 0.05
BATCH_SIZE = 32

FEATURES = 8
RANDOM_STATE = 42

os.makedirs("models", exist_ok=True)
os.makedirs("experiments", exist_ok=True)

np.random.seed(RANDOM_STATE)

print("\n===================================")
print(" MEDIFED AI - ITERATIVE FEDAVG")
print("===================================")


# ==========================================
# 2. GENERATE SYNTHETIC DATA
# ==========================================

X, y = make_classification(
    n_samples=3000,
    n_features=FEATURES,
    n_informative=5,
    n_redundant=2,
    n_classes=2,
    weights=[0.65, 0.35],
    random_state=RANDOM_STATE
)

# Split data into three simulated hospitals

hospital_data = []

indices = np.random.permutation(len(X))
hospital_indices = np.array_split(indices, NUM_HOSPITALS)

for hospital_id, idx in enumerate(hospital_indices):

    X_local = X[idx]
    y_local = y[idx]

    X_train, X_test, y_train, y_test = train_test_split(
        X_local,
        y_local,
        test_size=0.20,
        random_state=42,
        stratify=y_local
    )

    hospital_data.append({
        "name": f"Hospital_{chr(65 + hospital_id)}",
        "X_train": X_train,
        "y_train": y_train,
        "X_test": X_test,
        "y_test": y_test
    })

    print(
        f"{f'Hospital_{chr(65 + hospital_id)}'}: "
        f"{len(X_train)} training records"
    )


# ==========================================
# 3. LOGISTIC REGRESSION MODEL
# ==========================================

def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1 / (1 + np.exp(-z))


def predict(X, weights, bias):

    probabilities = sigmoid(
        X @ weights + bias
    )

    return (probabilities >= 0.5).astype(int)


# ==========================================
# 4. LOCAL HOSPITAL TRAINING
# ==========================================

def local_train(X, y, global_weights, global_bias):

    # Every hospital starts from global parameters

    weights = global_weights.copy()
    bias = float(global_bias)

    n = len(X)

    for epoch in range(LOCAL_EPOCHS):

        indices = np.random.permutation(n)

        for start in range(0, n, BATCH_SIZE):

            batch_indices = indices[
                start:start + BATCH_SIZE
            ]

            X_batch = X[batch_indices]
            y_batch = y[batch_indices]

            # Forward pass

            probabilities = sigmoid(
                X_batch @ weights + bias
            )

            # Calculate gradients

            error = probabilities - y_batch

            dw = (X_batch.T @ error) / len(y_batch)
            db = np.mean(error)

            # Gradient descent

            weights -= LEARNING_RATE * dw
            bias -= LEARNING_RATE * db

    # Return only updated model parameters

    return weights, bias


# ==========================================
# 5. FEDERATED AGGREGATION
# ==========================================

def federated_average(client_updates):

    total_samples = sum(
        update["samples"]
        for update in client_updates
    )

    global_weights = np.zeros(FEATURES)
    global_bias = 0.0

    for update in client_updates:

        contribution = (
            update["samples"] / total_samples
        )

        global_weights += (
            update["weights"] * contribution
        )

        global_bias += (
            update["bias"] * contribution
        )

    return global_weights, global_bias


# ==========================================
# 6. INITIALIZE GLOBAL MODEL
# ==========================================

global_weights = np.zeros(FEATURES)
global_bias = 0.0

history = []

print("\nStarting federated training...")


# ==========================================
# 7. ITERATIVE FEDERATED TRAINING
# ==========================================

for round_number in range(1, NUM_ROUNDS + 1):

    print(f"\n========== ROUND {round_number} ==========")

    client_updates = []

    # Each hospital trains locally

    for hospital in hospital_data:

        name = hospital["name"]

        print(f"\n{name} is training...")

        updated_weights, updated_bias = local_train(
            hospital["X_train"],
            hospital["y_train"],
            global_weights,
            global_bias
        )

        # Hospital returns model parameters

        client_updates.append({
            "hospital": name,
            "weights": updated_weights,
            "bias": updated_bias,
            "samples": len(hospital["X_train"])
        })

        print("Local training completed.")

    # Server aggregates hospital updates

    global_weights, global_bias = federated_average(
        client_updates
    )

    print("\nGlobal model updated successfully!")


    # ======================================
    # 8. EVALUATE GLOBAL MODEL
    # ======================================

    local_accuracies = []
    local_f1_scores = []

    for hospital in hospital_data:

        predictions = predict(
            hospital["X_test"],
            global_weights,
            global_bias
        )

        accuracy = accuracy_score(
            hospital["y_test"],
            predictions
        )

        f1 = f1_score(
            hospital["y_test"],
            predictions,
            zero_division=0
        )

        local_accuracies.append(accuracy)
        local_f1_scores.append(f1)

    # Aggregate evaluation metrics locally
    # Weighted by each hospital's test sample count.

    test_sizes = [
        len(h["y_test"]) for h in hospital_data
    ]

    weighted_accuracy = np.average(
        local_accuracies,
        weights=test_sizes
    )

    weighted_f1 = np.average(
        local_f1_scores,
        weights=test_sizes
    )

    history.append({
        "Round": round_number,
        "Accuracy": round(weighted_accuracy * 100, 2),
        "F1 Score": round(weighted_f1 * 100, 2)
    })

    print(
        f"\nGlobal Accuracy: "
        f"{weighted_accuracy * 100:.2f}%"
    )

    print(
        f"Global F1 Score: "
        f"{weighted_f1 * 100:.2f}%"
    )


# ==========================================
# 9. SAVE GLOBAL MODEL
# ==========================================

np.savez(
    "models/iterative_global_model.npz",
    weights=global_weights,
    bias=global_bias
)

print("\nGlobal model saved successfully!")


# ==========================================
# 10. SAVE TRAINING HISTORY
# ==========================================

history_df = pd.DataFrame(history)

history_df.to_csv(
    "experiments/federated_rounds.csv",
    index=False
)

print("\nTraining history:")
print(history_df.to_string(index=False))

print("\n===================================")
print(" ITERATIVE FEDAVG COMPLETED")
print("===================================")
