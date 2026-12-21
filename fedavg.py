
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

# ==========================================
# 1. CONFIGURATION
# ==========================================

HOSPITALS = [
    "Hospital_A",
    "Hospital_B",
    "Hospital_C"
]

MODEL_DIR = "models"

os.makedirs("experiments", exist_ok=True)

print("\n===================================")
print("     MEDIFED AI - FEDAVG")
print("===================================")


# ==========================================
# 2. RECREATE HOSPITAL TEST DATA
# ==========================================

X, y = make_classification(
    n_samples=3000,
    n_features=8,
    n_informative=5,
    n_redundant=2,
    n_classes=2,
    weights=[0.65, 0.35],
    random_state=42
)

features = [f"feature_{i}" for i in range(1, 9)]

dataset = pd.DataFrame(X, columns=features)
dataset["risk_label"] = y

shuffled = dataset.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)

hospital_data = [
    shuffled.iloc[i:i + 1000].copy()
    for i in range(0, 3000, 1000)
]


# ==========================================
# 3. LOAD LOCAL MODELS AND EXTRACT WEIGHTS
# ==========================================

print("\nLoading hospital models...")

client_weights = []
client_biases = []
client_sizes = []

test_features = []
test_labels = []

for name, data in zip(HOSPITALS, hospital_data):

    print(f"\nLoading {name}...")

    model_path = f"{MODEL_DIR}/{name}.joblib"

    # Load saved hospital model
    model = joblib.load(model_path)

    # Recreate the same train/test split
    X_local = data[features]
    y_local = data["risk_label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X_local,
        y_local,
        test_size=0.20,
        random_state=42,
        stratify=y_local
    )

    # Extract pipeline components
    scaler = model.named_steps["standardscaler"]
    classifier = model.named_steps["logisticregression"]

    # Convert standardized coefficients
    # into original feature coordinates.

    local_weights = (
        classifier.coef_[0] / scaler.scale_
    )

    local_bias = (
        classifier.intercept_[0]
        - np.sum(
            classifier.coef_[0]
            * scaler.mean_
            / scaler.scale_
        )
    )

    # Store parameters
    client_weights.append(local_weights)
    client_biases.append(local_bias)

    # FedAvg weight = training sample count
    client_sizes.append(len(X_train))

    # Store test data for global evaluation
    test_features.append(X_test.to_numpy())
    test_labels.append(y_test.to_numpy())

    print("Weights extracted successfully!")
    print("Training samples:", len(X_train))


# ==========================================
# 4. FEDERATED AVERAGING
# ==========================================

print("\n===================================")
print("      FEDERATED AGGREGATION")
print("===================================")

total_samples = sum(client_sizes)

global_weights = np.zeros_like(client_weights[0])
global_bias = 0.0

for weights, bias, size in zip(
    client_weights,
    client_biases,
    client_sizes
):

    contribution = size / total_samples

    global_weights += weights * contribution
    global_bias += bias * contribution

print("\nGlobal weights:")
print(global_weights)

print("\nGlobal bias:")
print(global_bias)


# ==========================================
# 5. CREATE GLOBAL MODEL
# ==========================================

global_model = LogisticRegression()

global_model.classes_ = np.array([0, 1])

global_model.coef_ = global_weights.reshape(1, -1)

global_model.intercept_ = np.array([global_bias])

global_model.n_features_in_ = len(features)

global_model.n_iter_ = np.array([1], dtype=np.int32)

# Save global model
global_path = "models/global_model.joblib"

joblib.dump(global_model, global_path)

print("\nGlobal model saved:", global_path)


# ==========================================
# 6. EVALUATE GLOBAL MODEL
# ==========================================

print("\n===================================")
print("       GLOBAL MODEL TEST")
print("===================================")

X_test_all = np.vstack(test_features)
y_test_all = np.concatenate(test_labels)

global_predictions = global_model.predict(X_test_all)

accuracy = accuracy_score(
    y_test_all,
    global_predictions
)

f1 = f1_score(
    y_test_all,
    global_predictions
)

print("Total test samples:", len(y_test_all))

print("Global Accuracy:", round(accuracy * 100, 2), "%")

print("Global F1 Score:", round(f1 * 100, 2), "%")


# ==========================================
# 7. SAVE EXPERIMENT RESULTS
# ==========================================

results = pd.DataFrame({
    "Metric": [
        "Global Accuracy",
        "Global F1 Score",
        "Total Training Samples",
        "Participating Hospitals"
    ],
    "Value": [
        round(accuracy * 100, 2),
        round(f1 * 100, 2),
        total_samples,
        len(HOSPITALS)
    ]
})

results.to_csv(
    "experiments/federated_results.csv",
    index=False
)

print("\nFederated results saved!")

print("\n===================================")
print("   MEDIFED AI FEDAVG COMPLETED")
print("===================================")
