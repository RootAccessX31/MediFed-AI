
import os
import requests
import numpy as np

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression


# -----------------------------
# 1. Configuration
# -----------------------------

SERVER_URL = "http://127.0.0.1:8000"

HOSPITAL_ID = os.getenv("HOSPITAL_ID", "Hospital_A")

HOSPITAL_SECRET = os.getenv(
    "HOSPITAL_SECRET",
    "demo-A-change-me"
)

HOSPITAL_SEEDS = {
    "Hospital_A": 101,
    "Hospital_B": 202,
    "Hospital_C": 303
}

NUMBER_OF_FEATURES = 8
ROUND_NUMBER = 1


# -----------------------------
# 2. Generate local hospital data
# -----------------------------

def generate_local_data():

    seed = HOSPITAL_SEEDS[HOSPITAL_ID]

    X, y = make_classification(
        n_samples=1000,
        n_features=NUMBER_OF_FEATURES,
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

    return X_train, X_test, y_train, y_test


# -----------------------------
# 3. Train local model
# -----------------------------

def train_local_model():

    X_train, X_test, y_train, y_test = generate_local_data()

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)

    model = LogisticRegression(max_iter=1000)

    model.fit(X_train_scaled, y_train)

    accuracy = model.score(
        scaler.transform(X_test),
        y_test
    )

    # Convert standardized coefficients into
    # original feature space.

    weights = model.coef_[0] / scaler.scale_

    bias = model.intercept_[0] - np.sum(
        model.coef_[0] * scaler.mean_ / scaler.scale_
    )

    print("\nLocal model training completed!")
    print("Hospital:", HOSPITAL_ID)
    print("Training samples:", len(X_train))
    print("Local accuracy:", round(accuracy, 4))

    return weights, float(bias), len(X_train)


# -----------------------------
# 4. Authenticate hospital
# -----------------------------

def authenticate():

    response = requests.post(
        f"{SERVER_URL}/token",
        json={
            "hospital_id": HOSPITAL_ID,
            "secret": HOSPITAL_SECRET
        },
        timeout=10
    )

    response.raise_for_status()

    token = response.json()["access_token"]

    print("\nAuthentication successful!")

    return {
        "Authorization": f"Bearer {token}"
    }


# -----------------------------
# 5. Send actual model weights
# -----------------------------

def send_model_update(headers, weights, bias, samples):

    response = requests.post(
        f"{SERVER_URL}/updates",
        headers=headers,
        json={
            "round_number": ROUND_NUMBER,
            "weights": weights.tolist(),
            "bias": bias,
            "samples": samples
        },
        timeout=10
    )

    response.raise_for_status()

    print("\nModel update response:")
    print(response.json())


# -----------------------------
# 6. Check coordinator status
# -----------------------------

def check_status(headers):

    response = requests.get(
        f"{SERVER_URL}/status",
        headers=headers,
        timeout=10
    )

    response.raise_for_status()

    status = response.json()

    print("\nCoordinator status:")
    print(status)

    return status


# -----------------------------
# 7. Run FedAvg when all hospitals submit
# -----------------------------

def aggregate_models(headers):

    response = requests.post(
        f"{SERVER_URL}/aggregate",
        headers=headers,
        timeout=10
    )

    response.raise_for_status()

    print("\nFedAvg aggregation result:")
    print(response.json())


# -----------------------------
# 8. Download global model
# -----------------------------

def download_global_model(headers):

    response = requests.get(
        f"{SERVER_URL}/global-model",
        headers=headers,
        timeout=10
    )

    response.raise_for_status()

    global_model = response.json()

    os.makedirs("models", exist_ok=True)

    np.savez(
        f"models/{HOSPITAL_ID}_global_model.npz",
        weights=np.array(global_model["weights"]),
        bias=global_model["bias"]
    )

    print("\nGlobal model received!")
    print("Saved for:", HOSPITAL_ID)


# -----------------------------
# 9. Main execution
# -----------------------------

def main():

    if HOSPITAL_ID not in HOSPITAL_SEEDS:
        raise ValueError("Unknown hospital ID.")

    print("Connecting to MediFed AI...")
    print("Hospital:", HOSPITAL_ID)

    headers = authenticate()

    weights, bias, samples = train_local_model()

    send_model_update(
        headers,
        weights,
        bias,
        samples
    )

    status = check_status(headers)

    if status["participating_hospitals"] == 3:

        print("\nAll hospitals have submitted updates!")

        aggregate_models(headers)

        download_global_model(headers)

    else:

        remaining = 3 - status["participating_hospitals"]

        print(f"\nWaiting for {remaining} more hospital(s).")

    print("\nHospital communication completed!")


if __name__ == "__main__":

    try:
        main()

    except requests.exceptions.RequestException as error:
        print("\nAPI communication error:", error)

    except Exception as error:
        print("\nError:", error)
