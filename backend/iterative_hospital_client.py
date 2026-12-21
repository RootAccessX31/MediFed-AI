
import os
import time
import csv
from pathlib import Path
from secrets import SystemRandom

import numpy as np
import requests

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

from opacus.accountants import RDPAccountant


# ============================================================
# CONFIGURATION
# ============================================================

SERVER_URL = "http://127.0.0.1:8001"

HOSPITAL_ID = os.getenv("HOSPITAL_ID", "Hospital_A")

HOSPITAL_SECRET = os.getenv(
    "HOSPITAL_SECRET",
    "demo-A-change-me"
)

TOTAL_ROUNDS = 10
FEATURES = 8

LOCAL_EPOCHS = 5
BATCH_SIZE = 64
LEARNING_RATE = 0.01

MAX_GRAD_NORM = 1.0
NOISE_MULTIPLIER = 1.0

DELTA = 1e-5

REQUEST_TIMEOUT = 30
POLL_INTERVAL = 2

BASE_DIR = Path(__file__).resolve().parent.parent
EXPERIMENTS_DIR = BASE_DIR / "experiments"

EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)

# Secure randomness for sampling and Gaussian noise.
secure_rng = SystemRandom()


# ============================================================
# SYNTHETIC HOSPITAL DATA
# ============================================================

def create_hospital_data():

    hospital_seeds = {
        "Hospital_A": 101,
        "Hospital_B": 202,
        "Hospital_C": 303
    }

    if HOSPITAL_ID not in hospital_seeds:
        raise ValueError(
            f"Unknown hospital: {HOSPITAL_ID}"
        )

    X, y = make_classification(
        n_samples=1000,
        n_features=FEATURES,
        n_informative=5,
        n_redundant=2,
        n_repeated=0,
        n_classes=2,
        weights=[0.65, 0.35],
        random_state=hospital_seeds[HOSPITAL_ID]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    return (
        X_train.astype(float),
        X_test.astype(float),
        y_train.astype(float),
        y_test.astype(float)
    )


# ============================================================
# MATHEMATICAL FUNCTIONS
# ============================================================

def sigmoid(z):

    z = np.clip(z, -500, 500)

    return 1.0 / (1.0 + np.exp(-z))


def predict_probabilities(X, weights, bias):

    return sigmoid(X @ weights + bias)


def calculate_accuracy(X, y, weights, bias):

    probabilities = predict_probabilities(
        X,
        weights,
        bias
    )

    predictions = (probabilities >= 0.5).astype(int)

    return float(np.mean(predictions == y))


# ============================================================
# SECURE GAUSSIAN NOISE
# ============================================================

def gaussian_noise(shape, standard_deviation):

    if isinstance(shape, int):
        shape = (shape,)

    total_values = int(np.prod(shape))

    values = [
        secure_rng.gauss(0, standard_deviation)
        for _ in range(total_values)
    ]

    return np.array(values).reshape(shape)


# ============================================================
# DIFFERENTIALLY PRIVATE LOCAL TRAINING
# ============================================================

def train_locally_dp(
    X,
    y,
    initial_weights,
    initial_bias,
    accountant
):

    weights = np.array(
        initial_weights,
        dtype=float
    ).copy()

    bias = float(initial_bias)

    number_of_samples = len(y)

    # Poisson sampling probability.
    sample_rate = min(
        1.0,
        BATCH_SIZE / number_of_samples
    )

    # Expected batch size.
    expected_batch_size = (
        sample_rate * number_of_samples
    )

    # Approximate one epoch of Poisson sampling.
    steps_per_epoch = int(
        np.ceil(1.0 / sample_rate)
    )

    for epoch in range(LOCAL_EPOCHS):

        for step in range(steps_per_epoch):

            # Independently select every record.
            selected = np.array([
                secure_rng.random() < sample_rate
                for _ in range(number_of_samples)
            ])

            X_batch = X[selected]
            y_batch = y[selected]

            # Account for every Poisson-sampled step.
            accountant.step(
                noise_multiplier=NOISE_MULTIPLIER,
                sample_rate=sample_rate
            )

            batch_size = len(y_batch)

            if batch_size == 0:
                continue

            # Forward pass.
            probabilities = sigmoid(
                X_batch @ weights + bias
            )

            errors = probabilities - y_batch

            # Individual gradients.
            individual_weight_gradients = (
                errors[:, None] * X_batch
            )

            individual_bias_gradients = errors

            # Joint L2 norm of each record's gradient.
            weight_norms = np.linalg.norm(
                individual_weight_gradients,
                axis=1
            )

            joint_norms = np.sqrt(
                weight_norms ** 2
                + individual_bias_gradients ** 2
            )

            # Clip each record's gradient.
            clipping_factors = np.minimum(
                1.0,
                MAX_GRAD_NORM / (joint_norms + 1e-12)
            )

            clipped_weight_gradients = (
                individual_weight_gradients
                * clipping_factors[:, None]
            )

            clipped_bias_gradients = (
                individual_bias_gradients
                * clipping_factors
            )

            # Sum clipped gradients.
            weight_sum = np.sum(
                clipped_weight_gradients,
                axis=0
            )

            bias_sum = np.sum(
                clipped_bias_gradients
            )

            # Add Gaussian noise.
            weight_noise = gaussian_noise(
                FEATURES,
                NOISE_MULTIPLIER * MAX_GRAD_NORM
            )

            bias_noise = gaussian_noise(
                1,
                NOISE_MULTIPLIER * MAX_GRAD_NORM
            )[0]

            # Divide by expected batch size.
            noisy_weight_gradient = (
                weight_sum + weight_noise
            ) / expected_batch_size

            noisy_bias_gradient = (
                bias_sum + bias_noise
            ) / expected_batch_size

            # Update local model.
            weights -= (
                LEARNING_RATE * noisy_weight_gradient
            )

            bias -= (
                LEARNING_RATE * noisy_bias_gradient
            )

    return weights, bias


# ============================================================
# AUTHENTICATION
# ============================================================

def get_token():

    response = requests.post(
        f"{SERVER_URL}/token",
        json={
            "hospital_id": HOSPITAL_ID,
            "secret": HOSPITAL_SECRET
        },
        timeout=REQUEST_TIMEOUT
    )

    response.raise_for_status()

    token_data = response.json()

    token = token_data.get("access_token")

    if not token:
        raise RuntimeError(
            "Coordinator did not return an access token."
        )

    return token


def get_headers(token):

    return {
        "Authorization": f"Bearer {token}"
    }


# ============================================================
# DOWNLOAD GLOBAL MODEL
# ============================================================

def download_global_model(token):

    response = requests.get(
        f"{SERVER_URL}/model",
        headers=get_headers(token),
        timeout=REQUEST_TIMEOUT
    )

    response.raise_for_status()

    data = response.json()

    round_number = data.get(
        "current_round",
        data.get("round_number")
    )

    weights = data.get(
        "weights",
        data.get("global_weights")
    )

    bias = data.get(
        "bias",
        data.get("global_bias")
    )

    if round_number is None or weights is None or bias is None:
        raise RuntimeError(
            f"Unexpected global model response: {data}"
        )

    weights = np.array(weights, dtype=float)

    if len(weights) != FEATURES:
        raise ValueError(
            f"Expected {FEATURES} weights, received {len(weights)}."
        )

    if not np.all(np.isfinite(weights)):
        raise ValueError("Global weights contain invalid values.")

    if not np.isfinite(float(bias)):
        raise ValueError("Global bias is invalid.")

    return int(round_number), weights, float(bias)


# ============================================================
# SUBMIT LOCAL MODEL UPDATE
# ============================================================

def submit_update(
    token,
    round_number,
    weights,
    bias,
    samples,
    local_accuracy
):

    payload = {
        "round_number": round_number,
        "weights": weights.tolist(),
        "bias": float(bias),
        "samples": int(samples),
        "local_accuracy": float(local_accuracy)
    }

    response = requests.post(
        f"{SERVER_URL}/updates",
        headers=get_headers(token),
        json=payload,
        timeout=REQUEST_TIMEOUT
    )

    response.raise_for_status()

    return response.json()


# ============================================================
# WAIT FOR THE NEXT FEDERATED ROUND
# ============================================================

def wait_for_next_round(token, submitted_round):

    while True:

        response = requests.get(
            f"{SERVER_URL}/status",
            headers=get_headers(token),
            timeout=REQUEST_TIMEOUT
        )

        response.raise_for_status()

        status = response.json()

        current_round = status.get("current_round")

        if current_round is None:
            raise RuntimeError(
                f"Unexpected status response: {status}"
            )

        current_round = int(current_round)

        if current_round > submitted_round:
            print(
                f"\nRound {submitted_round} aggregation completed."
            )
            return

        print(
            f"Waiting for other hospitals in round "
            f"{submitted_round}..."
        )

        time.sleep(POLL_INTERVAL)


# ============================================================
# SAVE HOSPITAL ACCURACY HISTORY
# ============================================================

def save_accuracy_history(history):

    file_path = (
        EXPERIMENTS_DIR
        / f"{HOSPITAL_ID}_dp_accuracy.csv"
    )

    with open(
        file_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "Round",
                "Local_Accuracy",
                "Epsilon",
                "Delta"
            ]
        )

        writer.writeheader()
        writer.writerows(history)

    print(f"\nAccuracy history saved: {file_path}")


# ============================================================
# MAIN PROGRAM
# ============================================================

def main():

    print("\n====================================")
    print(" MEDIFED AI - DIFFERENTIAL PRIVACY")
    print("====================================")

    print("Hospital:", HOSPITAL_ID)

    # Prepare hospital data.
    X_train, X_test, y_train, y_test = (
        create_hospital_data()
    )

    print("Training samples:", len(y_train))
    print("Testing samples:", len(y_test))

    # Authenticate.
    print("\nConnecting to coordinator...")

    token = get_token()

    print("Authentication successful.")

    # Each hospital must start at round 1
    # to account for its complete training run.
    initial_round, _, _ = download_global_model(token)

    if initial_round != 1:
        raise RuntimeError(
            "Coordinator is not at round 1. "
            "Restart the coordinator and start all "
            "three hospital clients together."
        )

    # Create one accountant for the entire training run.
    accountant = RDPAccountant()

    accuracy_history = []

    # ========================================================
    # FEDERATED TRAINING
    # ========================================================

    for expected_round in range(1, TOTAL_ROUNDS + 1):

        print("\n------------------------------------")
        print(f" FEDERATED ROUND {expected_round}")
        print("------------------------------------")

        round_number, global_weights, global_bias = (
            download_global_model(token)
        )

        if round_number != expected_round:
            raise RuntimeError(
                f"Expected round {expected_round}, "
                f"but coordinator is at round {round_number}."
            )

        print("Downloaded global model.")

        # Train locally with DP.
        local_weights, local_bias = train_locally_dp(
            X_train,
            y_train,
            global_weights,
            global_bias,
            accountant
        )

        # Evaluate on the local test dataset.
        local_accuracy = calculate_accuracy(
            X_test,
            y_test,
            local_weights,
            local_bias
        )

        print(
            f"Local accuracy: {local_accuracy:.4f}"
        )

        # Current privacy budget.
        epsilon = accountant.get_epsilon(
            delta=DELTA
        )

        print(
            f"Current epsilon: {epsilon:.4f}"
        )

        # Submit update.
        print("Sending model update to coordinator...")

        result = submit_update(
            token=token,
            round_number=round_number,
            weights=local_weights,
            bias=local_bias,
            samples=len(X_train),
            local_accuracy=local_accuracy
        )

        print("Update submitted:", result)

        accuracy_history.append({
            "Round": round_number,
            "Local_Accuracy": local_accuracy,
            "Epsilon": epsilon,
            "Delta": DELTA
        })

        # Wait until all three hospitals have submitted.
        if expected_round < TOTAL_ROUNDS:

            wait_for_next_round(
                token,
                expected_round
            )

    # ========================================================
    # FINAL PRIVACY REPORT
    # ========================================================

    final_epsilon = accountant.get_epsilon(
        delta=DELTA
    )

    save_accuracy_history(accuracy_history)

    print("\n====================================")
    print(" FINAL PRIVACY REPORT")
    print("====================================")

    print("Hospital:", HOSPITAL_ID)
    print("Completed rounds:", TOTAL_ROUNDS)
    print("Local epochs per round:", LOCAL_EPOCHS)
    print("Noise multiplier:", NOISE_MULTIPLIER)
    print("Gradient clipping norm:", MAX_GRAD_NORM)
    print("Delta:", DELTA)

    print(
        "Final epsilon:",
        round(final_epsilon, 4)
    )

    print("\nTraining completed.")


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    try:
        main()

    except requests.exceptions.ConnectionError:
        print(
            "\nERROR: Cannot connect to the coordinator."
        )
        print(
            "Start the coordinator on port 8001 first."
        )

    except requests.exceptions.HTTPError as error:
        print("\nHTTP ERROR:", error)

        if error.response is not None:
            print("Server response:", error.response.text)

    except Exception as error:
        print("\nERROR:", error)
        raise
