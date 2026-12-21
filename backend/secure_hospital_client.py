import os
import time
import hmac
import hashlib
import threading
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from dotenv import load_dotenv
from sklearn.model_selection import train_test_split


# ============================================================
# PROJECT PATHS AND ENVIRONMENT
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

EXPERIMENTS_DIR = BASE_DIR / "experiments"
EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# CONFIGURATION
# ============================================================

SERVER_URL = os.getenv(
    "SERVER_URL",
    "https://localhost:8003",
).rstrip("/")

HOSPITAL_ID = os.getenv("HOSPITAL_ID", "Hospital_A").strip()

HOSPITAL_SECRET_VARIABLES = {
    "Hospital_A": "HOSPITAL_A_SECRET",
    "Hospital_B": "HOSPITAL_B_SECRET",
    "Hospital_C": "HOSPITAL_C_SECRET",
}

HOSPITALS = list(HOSPITAL_SECRET_VARIABLES.keys())

HOSPITAL_SECRET_ENV = HOSPITAL_SECRET_VARIABLES.get(HOSPITAL_ID)
HOSPITAL_SECRET = os.getenv(HOSPITAL_SECRET_ENV, "") if HOSPITAL_SECRET_ENV else ""

FEATURES = 8
TOTAL_ROUNDS = 10

LOCAL_EPOCHS = 5
LEARNING_RATE = 0.01

REQUEST_TIMEOUT = 15
HEARTBEAT_INTERVAL = 10
POLL_INTERVAL = 2

# Trust the configured CA bundle if supplied. Otherwise use the
# coordinator certificate shipped in this project's certs directory.
REQUESTS_CA_BUNDLE = os.getenv("REQUESTS_CA_BUNDLE", "").strip()

if REQUESTS_CA_BUNDLE:
    _ca_path = Path(REQUESTS_CA_BUNDLE).expanduser()
    if not _ca_path.is_absolute():
        _ca_path = BASE_DIR / _ca_path
    TLS_VERIFY = str(_ca_path.resolve())
else:
    TLS_VERIFY = str((BASE_DIR / "certs" / "cert.pem").resolve())


# ============================================================
# CONFIGURATION VALIDATION
# ============================================================

def validate_configuration():
    if not SERVER_URL.startswith("https://"):
        raise ValueError(
            "HTTPS is required. SERVER_URL must start with https://"
        )

    if HOSPITAL_ID not in HOSPITALS:
        raise ValueError("Invalid HOSPITAL_ID")

    if not HOSPITAL_SECRET:
        raise ValueError(
            f"Missing {HOSPITAL_SECRET_VARIABLES.get(HOSPITAL_ID)} "
            "in project .env"
        )

    if len(HOSPITAL_SECRET) < 16:
        raise ValueError("Hospital secret is too short")

    if not Path(TLS_VERIFY).is_file():
        raise FileNotFoundError(
            f"TLS CA certificate file does not exist: {TLS_VERIFY}"
        )


# ============================================================
# PAIRWISE SECRETS
# EDUCATIONAL PROTOTYPE ONLY
# ============================================================

def load_pairwise_secrets():
    if HOSPITAL_ID == "Hospital_A":
        return {
            "Hospital_B": os.getenv("PAIR_AB_SECRET"),
            "Hospital_C": os.getenv("PAIR_AC_SECRET"),
        }

    if HOSPITAL_ID == "Hospital_B":
        return {
            "Hospital_A": os.getenv("PAIR_AB_SECRET"),
            "Hospital_C": os.getenv("PAIR_BC_SECRET"),
        }

    if HOSPITAL_ID == "Hospital_C":
        return {
            "Hospital_A": os.getenv("PAIR_AC_SECRET"),
            "Hospital_B": os.getenv("PAIR_BC_SECRET"),
        }

    raise ValueError("Unknown hospital ID")


PAIRWISE_SECRETS = load_pairwise_secrets()


def validate_pairwise_secrets():
    for peer_id, secret in PAIRWISE_SECRETS.items():
        if not secret or len(secret) < 16:
            raise ValueError(
                f"Missing or weak pairwise secret for {peer_id}"
            )


# ============================================================
# HTTP SESSION AND TOKEN MANAGEMENT
# ============================================================

session = requests.Session()
session.headers.update({"Content-Type": "application/json"})

token_lock = threading.Lock()
access_token = None


def authenticate():
    global access_token

    response = session.post(
        f"{SERVER_URL}/token",
        json={
            "hospital_id": HOSPITAL_ID,
            "secret": HOSPITAL_SECRET,
        },
        timeout=REQUEST_TIMEOUT,
        verify=TLS_VERIFY,
    )
    response.raise_for_status()

    data = response.json()
    if not data.get("access_token"):
        raise RuntimeError(
            "Coordinator did not return an access token"
        )

    access_token = data["access_token"]
    print("Hospital authentication successful.")
    return access_token


def get_token(force_refresh=False):
    global access_token

    with token_lock:
        if access_token is None or force_refresh:
            authenticate()
        return access_token


def authenticated_request(method, endpoint, **kwargs):
    url = f"{SERVER_URL}{endpoint}"
    original_headers = kwargs.pop("headers", {})

    for attempt in range(2):
        token = get_token()
        headers = {
            **original_headers,
            "Authorization": f"Bearer {token}",
        }

        response = session.request(
            method,
            url,
            headers=headers,
            timeout=REQUEST_TIMEOUT,
            verify=TLS_VERIFY,
            **kwargs,
        )

        if response.status_code == 401 and attempt == 0:
            print("Access token expired. Re-authenticating...")
            get_token(force_refresh=True)
            continue

        response.raise_for_status()
        return response

    raise RuntimeError("Authenticated request failed")


# ============================================================
# LOCAL HOSPITAL DATA
# ============================================================

def create_hospital_data():
    hospital_folders = {
        "Hospital_A": "hospital_a",
        "Hospital_B": "hospital_b",
        "Hospital_C": "hospital_c",
    }

    if HOSPITAL_ID not in hospital_folders:
        raise ValueError(f"Unknown hospital: {HOSPITAL_ID}")

    csv_file = (
        BASE_DIR
        / "hospital_gateways"
        / hospital_folders[HOSPITAL_ID]
        / "data"
        / "training.csv"
    )

    if not csv_file.is_file():
        raise FileNotFoundError(
            f"Hospital training dataset not found: {csv_file}"
        )

    print("Loading local hospital dataset:", csv_file)
    df = pd.read_csv(csv_file)

    feature_columns = [
        f"feature_{i}" for i in range(1, FEATURES + 1)
    ]
    required_columns = feature_columns + ["label"]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]
    if missing_columns:
        raise ValueError(
            f"Missing CSV columns: {missing_columns}"
        )

    df = df[required_columns].copy()

    # Reject non-numeric values before converting to NumPy.
    for column in required_columns:
        df[column] = pd.to_numeric(df[column], errors="raise")

    if df.isnull().any().any():
        raise ValueError("Dataset contains missing values.")

    if not np.isfinite(df.to_numpy(dtype=float)).all():
        raise ValueError("Dataset contains invalid numeric values.")

    X = df[feature_columns].to_numpy(dtype=float)
    y = df["label"].to_numpy(dtype=float)

    if not np.isin(y, [0, 1]).all():
        raise ValueError("Labels must contain only 0 and 1.")

    if len(np.unique(y)) != 2:
        raise ValueError(
            "Training CSV must contain examples from both label classes."
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    print("Local dataset loaded successfully.")
    print("Total records:", len(df))
    print("Training records:", len(y_train))
    print("Testing records:", len(y_test))

    return X_train, X_test, y_train, y_test


# ============================================================
# LOGISTIC REGRESSION
# ============================================================

def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z))


def train_locally(X, y, initial_weights, initial_bias):
    weights = np.array(initial_weights, dtype=float).copy()
    bias = float(initial_bias)

    for _ in range(LOCAL_EPOCHS):
        probabilities = sigmoid(X @ weights + bias)
        errors = probabilities - y
        weight_gradient = (X.T @ errors) / len(y)
        bias_gradient = np.mean(errors)

        weights -= LEARNING_RATE * weight_gradient
        bias -= LEARNING_RATE * bias_gradient

    return weights, bias


def calculate_accuracy(X, y, weights, bias):
    probabilities = sigmoid(X @ weights + bias)
    predictions = (probabilities >= 0.5).astype(int)
    return float(np.mean(predictions == y))


# ============================================================
# EDUCATIONAL MASK GENERATOR
# NOT PRODUCTION-REVIEWED CRYPTOGRAPHY
# ============================================================

def generate_normal_values(secret, round_number, attempt_id, count):
    key = secret.encode("utf-8")
    prefix = (
        f"MediFed-AI-mask-v2:{round_number}:{attempt_id}:"
    ).encode("utf-8")

    uniform_values = []
    counter = 0
    required = 2 * ((count + 1) // 2)

    while len(uniform_values) < required:
        message = prefix + str(counter).encode("utf-8")
        digest = hmac.new(key, message, hashlib.sha256).digest()

        for offset in range(0, 32, 8):
            integer = int.from_bytes(
                digest[offset:offset + 8],
                byteorder="big",
            )
            value = ((integer >> 11) + 0.5) / (2 ** 53)
            uniform_values.append(value)

            if len(uniform_values) >= required:
                break

        counter += 1

    normal_values = []
    for index in range(0, required, 2):
        u1 = uniform_values[index]
        u2 = uniform_values[index + 1]
        radius = np.sqrt(-2.0 * np.log(u1))
        angle = 2.0 * np.pi * u2
        normal_values.append(radius * np.cos(angle))
        normal_values.append(radius * np.sin(angle))

    return np.asarray(normal_values[:count], dtype=np.float64)


def generate_pairwise_mask(peer_id, round_number, attempt_id):
    secret = PAIRWISE_SECRETS.get(peer_id)
    if not secret:
        raise ValueError(f"Missing shared secret for {peer_id}")

    values = generate_normal_values(
        secret,
        round_number,
        attempt_id,
        FEATURES + 1,
    )
    return values[:FEATURES], float(values[FEATURES])


def mask_model_update(weights, bias, round_number, attempt_id):
    masked_weights = np.array(weights, dtype=np.float64).copy()
    masked_bias = float(bias)
    own_index = HOSPITALS.index(HOSPITAL_ID)

    for peer_id in HOSPITALS:
        if peer_id == HOSPITAL_ID:
            continue

        peer_index = HOSPITALS.index(peer_id)
        weight_mask, bias_mask = generate_pairwise_mask(
            peer_id,
            round_number,
            attempt_id,
        )

        if own_index < peer_index:
            masked_weights += weight_mask
            masked_bias += bias_mask
        else:
            masked_weights -= weight_mask
            masked_bias -= bias_mask

    return masked_weights, masked_bias


# ============================================================
# COORDINATOR API
# ============================================================

def download_global_model():
    response = authenticated_request("GET", "/model")
    data = response.json()

    weights = np.asarray(data["weights"], dtype=np.float64)
    bias = float(data["bias"])
    round_number = int(data["current_round"])
    attempt_id = data.get("attempt_id")
    round_status = data.get("round_status", "COLLECTING")

    if not attempt_id:
        raise ValueError("Coordinator did not provide an attempt_id")
    if round_status != "COLLECTING":
        raise RuntimeError(
            f"Coordinator round is {round_status}; cannot submit."
        )
    if weights.shape != (FEATURES,):
        raise ValueError("Incorrect global model dimensions")
    if not np.all(np.isfinite(weights)) or not np.isfinite(bias):
        raise ValueError("Global model contains invalid values")

    return round_number, attempt_id, weights, bias


def submit_masked_update(
    round_number,
    attempt_id,
    masked_weights,
    masked_bias,
):
    payload = {
        "round_number": round_number,
        "attempt_id": attempt_id,
        "masked_weights": masked_weights.tolist(),
        "masked_bias": float(masked_bias),
    }
    response = authenticated_request(
        "POST",
        "/updates",
        json=payload,
    )
    return response.json()


def get_coordinator_status():
    response = authenticated_request("GET", "/status")
    return response.json()


# ============================================================
# HEARTBEAT SERVICE
# ============================================================

def heartbeat_loop(stop_event):
    print("Hospital heartbeat service started.")

    while not stop_event.is_set():
        try:
            response = authenticated_request("POST", "/heartbeat")
            data = response.json()
            print(
                f"Heartbeat successful | "
                f"{data.get('hospital_id')} | "
                f"{data.get('status')}"
            )
        except requests.RequestException as error:
            print("Heartbeat connection error:", error)
        except Exception as error:
            print("Heartbeat error:", error)

        stop_event.wait(HEARTBEAT_INTERVAL)

    print("Hospital heartbeat service stopped.")


# ============================================================
# WAIT FOR ROUND AGGREGATION
# ============================================================

def wait_for_round_result(submitted_round, submitted_attempt_id):
    """Wait until this attempt completes or the coordinator replaces it."""
    while True:
        status = get_coordinator_status()
        current_round = int(status["current_round"])
        active_attempt_id = status.get("attempt_id")

        if status.get("training_finished"):
            print(
                f"Federated training completed through round {submitted_round}."
            )
            return "finished"

        if current_round > submitted_round:
            print(f"Round {submitted_round} aggregation completed.")
            return "advanced"

        if (
            current_round == submitted_round
            and active_attempt_id != submitted_attempt_id
        ):
            print(
                f"Round {submitted_round} attempt was replaced. "
                "Retrying with the new attempt ID."
            )
            return "retry"

        print(
            f"Waiting for other hospitals in round {submitted_round}..."
        )
        time.sleep(POLL_INTERVAL)


# ============================================================
# MAIN PROGRAM
# ============================================================

def main():
    print("\n======================================")
    print(" MEDIFED AI - HOSPITAL CLIENT")
    print("======================================")

    validate_configuration()
    validate_pairwise_secrets()

    print("Hospital:", HOSPITAL_ID)
    print("Coordinator:", SERVER_URL)
    print("TLS verification: enabled")

    X_train, X_test, y_train, y_test = create_hospital_data()
    print("Training records:", len(y_train))
    print("Testing records:", len(y_test))

    print("\nConnecting to coordinator...")
    authenticate()

    heartbeat_stop = threading.Event()
    heartbeat_thread = threading.Thread(
        target=heartbeat_loop,
        args=(heartbeat_stop,),
        daemon=True,
    )
    heartbeat_thread.start()

    accuracy_history = []

    try:
        initial_status = get_coordinator_status()
        if initial_status.get("training_finished"):
            print(
                "Coordinator reports that all federated rounds "
                "are already complete."
            )
            return

        expected_round = int(initial_status["current_round"])
        if expected_round < 1 or expected_round > TOTAL_ROUNDS:
            raise RuntimeError(
                "Coordinator returned an invalid round number."
            )

        while expected_round <= TOTAL_ROUNDS:
            print("\n--------------------------------------")
            print(f" FEDERATED ROUND {expected_round}")
            print("--------------------------------------")

            round_number, attempt_id, global_weights, global_bias = (
                download_global_model()
            )
            if round_number != expected_round:
                raise RuntimeError(
                    f"Expected round {expected_round}, "
                    f"received round {round_number}"
                )

            local_weights, local_bias = train_locally(
                X_train,
                y_train,
                global_weights,
                global_bias,
            )
            local_accuracy = calculate_accuracy(
                X_test,
                y_test,
                local_weights,
                local_bias,
            )
            print(f"Local test accuracy: {local_accuracy:.4f}")

            masked_weights, masked_bias = mask_model_update(
                local_weights,
                local_bias,
                round_number,
                attempt_id,
            )
            print("Sending masked update...")
            result = submit_masked_update(
                round_number,
                attempt_id,
                masked_weights,
                masked_bias,
            )
            print("Coordinator response:", result)

            outcome = wait_for_round_result(round_number, attempt_id)
            if outcome == "retry":
                continue

            accuracy_history.append({
                "Round": round_number,
                "Local_Accuracy": local_accuracy,
            })

            if outcome == "finished":
                break

            expected_round = round_number + 1

        output_file = (
            EXPERIMENTS_DIR
            / f"{HOSPITAL_ID}_secure_accuracy.csv"
        )
        pd.DataFrame(accuracy_history).to_csv(
            output_file,
            index=False,
        )

        print("\n======================================")
        print(" FEDERATED TRAINING COMPLETED")
        print("======================================")
        print("Hospital:", HOSPITAL_ID)
        print("Completed rounds:", len(accuracy_history))
        print("Accuracy history:", output_file)

    finally:
        heartbeat_stop.set()
        heartbeat_thread.join(timeout=HEARTBEAT_INTERVAL + 2)


if __name__ == "__main__":
    try:
        main()
    except requests.exceptions.SSLError:
        print(
            "\nTLS ERROR: Certificate verification failed. "
            "Check the coordinator certificate and REQUESTS_CA_BUNDLE."
        )
        raise
    except requests.exceptions.ConnectionError:
        print(
            "\nCONNECTION ERROR: Cannot connect to the coordinator. "
            "Check SERVER_URL and confirm the coordinator is running."
        )
        raise
    except requests.exceptions.HTTPError as error:
        print("\nHTTP ERROR:", error)
        if error.response is not None:
            print("Server response:", error.response.text)
        raise
    except KeyboardInterrupt:
        print("\nHospital client stopped by user.")
    except Exception as error:
        print("\nERROR:", error)
        raise
