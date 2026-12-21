
import os
import hmac
import jwt
import numpy as np
import pandas as pd

from datetime import datetime, timedelta, timezone
from fastapi import FastAPI, HTTPException, Depends
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel, Field


# ==========================================
# 1. CONFIGURATION
# ==========================================

app = FastAPI(title="MediFed AI - Iterative FedAvg")

JWT_SECRET = os.getenv(
    "MEDIFED_JWT_SECRET",
    "development-only-secret-change-before-deployment"
)

HOSPITAL_SECRETS = {
    "Hospital_A": os.getenv("HOSPITAL_A_SECRET", "demo-A-change-me"),
    "Hospital_B": os.getenv("HOSPITAL_B_SECRET", "demo-B-change-me"),
    "Hospital_C": os.getenv("HOSPITAL_C_SECRET", "demo-C-change-me")
}

HOSPITALS = list(HOSPITAL_SECRETS.keys())

TOTAL_ROUNDS = 10
FEATURES = 8

security = HTTPBearer()


# ==========================================
# 2. FEDERATED TRAINING STATE
# ==========================================

current_round = 1
completed_round = 0

global_weights = np.zeros(FEATURES)
global_bias = 0.0

round_updates = {}
training_history = []


# ==========================================
# 3. REQUEST MODELS
# ==========================================

class LoginRequest(BaseModel):
    hospital_id: str
    secret: str


class ModelUpdate(BaseModel):
    round_number: int = Field(ge=1, le=TOTAL_ROUNDS)
    weights: list[float] = Field(min_length=8, max_length=8)
    bias: float
    samples: int = Field(gt=0, le=100000)
    local_accuracy: float = Field(ge=0, le=1)


# ==========================================
# 4. AUTHENTICATION
# ==========================================

def create_token(hospital_id):

    payload = {
        "hospital_id": hospital_id,
        "exp": datetime.now(timezone.utc) + timedelta(hours=2)
    }

    return jwt.encode(
        payload,
        JWT_SECRET,
        algorithm="HS256"
    )


def authenticate(
    credentials: HTTPAuthorizationCredentials = Depends(security)
):

    try:

        payload = jwt.decode(
            credentials.credentials,
            JWT_SECRET,
            algorithms=["HS256"]
        )

        hospital = payload.get("hospital_id")

        if hospital not in HOSPITALS:
            raise HTTPException(
                status_code=401,
                detail="Invalid hospital"
            )

        return hospital

    except jwt.InvalidTokenError:

        raise HTTPException(
            status_code=401,
            detail="Invalid or expired token"
        )


# ==========================================
# 5. LOGIN ENDPOINT
# ==========================================

@app.post("/token")
def login(request: LoginRequest):

    expected_secret = HOSPITAL_SECRETS.get(request.hospital_id)

    if expected_secret is None or not hmac.compare_digest(
        request.secret,
        expected_secret
    ):

        raise HTTPException(
            status_code=401,
            detail="Invalid credentials"
        )

    return {
        "access_token": create_token(request.hospital_id),
        "token_type": "bearer"
    }


# ==========================================
# 6. HOME ENDPOINT
# ==========================================

@app.get("/")
def home():

    return {
        "message": "MediFed AI iterative coordinator running",
        "current_round": current_round,
        "completed_round": completed_round,
        "total_rounds": TOTAL_ROUNDS
    }


# ==========================================
# 7. DOWNLOAD GLOBAL MODEL
# ==========================================

@app.get("/model")
def get_global_model(hospital=Depends(authenticate)):

    return {
        "round_number": current_round,
        "weights": global_weights.tolist(),
        "bias": float(global_bias)
    }


# ==========================================
# 8. RECEIVE LOCAL MODEL UPDATES
# ==========================================

@app.post("/updates")
def receive_update(
    update: ModelUpdate,
    hospital=Depends(authenticate)
):

    global current_round
    global completed_round
    global global_weights
    global global_bias
    global round_updates

    if current_round > TOTAL_ROUNDS:

        raise HTTPException(
            status_code=400,
            detail="Training is already completed"
        )

    if update.round_number != current_round:

        raise HTTPException(
            status_code=409,
            detail=f"Expected round {current_round}"
        )

    if hospital in round_updates:

        raise HTTPException(
            status_code=409,
            detail="Hospital already submitted this round"
        )

    # Validate model parameters.
    values = np.array(
        update.weights + [update.bias],
        dtype=float
    )

    if not np.all(np.isfinite(values)):

        raise HTTPException(
            status_code=422,
            detail="Model parameters must be finite"
        )

    if np.linalg.norm(update.weights) > 50 or abs(update.bias) > 50:

        raise HTTPException(
            status_code=422,
            detail="Model update exceeds allowed limits"
        )

    # Store hospital update.
    round_updates[hospital] = {
        "weights": np.array(update.weights, dtype=float),
        "bias": float(update.bias),
        "samples": update.samples,
        "local_accuracy": update.local_accuracy
    }

    response = {
        "message": "Local model update received",
        "hospital": hospital,
        "round": current_round,
        "received_hospitals": len(round_updates),
        "required_hospitals": len(HOSPITALS),
        "aggregation_completed": False
    }

    # ======================================
    # 9. FEDAVG AGGREGATION
    # ======================================

    if len(round_updates) == len(HOSPITALS):

        total_samples = sum(
            item["samples"]
            for item in round_updates.values()
        )

        new_weights = np.zeros(FEATURES)
        new_bias = 0.0

        # Weighted averaging.
        for item in round_updates.values():

            fraction = item["samples"] / total_samples

            new_weights += fraction * item["weights"]

            new_bias += fraction * item["bias"]

        global_weights = new_weights
        global_bias = new_bias

        # Weighted average of reported local accuracies.
        weighted_accuracy = sum(
            item["samples"] * item["local_accuracy"]
            for item in round_updates.values()
        ) / total_samples

        # Record each hospital's reported accuracy.
        history_row = {
            "Round": current_round,
            "Participating_Hospitals": len(round_updates),
            "Total_Samples": total_samples,
            "Weighted_Local_Accuracy": weighted_accuracy
        }

        for hospital_name in HOSPITALS:

            history_row[f"{hospital_name}_Accuracy"] = (
                round_updates[hospital_name]["local_accuracy"]
            )

        training_history.append(history_row)

        completed_round = current_round

        # ==================================
        # 10. SAVE MODEL AND HISTORY
        # ==================================

        os.makedirs("models", exist_ok=True)
        os.makedirs("experiments", exist_ok=True)

        # Save latest global model.
        np.savez(
            "models/network_iterative_global_model.npz",
            weights=global_weights,
            bias=global_bias
        )

        # Save round-specific model snapshot.
        np.savez(
            f"models/global_round_{current_round}.npz",
            weights=global_weights,
            bias=global_bias
        )

        # Save training history.
        pd.DataFrame(training_history).to_csv(
            "experiments/network_federated_rounds.csv",
            index=False
        )

        response["aggregation_completed"] = True
        response["completed_round"] = completed_round
        response["total_samples"] = total_samples
        response["weighted_local_accuracy"] = weighted_accuracy

        # Prepare the next round.
        round_updates = {}
        current_round += 1

    return response


# ==========================================
# 11. TRAINING STATUS
# ==========================================

@app.get("/status")
def get_status(hospital=Depends(authenticate)):

    return {
        "authenticated_hospital": hospital,
        "current_round": current_round,
        "completed_round": completed_round,
        "total_rounds": TOTAL_ROUNDS,
        "submitted_in_current_round": len(round_updates),
        "required_hospitals": len(HOSPITALS),
        "training_completed": current_round > TOTAL_ROUNDS
    }


# ==========================================
# 12. TRAINING HISTORY
# ==========================================

@app.get("/history")
def get_history(hospital=Depends(authenticate)):

    return {
        "training_history": training_history,
        "completed_rounds": completed_round
    }
