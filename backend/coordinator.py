
import os
import hmac
import jwt
import numpy as np

from datetime import datetime, timedelta, timezone
from fastapi import FastAPI, HTTPException, Depends
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel, Field


app = FastAPI(title="MediFed AI Coordinator")

# Demo configuration. Use strong environment secrets before deployment.
JWT_SECRET = os.getenv(
    "MEDIFED_JWT_SECRET",
    "development-only-secret-change-before-deployment"
)

JWT_ALGORITHM = "HS256"

HOSPITAL_SECRETS = {
    "Hospital_A": os.getenv("HOSPITAL_A_SECRET", "demo-A-change-me"),
    "Hospital_B": os.getenv("HOSPITAL_B_SECRET", "demo-B-change-me"),
    "Hospital_C": os.getenv("HOSPITAL_C_SECRET", "demo-C-change-me"),
}

EXPECTED_HOSPITALS = list(HOSPITAL_SECRETS.keys())
CURRENT_ROUND = 1
NUMBER_OF_FEATURES = 8

# In-memory storage for this demonstration.
updates = {}
global_model = None

security = HTTPBearer()


class LoginRequest(BaseModel):
    hospital_id: str
    secret: str


class ModelUpdate(BaseModel):
    round_number: int = Field(ge=1)
    weights: list[float] = Field(min_length=8, max_length=8)
    bias: float
    samples: int = Field(gt=0, le=100000)

    def validate_values(self):
        values = self.weights + [self.bias]
        if not all(np.isfinite(value) for value in values):
            raise ValueError("Model parameters must be finite.")
        if np.linalg.norm(self.weights) > 50 or abs(self.bias) > 50:
            raise ValueError("Model update exceeds allowed limits.")


def create_token(hospital_id):
    payload = {
        "hospital_id": hospital_id,
        "exp": datetime.now(timezone.utc) + timedelta(minutes=30)
    }
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)


def get_current_hospital(
    credentials: HTTPAuthorizationCredentials = Depends(security)
):
    try:
        payload = jwt.decode(
            credentials.credentials,
            JWT_SECRET,
            algorithms=[JWT_ALGORITHM]
        )
        hospital_id = payload.get("hospital_id")

        if hospital_id not in EXPECTED_HOSPITALS:
            raise HTTPException(status_code=401, detail="Invalid hospital.")

        return hospital_id

    except jwt.InvalidTokenError:
        raise HTTPException(status_code=401, detail="Invalid or expired token.")


@app.get("/")
def home():
    return {"message": "MediFed AI coordinator is running"}


@app.post("/token")
def login(request: LoginRequest):
    expected_secret = HOSPITAL_SECRETS.get(request.hospital_id)

    if expected_secret is None or not hmac.compare_digest(
        request.secret, expected_secret
    ):
        raise HTTPException(status_code=401, detail="Invalid credentials.")

    return {
        "access_token": create_token(request.hospital_id),
        "token_type": "bearer"
    }


@app.post("/updates")
def receive_update(
    update: ModelUpdate,
    hospital_id: str = Depends(get_current_hospital)
):
    global updates

    try:
        update.validate_values()
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error))

    if update.round_number != CURRENT_ROUND:
        raise HTTPException(status_code=400, detail="Incorrect training round.")

    if hospital_id in updates:
        raise HTTPException(
            status_code=409,
            detail="This hospital has already submitted an update."
        )

    updates[hospital_id] = {
        "weights": np.array(update.weights, dtype=float),
        "bias": float(update.bias),
        "samples": update.samples
    }

    return {
        "message": "Real local model update received",
        "hospital": hospital_id,
        "round": CURRENT_ROUND,
        "update_norm": round(float(np.linalg.norm(update.weights)), 5)
    }


@app.post("/aggregate")
def aggregate_models(
    hospital_id: str = Depends(get_current_hospital)
):
    global global_model

    if len(updates) != len(EXPECTED_HOSPITALS):
        raise HTTPException(
            status_code=400,
            detail=f"Waiting for all hospitals. Received {len(updates)} of {len(EXPECTED_HOSPITALS)}."
        )

    total_samples = sum(item["samples"] for item in updates.values())

    averaged_weights = np.zeros(NUMBER_OF_FEATURES)
    averaged_bias = 0.0

    for item in updates.values():
        proportion = item["samples"] / total_samples
        averaged_weights += proportion * item["weights"]
        averaged_bias += proportion * item["bias"]

    global_model = {
        "weights": averaged_weights,
        "bias": averaged_bias
    }

    os.makedirs("models", exist_ok=True)
    np.savez(
        "models/api_global_model.npz",
        weights=averaged_weights,
        bias=averaged_bias
    )

    return {
        "message": "FedAvg aggregation completed",
        "participating_hospitals": len(updates),
        "total_samples": total_samples,
        "global_weights": averaged_weights.tolist(),
        "global_bias": float(averaged_bias),
        "saved_to": "models/api_global_model.npz"
    }


@app.get("/global-model")
def get_global_model(
    hospital_id: str = Depends(get_current_hospital)
):
    if global_model is None:
        raise HTTPException(status_code=404, detail="Global model not created yet.")

    return {
        "weights": global_model["weights"].tolist(),
        "bias": float(global_model["bias"])
    }


@app.get("/status")
def status(
    hospital_id: str = Depends(get_current_hospital)
):
    return {
        "authenticated_hospital": hospital_id,
        "current_round": CURRENT_ROUND,
        "participating_hospitals": len(updates),
        "submitted_hospitals": list(updates.keys()),
        "aggregation_completed": global_model is not None
    }
