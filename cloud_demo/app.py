
import os
import secrets
from pathlib import Path
from datetime import datetime, timedelta, timezone

import jwt
import numpy as np
import pandas as pd

from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "secure_v2_global_model.npz"
HISTORY_PATH = BASE_DIR / "data" / "secure_aggregation_history_v2.csv"

ADMIN_SECRET = os.getenv("MEDIFED_DEMO_ADMIN_SECRET", "")
JWT_SECRET = os.getenv("MEDIFED_DEMO_JWT_SECRET", "")

if len(ADMIN_SECRET) < 32:
    raise RuntimeError("Admin secret must contain at least 32 characters.")

if len(JWT_SECRET) < 32:
    raise RuntimeError("JWT secret must contain at least 32 characters.")

if secrets.compare_digest(ADMIN_SECRET, JWT_SECRET):
    raise RuntimeError("Admin secret and JWT secret must be different.")


app = FastAPI(
    title="MediFed AI Cloud Demo",
    description="Read-only demonstration of federated learning results.",
    version="1.1.0",
)

allowed_origins = [
    origin.strip()
    for origin in os.getenv("MEDIFED_CORS_ORIGINS", "").split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Authorization", "Content-Type"],
)

security = HTTPBearer(auto_error=False)


class LoginRequest(BaseModel):
    secret: str


def require_admin(
    credentials: HTTPAuthorizationCredentials = Depends(security),
):
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(status_code=401, detail="Authentication required.")

    try:
        payload = jwt.decode(
            credentials.credentials,
            JWT_SECRET,
            algorithms=["HS256"],
        )

        if payload.get("role") != "admin":
            raise HTTPException(status_code=403, detail="Access denied.")

        return True

    except jwt.InvalidTokenError:
        raise HTTPException(status_code=401, detail="Invalid or expired token.")


def load_model():
    if not MODEL_PATH.is_file():
        raise RuntimeError("Cloud demo model file is missing.")

    with np.load(MODEL_PATH, allow_pickle=False) as model:
        weights = model["weights"].astype(float).tolist()
        bias = float(model["bias"].item())

    if len(weights) != 8:
        raise RuntimeError("Unexpected model weight count.")

    if not np.isfinite(weights).all() or not np.isfinite(bias):
        raise RuntimeError("Invalid model numerical values.")

    return weights, bias


def load_history():
    if not HISTORY_PATH.is_file():
        raise RuntimeError("Cloud demo history file is missing.")

    df = pd.read_csv(HISTORY_PATH)

    required = ["Round", "Participating_Hospitals", "Aggregation"]

    if not all(column in df.columns for column in required):
        raise RuntimeError("Unexpected experiment history format.")

    return df[required].to_dict(orient="records")


@app.get("/")
def root():
    return {
        "project": "MediFed AI",
        "service": "Read-only Cloud Demo API",
        "status": "running",
    }


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/admin/token")
def admin_login(payload: LoginRequest):
    if not secrets.compare_digest(payload.secret, ADMIN_SECRET):
        raise HTTPException(status_code=401, detail="Invalid admin credentials.")

    now = datetime.now(timezone.utc)

    token = jwt.encode(
        {
            "role": "admin",
            "iat": now,
            "exp": now + timedelta(hours=1),
        },
        JWT_SECRET,
        algorithm="HS256",
    )

    return {
        "access_token": token,
        "token_type": "bearer",
        "expires_in": 3600,
    }


@app.get("/dashboard")
def dashboard(_: bool = Depends(require_admin)):
    try:
        history = load_history()

        if not history:
            raise RuntimeError("Experiment history is empty.")

        completed_rounds = max(int(row["Round"]) for row in history)
        hospitals = ["Hospital_A", "Hospital_B", "Hospital_C"]

        return {
            "project": "MediFed AI",
            "status": "completed",
            "configured_hospitals": hospitals,
            "participating_hospitals": hospitals,
            "configured_hospital_count": 3,
            "participating_hospital_count": 3,
            "current_round": completed_rounds,
            "total_rounds": 10,
            "completed_rounds": completed_rounds,
            "training_finished": completed_rounds >= 10,
            "history": history,
            "demo_mode": True,
            "read_only": True,
        }

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Unable to load demonstration dashboard data.",
        ) from exc


@app.get("/model")
def model(_: bool = Depends(require_admin)):
    try:
        weights, bias = load_model()
        history = load_history()
        current_round = max(int(row["Round"]) for row in history)

        return {
            "weights": weights,
            "bias": bias,
            "current_round": current_round,
            "read_only": True,
        }

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Unable to load demonstration model.",
        ) from exc
