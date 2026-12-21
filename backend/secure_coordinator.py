
import os
import hmac
import secrets
import threading
from pathlib import Path
from datetime import datetime, timedelta, timezone

import jwt
import numpy as np
import pandas as pd

from dotenv import load_dotenv

from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel, Field, ConfigDict

from backend.round_store import RoundStore, ConflictError, NotFoundError


# ============================================================
# PATHS AND ENVIRONMENT
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")

MODELS_DIR = BASE_DIR / "models"
EXPERIMENTS_DIR = BASE_DIR / "experiments"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# CONFIGURATION
# ============================================================

FEATURES = 8
TOTAL_ROUNDS = 10

HEARTBEAT_TIMEOUT_SECONDS = 30

HOSPITALS = [
    "Hospital_A",
    "Hospital_B",
    "Hospital_C",
]

JWT_ALGORITHM = "HS256"
# Short-lived access tokens reduce the window in which a stolen token can be used.
JWT_EXPIRY_MINUTES = 15
JWT_ISSUER = "medifed-ai-coordinator"
JWT_AUDIENCE = "medifed-ai-dashboard"
JWT_LEEWAY_SECONDS = 30

JWT_SECRET = os.getenv("MEDIFED_JWT_SECRET", "").strip()

ADMIN_DASHBOARD_SECRET = os.getenv(
    "ADMIN_DASHBOARD_SECRET", ""
).strip()

HOSPITAL_SECRETS = {
    "Hospital_A": os.getenv("HOSPITAL_A_SECRET", "").strip(),
    "Hospital_B": os.getenv("HOSPITAL_B_SECRET", "").strip(),
    "Hospital_C": os.getenv("HOSPITAL_C_SECRET", "").strip(),
}


def validate_configuration():
    """Reject missing, weak, or duplicate credentials."""

    if len(JWT_SECRET) < 32:
        raise RuntimeError(
            "MEDIFED_JWT_SECRET must contain at least 32 characters."
        )

    if len(ADMIN_DASHBOARD_SECRET) < 32:
        raise RuntimeError(
            "ADMIN_DASHBOARD_SECRET must contain at least 32 characters."
        )

    for hospital_id, secret in HOSPITAL_SECRETS.items():
        if len(secret) < 16:
            raise RuntimeError(
                f"{hospital_id} credential is missing or too short."
            )

    all_secrets = [
        JWT_SECRET,
        ADMIN_DASHBOARD_SECRET,
        *HOSPITAL_SECRETS.values(),
    ]

    if len(set(all_secrets)) != len(all_secrets):
        raise RuntimeError(
            "JWT, administrator, and hospital credentials must all be different."
        )


validate_configuration()


# ============================================================
# APPLICATION
# ============================================================

app = FastAPI(
    title="MediFed AI - Secure Aggregation",
    description=(
        "Federated learning coordinator with separate "
        "hospital and administrator authentication."
    ),
    version="1.4",
)

security = HTTPBearer(auto_error=False)

allowed_origins = [
    origin.strip()
    for origin in os.getenv(
        "MEDIFED_CORS_ORIGINS",
        "http://localhost:5173",
    ).split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Authorization", "Content-Type"],
)


# ============================================================
# DURABLE COORDINATOR STATE
# ============================================================

state_lock = threading.RLock()
ROUND_TIMEOUT_SECONDS = int(os.getenv("MEDIFED_ROUND_TIMEOUT_SECONDS", "300"))
round_store = RoundStore(EXPERIMENTS_DIR / "round_store_v2.sqlite3", HOSPITALS)

global_weights = np.zeros(FEATURES, dtype=np.float64)
global_bias = 0.0
training_history = []
hospital_last_seen = {}


def _load_persisted_model_and_round():
    """Restore the last completed global model and establish the active attempt."""
    global global_weights, global_bias
    history_path = EXPERIMENTS_DIR / "secure_aggregation_history_v2.csv"
    if history_path.exists():
        try:
            training_history.extend(pd.read_csv(history_path).to_dict(orient="records"))
        except Exception as exc:
            print(f"Warning: could not load training history: {exc}")

    latest = round_store.latest_round()
    if latest is None:
        round_store.create_round(1, ROUND_TIMEOUT_SECONDS)
        return

    completed = [n for n in range(1, TOTAL_ROUNDS + 1)
                 if (MODELS_DIR / f"secure_v2_round_{n}.npz").exists()]
    if completed:
        last_path = MODELS_DIR / f"secure_v2_round_{max(completed)}.npz"
        with np.load(last_path) as model:
            global_weights = np.asarray(model["weights"], dtype=np.float64)
            global_bias = float(model["bias"])

    if latest["status"] == "COMPLETED":
        next_round = latest["round_number"] + 1
        if next_round <= TOTAL_ROUNDS:
            round_store.create_round(next_round, ROUND_TIMEOUT_SECONDS)
    elif latest["status"] == "ABORTED":
        round_store.create_round(latest["round_number"], ROUND_TIMEOUT_SECONDS)


_load_persisted_model_and_round()


def get_active_round():
    """Return the active attempt; expire stale attempts without aggregating them."""
    latest = round_store.latest_round()
    if latest is None:
        return round_store.create_round(1, ROUND_TIMEOUT_SECONDS)

    if latest["status"] == "COLLECTING":
        deadline = datetime.fromisoformat(latest["deadline_at"])
        if datetime.now(timezone.utc) >= deadline:
            round_store.abort(
                latest["round_number"],
                latest["attempt_id"],
                "Round deadline expired; masked submissions discarded for aggregation.",
            )
            latest = round_store.create_round(
                latest["round_number"],
                ROUND_TIMEOUT_SECONDS,
            )
    elif latest["status"] == "ABORTED":
        latest = round_store.create_round(
            latest["round_number"],
            ROUND_TIMEOUT_SECONDS,
        )

    return latest


def aggregate_if_complete(round_number: int, attempt_id: str):
    """Aggregate only a complete participant set for the exact persisted attempt."""
    global global_weights, global_bias
    record = round_store.get_round(round_number, attempt_id)
    if record["status"] == "COMPLETED":
        return {"message": "Aggregation already completed", "completed_round": round_number}
    if set(record["participating_hospitals"]) != set(HOSPITALS):
        return None
    submissions = round_store.submissions_for_aggregation(round_number, attempt_id)
    if set(submissions) != set(HOSPITALS):
        raise RuntimeError("Persisted submission set does not match configured hospitals")
    summed_weights = np.zeros(FEATURES, dtype=np.float64)
    summed_bias = 0.0
    for hospital in HOSPITALS:
        payload = submissions[hospital]
        weights = np.asarray(payload["masked_weights"], dtype=np.float64)
        bias = float(payload["masked_bias"])
        if weights.shape != (FEATURES,) or not np.all(np.isfinite(weights)) or not np.isfinite(bias):
            raise RuntimeError("Persisted masked update failed validation")
        summed_weights += weights
        summed_bias += bias
    new_weights = summed_weights / len(HOSPITALS)
    new_bias = summed_bias / len(HOSPITALS)
    np.savez(MODELS_DIR / "secure_v2_global_model.npz", weights=new_weights, bias=new_bias)
    np.savez(MODELS_DIR / f"secure_v2_round_{round_number}.npz", weights=new_weights, bias=new_bias)
    round_store.mark_completed(round_number, attempt_id)
    global_weights = new_weights
    global_bias = float(new_bias)
    if not any(int(item.get("Round", -1)) == round_number for item in training_history):
        training_history.append({"Round": round_number, "Participating_Hospitals": len(HOSPITALS), "Aggregation": "Pairwise Masked Mean"})
        pd.DataFrame(training_history).to_csv(EXPERIMENTS_DIR / "secure_aggregation_history_v2.csv", index=False)
    next_round = round_number + 1
    if next_round <= TOTAL_ROUNDS:
        try:
            round_store.create_round(next_round, ROUND_TIMEOUT_SECONDS)
        except ConflictError:
            pass
    print(f"Aggregation completed for round {round_number}")
    return {"message": "Aggregation completed", "completed_round": round_number, "next_round": min(next_round, TOTAL_ROUNDS + 1)}


@app.on_event("startup")
def recover_complete_round_after_restart():
    """Finish a round if all durable submissions arrived before a process crash."""
    with state_lock:
        active = get_active_round()
        if active["status"] == "COLLECTING" and active["received_count"] == len(HOSPITALS):
            aggregate_if_complete(active["round_number"], active["attempt_id"])


# ============================================================
# REQUEST SCHEMAS
# ============================================================

class LoginRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    hospital_id: str = Field(min_length=1, max_length=64)
    secret: str = Field(min_length=1, max_length=256)


class AdminLoginRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    secret: str = Field(min_length=1, max_length=256)


class SecureUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    round_number: int = Field(ge=1, le=TOTAL_ROUNDS)
    attempt_id: str = Field(min_length=36, max_length=36)

    masked_weights: list[float] = Field(
        min_length=FEATURES,
        max_length=FEATURES,
    )

    masked_bias: float


# ============================================================
# TOKEN CREATION
# ============================================================

def create_token(subject: str, role: str) -> str:
    """Create a short-lived JWT for a hospital or administrator."""

    now = datetime.now(timezone.utc)

    payload = {
        "sub": subject,
        "role": role,
        "iss": JWT_ISSUER,
        "aud": JWT_AUDIENCE,
        "jti": secrets.token_urlsafe(24),
        "iat": now,
        "nbf": now,
        "exp": now + timedelta(minutes=JWT_EXPIRY_MINUTES),
    }

    return jwt.encode(
        payload,
        JWT_SECRET,
        algorithm=JWT_ALGORITHM,
    )


def create_hospital_token(hospital_id: str) -> str:
    return create_token(hospital_id, "hospital")


def create_admin_token() -> str:
    return create_token("dashboard_admin", "admin")


# ============================================================
# TOKEN VERIFICATION
# ============================================================

def decode_access_token(token: str):
    """Decode and validate a signed JWT."""

    try:
        return jwt.decode(
            token,
            JWT_SECRET,
            algorithms=[JWT_ALGORITHM],
            issuer=JWT_ISSUER,
            audience=JWT_AUDIENCE,
            leeway=JWT_LEEWAY_SECONDS,
            options={
                "require": [
                    "exp", "iat", "nbf", "sub", "role",
                    "iss", "aud", "jti",
                ],
            },
        )

    except jwt.InvalidTokenError:
        raise HTTPException(
            status_code=401,
            detail="Invalid or expired token",
        )


def verify_token(
    credentials: HTTPAuthorizationCredentials = Depends(security),
):
    """Allow only authenticated hospital identities."""

    if credentials is None:
        raise HTTPException(
            status_code=401,
            detail="Bearer token required",
            headers={"WWW-Authenticate": "Bearer"},
        )

    payload = decode_access_token(credentials.credentials)

    hospital_id = payload.get("sub")

    if (
        payload.get("role") != "hospital"
        or hospital_id not in HOSPITALS
    ):
        raise HTTPException(
            status_code=403,
            detail="Hospital access required",
        )

    return hospital_id


def verify_admin(
    credentials: HTTPAuthorizationCredentials = Depends(security),
):
    """Allow only administrator dashboard identities."""

    if credentials is None:
        raise HTTPException(
            status_code=401,
            detail="Bearer token required",
            headers={"WWW-Authenticate": "Bearer"},
        )

    payload = decode_access_token(credentials.credentials)

    if (
        payload.get("role") != "admin"
        or payload.get("sub") != "dashboard_admin"
    ):
        raise HTTPException(
            status_code=403,
            detail="Administrator access required",
        )

    return "dashboard_admin"


def verify_model_access(
    credentials: HTTPAuthorizationCredentials = Depends(security),
):
    """Allow authenticated hospitals and the dashboard admin to download the global model."""

    if credentials is None:
        raise HTTPException(
            status_code=401,
            detail="Bearer token required",
            headers={"WWW-Authenticate": "Bearer"},
        )

    payload = decode_access_token(credentials.credentials)
    role = payload.get("role")
    subject = payload.get("sub")

    if role == "admin" and subject == "dashboard_admin":
        return subject

    if role == "hospital" and subject in HOSPITALS:
        return subject

    raise HTTPException(
        status_code=403,
        detail="Model access requires an authenticated hospital or administrator",
    )


# ============================================================
# HEARTBEAT STATUS HELPER
# ============================================================

def get_hospital_connectivity():

    now = datetime.now(timezone.utc)

    hospitals = []

    for hospital in HOSPITALS:

        last_seen = hospital_last_seen.get(hospital)

        if last_seen is None:
            status = "offline"
            last_seen_text = None

        else:
            elapsed = (now - last_seen).total_seconds()

            status = (
                "online"
                if elapsed <= HEARTBEAT_TIMEOUT_SECONDS
                else "offline"
            )

            last_seen_text = last_seen.isoformat()

        hospitals.append({
            "hospital_id": hospital,
            "status": status,
            "last_seen": last_seen_text,
        })

    online_count = sum(
        1 for item in hospitals
        if item["status"] == "online"
    )

    return {
        "hospitals": hospitals,
        "online_count": online_count,
        "offline_count": len(HOSPITALS) - online_count,
    }


# ============================================================
# PUBLIC HEALTH CHECK
# ============================================================

@app.get("/")
def home():

    return {
        "project": "MediFed AI",
        "service": "Secure Aggregation Coordinator",
        "status": "running",
    }


# ============================================================
# ADMINISTRATOR LOGIN
# ============================================================

@app.post("/admin/token")
def admin_login(request: AdminLoginRequest):
    """Authenticate the dashboard administrator."""

    if not hmac.compare_digest(
        request.secret,
        ADMIN_DASHBOARD_SECRET,
    ):
        raise HTTPException(
            status_code=401,
            detail="Invalid administrator credentials",
        )

    return {
        "access_token": create_admin_token(),
        "token_type": "bearer",
        "expires_in": JWT_EXPIRY_MINUTES * 60,
        "role": "admin",
    }


# ============================================================
# ADMINISTRATOR DASHBOARD API
# ============================================================

@app.get("/dashboard")
def get_dashboard(
    admin_id: str = Depends(verify_admin),
):

    with state_lock:

        connectivity = get_hospital_connectivity()

        active = get_active_round()
        return {
            "project": "MediFed AI", "service": "Secure Aggregation Coordinator", "status": "running",
            "current_round": min(active["round_number"], TOTAL_ROUNDS), "total_rounds": TOTAL_ROUNDS,
            "configured_hospitals": HOSPITALS, "configured_hospital_count": len(HOSPITALS),
            "participating_hospitals": active["participating_hospitals"],
            "participating_hospital_count": active["received_count"],
            "round_status": active["status"], "attempt_id": active["attempt_id"],
            "completed_rounds": len(training_history),
            "training_finished": active["status"] == "COMPLETED" and active["round_number"] >= TOTAL_ROUNDS,
            "aggregation_method": "Pairwise Masked Mean",
            "online_hospitals": connectivity["online_count"], "offline_hospitals": connectivity["offline_count"],
            "hospital_connectivity": connectivity["hospitals"], "history": list(training_history),
        }


# ============================================================
# HOSPITAL LOGIN
# ============================================================

@app.post("/token")
def login(request: LoginRequest):

    hospital_id = request.hospital_id

    expected_secret = HOSPITAL_SECRETS.get(hospital_id)

    if expected_secret is None:
        raise HTTPException(
            status_code=401,
            detail="Invalid hospital credentials",
        )

    if not hmac.compare_digest(
        request.secret,
        expected_secret,
    ):
        raise HTTPException(
            status_code=401,
            detail="Invalid hospital credentials",
        )

    return {
        "access_token": create_hospital_token(hospital_id),
        "token_type": "bearer",
        "expires_in": JWT_EXPIRY_MINUTES * 60,
    }


# ============================================================
# HOSPITAL HEARTBEAT
# ============================================================

@app.post("/heartbeat")
def hospital_heartbeat(
    hospital_id: str = Depends(verify_token),
):

    now = datetime.now(timezone.utc)

    with state_lock:
        hospital_last_seen[hospital_id] = now

    return {
        "message": "Heartbeat received",
        "hospital_id": hospital_id,
        "status": "online",
        "last_seen": now.isoformat(),
    }


# ============================================================
# HOSPITAL CONNECTIVITY API
# ============================================================

@app.get("/hospital-connectivity")
def hospital_connectivity(
    hospital_id: str = Depends(verify_token),
):

    with state_lock:
        return get_hospital_connectivity()


# ============================================================
# DOWNLOAD GLOBAL MODEL
# ============================================================

@app.get("/model")
def get_model(
    access_id: str = Depends(verify_model_access),
):

    with state_lock:

        active = get_active_round()
        return {
            "current_round": active["round_number"],
            "attempt_id": active["attempt_id"],
            "round_status": active["status"],
            "weights": global_weights.tolist(),
            "bias": float(global_bias),
        }


# ============================================================
# RECEIVE MASKED MODEL UPDATE
# ============================================================

@app.get("/round")
def get_round(
    hospital_id: str = Depends(verify_token),
):
    """Return the active round attempt identifier required for submissions."""
    with state_lock:
        active = get_active_round()
        return {"round_number": active["round_number"], "attempt_id": active["attempt_id"],
                "status": active["status"], "participating_hospitals": active["participating_hospitals"],
                "deadline_at": active["deadline_at"]}


@app.post("/updates")
def receive_update(
    update: SecureUpdate,
    hospital_id: str = Depends(verify_token),
):
    masked_weights = np.asarray(update.masked_weights, dtype=np.float64)
    masked_bias = float(update.masked_bias)
    if masked_weights.shape != (FEATURES,) or not np.all(np.isfinite(masked_weights)):
        raise HTTPException(status_code=400, detail="Masked weights contain invalid values")
    if not np.isfinite(masked_bias):
        raise HTTPException(status_code=400, detail="Masked bias is invalid")

    with state_lock:
        try:
            active = get_active_round()
            if update.round_number != active["round_number"] or update.attempt_id != active["attempt_id"]:
                raise HTTPException(status_code=409, detail="Round or attempt ID is stale; fetch /round again")
            result = round_store.submit(update.round_number, update.attempt_id, hospital_id,
                                        {"masked_weights": masked_weights.tolist(), "masked_bias": masked_bias})
            hospital_last_seen[hospital_id] = datetime.now(timezone.utc)
            if result["received_count"] < len(HOSPITALS):
                return {"message": "Masked update received", "round": update.round_number,
                        "attempt_id": update.attempt_id,
                        "participating_hospitals": result["participating_hospitals"],
                        "waiting_for": len(HOSPITALS) - result["received_count"]}
            aggregated = aggregate_if_complete(update.round_number, update.attempt_id)
            return aggregated or {"message": "Waiting for complete participant set"}
        except (ConflictError, NotFoundError, ValueError) as exc:
            raise HTTPException(status_code=409, detail=str(exc))


# ============================================================
# AUTHENTICATED COORDINATOR STATUS
# ============================================================

@app.get("/status")
def get_status(
    hospital_id: str = Depends(verify_token),
):

    with state_lock:

        active = get_active_round()
        return {
            "current_round": min(active["round_number"], TOTAL_ROUNDS),
            "attempt_id": active["attempt_id"], "round_status": active["status"],
            "total_rounds": TOTAL_ROUNDS,
            "participating_hospitals": active["participating_hospitals"],
            "completed_rounds": len(training_history),
            "training_finished": active["status"] == "COMPLETED" and active["round_number"] >= TOTAL_ROUNDS,
        }


# ============================================================
# AUTHENTICATED TRAINING HISTORY
# ============================================================

@app.get("/history")
def get_history(
    hospital_id: str = Depends(verify_token),
):

    with state_lock:

        return {
            "history": list(training_history),
        }
