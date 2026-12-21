import json
import os
import secrets
from pathlib import Path

import numpy as np
import time

from hospital_gateway.api.audit import (
    create_audit_logger,
    record_api_access,
)

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Depends
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[2]

hospital_id = os.getenv("MEDIFED_HOSPITAL_ID", "").strip()

SECRET_FILES = {
    "Hospital_A": Path(r"D:\MediFed-Secrets\hospital_a.env"),
    "Hospital_B": Path(r"D:\MediFed-Secrets\hospital_b.env"),
    "Hospital_C": Path(r"D:\MediFed-Secrets\hospital_c.env"),
}

if hospital_id not in SECRET_FILES:
    raise RuntimeError("Invalid or missing MEDIFED_HOSPITAL_ID")

secret_file = SECRET_FILES[hospital_id]

if not secret_file.is_file():
    raise RuntimeError("Hospital-specific secret file not found")

load_dotenv(secret_file, override=False)

from hospital_gateway.config import GatewayConfig

config = GatewayConfig.from_env()

audit_logger = create_audit_logger(
    config.hospital_id,
    config.model_dir,
)

API_KEY_VARIABLES = {
    "Hospital_A": "MEDIFED_HOSPITAL_A_API_KEY",
    "Hospital_B": "MEDIFED_HOSPITAL_B_API_KEY",
    "Hospital_C": "MEDIFED_HOSPITAL_C_API_KEY",
}

API_KEY_ENV_NAME = API_KEY_VARIABLES[config.hospital_id]
EXPECTED_API_KEY = os.getenv(API_KEY_ENV_NAME)

if not EXPECTED_API_KEY:
    raise RuntimeError(f"Missing API key configuration: {API_KEY_ENV_NAME}")

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)

def verify_api_key(api_key: str = Depends(api_key_header)):
    if not api_key or not secrets.compare_digest(api_key, EXPECTED_API_KEY):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")
    return True

MODEL_PATH = config.model_dir / "local_model_stage1.npz"
METADATA_PATH = config.model_dir / "local_model_stage1_metadata.json"

app = FastAPI(
    title="MediFed AI - Independent Hospital Gateway",
    description="Standalone local hospital model API",
    version="2.0.0",

)

@app.middleware("http")
async def audit_requests(request, call_next):
    start_time = time.perf_counter()
    status_code = 500

    try:
        response = await call_next(request)
        status_code = response.status_code
        return response

    finally:
        duration_ms = (time.perf_counter() - start_time) * 1000

        record_api_access(
            audit_logger,
            config.hospital_id,
            request.method,
            request.url.path,
            status_code,
            duration_ms,
        )

def load_local_model():
    if not MODEL_PATH.is_file():
        raise RuntimeError("Local model file not found")

    with np.load(MODEL_PATH, allow_pickle=False) as model:
        weights = np.asarray(model["weights"], dtype=float)
        bias = float(model["bias"])

    if weights.shape != (8,) or not np.isfinite(weights).all():
        raise RuntimeError("Invalid local model weights")

    if not np.isfinite(bias):
        raise RuntimeError("Invalid local model bias")

    return weights, bias

def sigmoid(value):
    value = np.clip(value, -500, 500)
    return 1.0 / (1.0 + np.exp(-value))

class PredictionRequest(BaseModel):
    features: list[float] = Field(min_length=8, max_length=8)

@app.get("/health")
def health():
    return {
        "status": "running",
        "hospital_id": config.hospital_id,
        "service": "independent-hospital-gateway",
    }

@app.get("/hospital/info", dependencies=[Depends(verify_api_key)])
def hospital_info():
    return {
        "hospital_id": config.hospital_id,
        "feature_count": len(config.feature_columns),
        "label_column": config.label_column,
        "gateway_mode": "local-only",
    }

@app.get("/model/metadata", dependencies=[Depends(verify_api_key)])
def model_metadata():
    if not METADATA_PATH.is_file():
        raise HTTPException(status_code=404, detail="Model metadata not found")

    try:
        return json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        raise HTTPException(status_code=500, detail="Could not read model metadata")

@app.post("/predict", dependencies=[Depends(verify_api_key)])
def predict(request: PredictionRequest):
    values = np.asarray(request.features, dtype=float)

    if not np.isfinite(values).all():
        raise HTTPException(
            status_code=422,
            detail="Features must contain only finite numbers",
        )

    try:
        weights, bias = load_local_model()
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        raise HTTPException(status_code=503, detail=str(error))

    probability = float(sigmoid(values @ weights + bias))
    prediction = int(probability >= 0.5)

    return {
        "hospital_id": config.hospital_id,
        "prediction": prediction,
        "probability": round(probability, 6),
        "model_source": "local_hospital_model",
    }
