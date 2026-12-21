# MediFed AI

**Federated Healthcare AI with Independent Hospital Gateways**

MediFed AI is an educational research project exploring federated learning, decentralized model training, healthcare AI APIs, secure aggregation concepts, and hospital-level data isolation.

> Disclaimer: This project uses synthetic data and is not clinically validated. It must not be used for real medical diagnosis, treatment, or patient data.

## Features

### Federated Learning
- Federated coordinator and hospital clients.
- Iterative model aggregation.
- Pairwise masking demonstration.
- Experiment tracking and model evaluation.

### Independent Hospital Gateways
- Three independent hospital gateways.
- Local model training and dataset validation.
- Hospital-specific model storage.
- FastAPI APIs and API-key authentication.
- Model metadata and demonstration predictions.
- Independent audit logging.

### Security Demonstrations
- Separate Windows hospital accounts.
- Hospital-specific filesystem permissions.
- Separate secret files.
- Cross-hospital credential rejection.
- Cross-hospital model-file access restrictions.

### Frontend
- React
- Vite
- Axios
- Recharts

## Architecture

The project contains two separate systems:

1. Federated learning coordinator and hospital clients.
2. Independent hospital gateway APIs.

The independent gateways do not depend on the coordinator for local training or predictions.

## Technology Stack

- Python 3.13
- FastAPI and Uvicorn
- NumPy, Pandas and Scikit-learn
- PyJWT and Python-dotenv
- React and Vite
- Axios and Recharts

## Project Structure

```text
MediFed-AI/
├── backend/
├── hospital_gateway/
│   ├── api/
│   ├── connectors/
│   ├── config.py
│   ├── data_validator.py
│   ├── gateway.py
│   └── local_trainer.py
├── hospital_gateways/
│   ├── hospital_a/
│   ├── hospital_b/
│   └── hospital_c/
├── frontend/
├── tests/
├── requirements.txt
└── README.md



## Installation

Requirements:
- Windows 10 or later
- Python 3.13
- Node.js and npm
- Git

Clone the repository:

```powershell
git clone https://github.com/RootAccessX31/MediFed-AI.git
cd MediFed-AI
```

Create Python environment:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install backend dependencies:

```powershell
pip install -r requirements.txt
```

Install frontend dependencies:

```powershell
cd frontend
npm ci
npm run dev
```

## Configuration

Copy the example environment files:

```powershell
Copy-Item .env.example .env
Copy-Item frontend\.env.example frontend\.env
```

Replace all placeholders with unique credentials. Never commit actual secrets.

## Federated Coordinator

Generate development certificates:

```powershell
python generate_certificate.py
```

Start the coordinator:

```powershell
python -m uvicorn backend.secure_coordinator:app --host 127.0.0.1 --port 8003 --ssl-keyfile certs\key.pem --ssl-certfile certs\cert.pem
```

## Independent Hospital Gateways

Each gateway should run under its corresponding Windows hospital account.

Example for Hospital A:

```cmd
cd /d D:\MediFed-AI
set MEDIFED_HOSPITAL_ID=Hospital_A
D:\MediFed-AI\.venv\Scripts\python.exe -m uvicorn hospital_gateway.api.app:app --host 127.0.0.1 --port 8101
```

| Hospital | Port |
|---|---:|
| Hospital A | 8101 |
| Hospital B | 8102 |
| Hospital C | 8103 |

### API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Health check |
| GET | `/hospital/info` | Hospital information |
| GET | `/model/metadata` | Model metadata |
| POST | `/predict` | Demonstration prediction |

## Testing

```powershell
python test_all_hospital_apis.py
python test_gateway_validation.py
python test_hospital_isolation.py
python -m pytest tests -v
```

## Security and Privacy Limitations

This is an educational prototype, not a production-ready healthcare system.

- Federated learning alone does not guarantee privacy.
- Secure aggregation is not formally cryptographically audited.
- Windows account isolation does not protect against administrator-level compromise.
- Local HTTP APIs must not be exposed to untrusted networks.
- Audit logs are not tamper-proof.
- Production deployment requires additional authorization, TLS, secure key management, monitoring, clinical validation and legal review.

Never use real patient data or upload private hospital artifacts.

## Project Status

Implemented demonstrations include federated learning, independent hospital gateways, local training, dataset validation, API authentication, filesystem isolation testing and audit logging.

Further development is ongoing.

## Author

**RootAccessX31**

GitHub: https://github.com/RootAccessX31
