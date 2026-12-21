import json
import os
import ssl
import urllib.request
import urllib.error
from dotenv import load_dotenv

load_dotenv(".env")

BASE = "https://localhost:8003"
SSL_CONTEXT = ssl._create_unverified_context()

def request(method, path, payload=None, token=None):
    data = None if payload is None else json.dumps(payload).encode()
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    req = urllib.request.Request(
        BASE + path,
        data=data,
        headers=headers,
        method=method,
    )

    try:
        with urllib.request.urlopen(
            req, context=SSL_CONTEXT, timeout=10
        ) as response:
            body = response.read().decode()
            return response.status, json.loads(body) if body else {}
    except urllib.error.HTTPError as error:
        body = error.read().decode()
        try:
            body = json.loads(body)
        except Exception:
            pass
        return error.code, body

def check(name, actual, expected):
    passed = actual == expected
    print(f"{'PASS' if passed else 'FAIL'} | {name} | HTTP {actual}")
    return passed

results = []

admin_secret = os.getenv("ADMIN_DASHBOARD_SECRET")
if not admin_secret:
    raise SystemExit("ADMIN_DASHBOARD_SECRET is missing from root .env")

# 1. Requests without authentication must be rejected.
status, _ = request("GET", "/dashboard")
results.append(check("Dashboard rejects missing token", status, 401))

status, _ = request("POST", "/heartbeat")
results.append(check("Hospital endpoint rejects missing token", status, 401))

# 2. Administrator login and role checks.
status, data = request(
    "POST", "/admin/token", {"secret": admin_secret}
)
results.append(check("Administrator login", status, 200))

admin_token = data.get("access_token") if status == 200 else None
if not admin_token:
    raise SystemExit("Admin login failed; stopping tests.")

print("Administrator token lifetime:", data.get("expires_in"), "seconds")

status, _ = request("GET", "/dashboard", token=admin_token)
results.append(check("Administrator can access dashboard", status, 200))

status, _ = request("POST", "/heartbeat", token=admin_token)
results.append(check("Administrator cannot use hospital endpoint", status, 403))

# 3. Each hospital authenticates independently.
for hospital in ("Hospital_A", "Hospital_B", "Hospital_C"):
    env_key = hospital.upper() + "_SECRET"
    secret = os.getenv(env_key)

    if not secret:
        print(f"FAIL | {hospital} secret missing from .env")
        results.append(False)
        continue

    status, data = request(
        "POST",
        "/token",
        {"hospital_id": hospital, "secret": secret},
    )
    results.append(check(f"{hospital} login", status, 200))

    token = data.get("access_token") if status == 200 else None
    if not token:
        continue

    status, _ = request("POST", "/heartbeat", token=token)
    results.append(check(f"{hospital} heartbeat", status, 200))

    status, _ = request("GET", "/model", token=token)
    results.append(check(f"{hospital} can access global model", status, 200))

    status, _ = request("GET", "/dashboard", token=token)
    results.append(check(f"{hospital} cannot access admin dashboard", status, 403))

print("\n------------------------------")
print(f"RESULT: {sum(results)}/{len(results)} checks passed")
print("------------------------------")
