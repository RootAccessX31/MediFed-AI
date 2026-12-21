import os
import requests
from dotenv import load_dotenv

load_dotenv(".env")

hospitals = {
    "Hospital_A": (8101, "MEDIFED_HOSPITAL_A_API_KEY"),
    "Hospital_B": (8102, "MEDIFED_HOSPITAL_B_API_KEY"),
    "Hospital_C": (8103, "MEDIFED_HOSPITAL_C_API_KEY"),
}

features = [0.5, 0.4, 0.6, 0.3, 0.7, 0.2, 0.5, 0.8]

all_passed = True

for hospital, (port, key_name) in hospitals.items():
    print(f"\n--- {hospital} ---")
    base = f"http://127.0.0.1:{port}"
    api_key = os.getenv(key_name)

    try:
        if not api_key:
            raise RuntimeError(f"Missing environment key: {key_name}")

        health = requests.get(f"{base}/health", timeout=5)
        health.raise_for_status()
        assert health.json()["hospital_id"] == hospital
        print("PASS: Health endpoint")

        headers = {"X-API-Key": api_key}

        info = requests.get(f"{base}/hospital/info", headers=headers, timeout=5)
        info.raise_for_status()
        assert info.json()["hospital_id"] == hospital
        print("PASS: Correct API key")

        bad = requests.get(
            f"{base}/hospital/info",
            headers={"X-API-Key": "wrong-test-key"},
            timeout=5
        )
        assert bad.status_code == 401
        print("PASS: Incorrect API key rejected")

        metadata = requests.get(
            f"{base}/model/metadata", headers=headers, timeout=5
        )
        metadata.raise_for_status()
        assert metadata.json()["hospital_id"] == hospital
        print("PASS: Model metadata")

        prediction = requests.post(
            f"{base}/predict",
            headers=headers,
            json={"features": features},
            timeout=5
        )
        prediction.raise_for_status()
        result = prediction.json()
        assert result["hospital_id"] == hospital
        assert result["prediction"] in (0, 1)
        print(
            f"PASS: Prediction | Result={result['prediction']} "
            f"| Probability={result['probability']}"
        )

    except Exception as error:
        all_passed = False
        print(f"FAIL: {type(error).__name__}: {error}")

print("\n==============================")
print("ALL HOSPITALS PASSED" if all_passed else "SOME TESTS FAILED")
print("==============================")

if not all_passed:
    raise SystemExit(1)
