import importlib.util
import os
from pathlib import Path

import numpy as np


CLIENT_PATH = Path(__file__).resolve().parents[1] / "backend" / "secure_hospital_client.py"


def load_client(hospital_id):
    os.environ.update({
        "SERVER_URL": "https://localhost:8003",
        "HOSPITAL_ID": hospital_id,
        "HOSPITAL_A_SECRET": "a" * 24,
        "HOSPITAL_B_SECRET": "b" * 24,
        "HOSPITAL_C_SECRET": "c" * 24,
        "PAIR_AB_SECRET": "ab" * 24,
        "PAIR_AC_SECRET": "ac" * 24,
        "PAIR_BC_SECRET": "bc" * 24,
    })
    name = f"medifed_test_client_{hospital_id}"
    spec = importlib.util.spec_from_file_location(name, CLIENT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_pairwise_masks_cancel_for_same_attempt():
    attempt_id = "11111111-1111-4111-8111-111111111111"
    updates = []
    for hospital in ["Hospital_A", "Hospital_B", "Hospital_C"]:
        client = load_client(hospital)
        updates.append(client.mask_model_update(np.ones(8), 0.25, 3, attempt_id))

    summed_weights = sum(item[0] for item in updates)
    summed_bias = sum(item[1] for item in updates)
    np.testing.assert_allclose(summed_weights, np.full(8, 3.0), atol=1e-12)
    assert abs(summed_bias - 0.75) < 1e-12


def test_attempt_id_changes_pairwise_mask():
    client = load_client("Hospital_A")
    first = client.generate_pairwise_mask("Hospital_B", 3, "11111111-1111-4111-8111-111111111111")
    second = client.generate_pairwise_mask("Hospital_B", 3, "22222222-2222-4222-8222-222222222222")
    assert not np.array_equal(first[0], second[0])
