from pathlib import Path
import numpy as np

BASE = Path("hospital_gateways")

hospitals = {
    "Hospital_A": BASE / "hospital_a",
    "Hospital_B": BASE / "hospital_b",
    "Hospital_C": BASE / "hospital_c",
}

print("MEDIFED AI - HOSPITAL ISOLATION CHECK")
print("=" * 45)

model_paths = []

for hospital, folder in hospitals.items():
    data_file = folder / "data" / "training.csv"
    model_file = folder / "models" / "local_model_stage1.npz"
    metadata_file = folder / "models" / "local_model_stage1_metadata.json"

    print(f"\n{hospital}")
    print("Dataset exists:", data_file.is_file())
    print("Model exists:", model_file.is_file())
    print("Metadata exists:", metadata_file.is_file())

    if not all(p.is_file() for p in [data_file, model_file, metadata_file]):
        raise SystemExit(f"FAIL: Missing files for {hospital}")

    model = np.load(model_file)
    print("Weights shape:", model["weights"].shape)
    print("Weights finite:", np.isfinite(model["weights"]).all())

    if model["weights"].shape != (8,) or not np.isfinite(model["weights"]).all():
        raise SystemExit(f"FAIL: Invalid model for {hospital}")

    model_paths.append(model_file.resolve())

print("\n" + "=" * 45)
print("Unique model files:", len(set(model_paths)))
print("ISOLATION FILE CHECK PASSED")
