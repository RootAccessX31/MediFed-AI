import json
import numpy as np
from pathlib import Path

BASE = Path("hospital_gateways")

for name in ["hospital_a", "hospital_b", "hospital_c"]:
    folder = BASE / name
    model_path = folder / "models" / "local_model_stage1.npz"
    metadata_path = folder / "models" / "local_model_stage1_metadata.json"

    model = np.load(model_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    print("\n", name.upper())
    print("Metadata hospital:", metadata["hospital_id"])
    print("Training rows:", metadata["training_rows"])
    print("Training accuracy:", metadata["local_training_accuracy"])
    print("Weights:", np.round(model["weights"], 6))
    print("Bias:", float(model["bias"]))

print("\nMODEL COMPARISON COMPLETE")
