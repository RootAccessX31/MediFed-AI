import argparse
import json
from pathlib import Path
import numpy as np

from hospital_gateway.config import GatewayConfig
from hospital_gateway.connectors.csv_connector import load_local_csv
from hospital_gateway.data_validator import validate_training_frame
from hospital_gateway.local_trainer import train_logistic_regression, accuracy

def main():
    parser = argparse.ArgumentParser(description="MediFed AI on-premises local gateway (Stage 1)")
    parser.add_argument("--data-file", required=True, help="CSV path inside this hospital's local environment")
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()

    config = GatewayConfig.from_env()
    frame = load_local_csv(Path(args.data_file), config.feature_columns, config.label_column)
    validate_training_frame(frame, config.feature_columns, config.label_column)

    weights, bias = train_logistic_regression(
        frame, config.feature_columns, config.label_column, epochs=args.epochs
    )
    score = accuracy(frame, config.feature_columns, config.label_column, weights, bias)

    output = config.model_dir / "local_model_stage1.npz"
    np.savez(output, weights=weights, bias=np.asarray(bias))

    # Metadata contains no source rows or patient identifiers.
    metadata = {
        "hospital_id": config.hospital_id,
        "training_rows": int(len(frame)),
        "feature_count": len(config.feature_columns),
        "local_training_accuracy": score,
        "model_file": output.name,
        "stage": "local-only-foundation",
    }
    (config.model_dir / "local_model_stage1_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2))
    print("Local model saved. No network request was made.")

if __name__ == "__main__":
    main()
