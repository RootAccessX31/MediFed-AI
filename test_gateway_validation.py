import pandas as pd
from pathlib import Path
from hospital_gateway.config import GatewayConfig
from hospital_gateway.data_validator import validate_training_frame

config = GatewayConfig.from_env()
source = config.data_dir / "training.csv"

frame = pd.read_csv(source)

print("Hospital:", config.hospital_id)
print("Original rows:", len(frame))

# Test 1: Valid dataset
validate_training_frame(frame, config.feature_columns, config.label_column)
print("TEST 1 PASSED: Valid dataset accepted")

# Test 2: Missing feature column
bad_columns = frame.drop(columns=[config.feature_columns[0]])
try:
    validate_training_frame(bad_columns, config.feature_columns, config.label_column)
    print("TEST 2 FAILED: Missing column was accepted")
except ValueError as error:
    print("TEST 2 PASSED:", error)

# Test 3: Invalid label
bad_labels = frame.copy()
bad_labels.loc[0, config.label_column] = 5
try:
    validate_training_frame(bad_labels, config.feature_columns, config.label_column)
    print("TEST 3 FAILED: Invalid label was accepted")
except ValueError as error:
    print("TEST 3 PASSED:", error)

# Test 4: Infinite feature value
bad_values = frame.copy()
bad_values.loc[0, config.feature_columns[0]] = float("inf")
try:
    validate_training_frame(bad_values, config.feature_columns, config.label_column)
    print("TEST 4 FAILED: Infinite value was accepted")
except ValueError as error:
    print("TEST 4 PASSED:", error)
