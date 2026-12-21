
import os
import pandas as pd
import joblib

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

RANDOM_STATE = 42
TOTAL_SAMPLES = 3000

os.makedirs("models", exist_ok=True)
os.makedirs("experiments", exist_ok=True)

print("\n===================================")
print("          MEDIFED AI")
print("  Healthcare AI Demonstration")
print("===================================\n")


# ==========================================
# 2. GENERATE SYNTHETIC DATA
# ==========================================

print("Generating synthetic healthcare data...")

X, y = make_classification(
    n_samples=TOTAL_SAMPLES,
    n_features=8,
    n_informative=5,
    n_redundant=2,
    n_classes=2,
    weights=[0.65, 0.35],
    random_state=RANDOM_STATE
)

feature_names = [
    f"feature_{i}" for i in range(1, 9)
]

dataset = pd.DataFrame(
    X,
    columns=feature_names
)

dataset["risk_label"] = y

print("Dataset generated successfully!")
print("Total records:", len(dataset))


# ==========================================
# 3. CREATE THREE HOSPITAL DATASETS
# ==========================================

print("\nCreating hospital datasets...")

# Shuffle while preserving Pandas DataFrame

shuffled_dataset = dataset.sample(
    frac=1,
    random_state=RANDOM_STATE
).reset_index(drop=True)

# Split into three independent DataFrames

hospital_datasets = [
    shuffled_dataset.iloc[i:i + 1000].copy()
    for i in range(0, TOTAL_SAMPLES, 1000)
]

hospital_names = [
    "Hospital_A",
    "Hospital_B",
    "Hospital_C"
]

for name, data in zip(hospital_names, hospital_datasets):
    print(f"{name}: {len(data)} records")


# ==========================================
# 4. TRAIN EACH HOSPITAL MODEL
# ==========================================

results = []

for hospital_name, hospital_data in zip(
    hospital_names,
    hospital_datasets
):

    print("\n-----------------------------------")
    print("Training:", hospital_name)
    print("-----------------------------------")

    # Separate input features and output labels

    X_local = hospital_data[feature_names]
    y_local = hospital_data["risk_label"]

    # Split training and testing data

    X_train, X_test, y_train, y_test = train_test_split(
        X_local,
        y_local,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y_local
    )

    # Create machine learning pipeline

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000)
    )

    # Train model

    model.fit(X_train, y_train)

    # Make predictions

    predictions = model.predict(X_test)

    # Calculate performance metrics

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test, predictions, zero_division=0
    )

    recall = recall_score(
        y_test, predictions, zero_division=0
    )

    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    # Save trained model

    model_path = f"models/{hospital_name}.joblib"

    joblib.dump(model, model_path)

    # Store results

    results.append({
        "Hospital": hospital_name,
        "Training Samples": len(X_train),
        "Testing Samples": len(X_test),
        "Accuracy": round(accuracy * 100, 2),
        "Precision": round(precision * 100, 2),
        "Recall": round(recall * 100, 2),
        "F1 Score": round(f1 * 100, 2)
    })

    print("Training completed!")
    print("Accuracy:", round(accuracy * 100, 2), "%")
    print("Precision:", round(precision * 100, 2), "%")
    print("Recall:", round(recall * 100, 2), "%")
    print("F1 Score:", round(f1 * 100, 2), "%")

    print("Model saved:", model_path)


# ==========================================
# 5. DISPLAY HOSPITAL COMPARISON
# ==========================================

print("\n===================================")
print("       HOSPITAL COMPARISON")
print("===================================\n")

results_df = pd.DataFrame(results)

print(results_df.to_string(index=False))

# Save comparison results

results_df.to_csv(
    "experiments/local_results.csv",
    index=False
)

print("\nResults saved successfully!")


# ==========================================
# 6. LOAD SAVED MODEL AND TEST
# ==========================================

print("\n===================================")
print("       TESTING SAVED MODEL")
print("===================================\n")

loaded_model = joblib.load(
    "models/Hospital_A.joblib"
)

# Use a sample with the correct feature names

sample = dataset[feature_names].iloc[[0]]

prediction = loaded_model.predict(sample)

print("Predicted risk category:", int(prediction[0]))

print("\n===================================")
print("   MEDIFED AI LESSON 1 COMPLETED")
print("===================================")
