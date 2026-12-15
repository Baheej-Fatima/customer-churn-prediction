
import json
import joblib
import sklearn
from pathlib import Path

# Project folder
BASE = Path(__file__).parent

# Model is in the parent project folder
MODEL_PATH = BASE.parent / "random_forest_model.pkl"

# Feature list is inside Final Handover
FEATURE_PATH = BASE / "feature_columns.json"

print("\n========== MODEL INSPECTION ==========")

print("Scikit-learn version:", sklearn.__version__)

# Load model
model = joblib.load(MODEL_PATH)

print("\nModel type:", type(model).__name__)
print("Expected number of features:", model.n_features_in_)

# Actual feature names used during training
if hasattr(model, "feature_names_in_"):

    model_features = list(model.feature_names_in_)

    print("\nActual model feature names:")
    for i, feature in enumerate(model_features, start=1):
        print(i, feature)

else:
    model_features = None
    print("\nModel does not contain feature_names_in_.")

# Load JSON feature list
with open(FEATURE_PATH, "r") as file:
    json_features = json.load(file)

print("\nJSON feature count:", len(json_features))

print("\nJSON feature names:")
for i, feature in enumerate(json_features, start=1):
    print(i, feature)

# Compare feature names
if model_features is not None:

    print("\n========== FEATURE COMPARISON ==========")

    print("\nFeatures missing from JSON:")
    print(set(model_features) - set(json_features))

    print("\nExtra features in JSON:")
    print(set(json_features) - set(model_features))

    print("\nSame order:", model_features == json_features)

print("\n========== INSPECTION COMPLETE ==========")
