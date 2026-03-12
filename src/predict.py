from pathlib import Path
import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent

model_path = BASE_DIR / "outputs" / "models" / "random_forest_model.pkl"
features_path = BASE_DIR / "outputs" / "models" / "feature_names.pkl"

model = joblib.load(model_path)
feature_names = joblib.load(features_path)

sample_data = {
    "danceability": 0.75,
    "energy": 0.80,
    "key": 5,
    "loudness": -5.5,
    "mode": 1,
    "speechiness": 0.12,
    "acousticness": 0.10,
    "instrumentalness": 0.00,
    "liveness": 0.15,
    "valence": 0.70,
    "tempo": 120.0,
    "duration_ms": 210000,
    "time_signature": 4
}

input_df = pd.DataFrame([sample_data])[feature_names]

prediction = model.predict(input_df)[0]
prediction_proba = model.predict_proba(input_df)[0]

print("Prediction:", prediction)
print("Probability [Disliked, Liked]:", prediction_proba)