import joblib
import pandas as pd

model = joblib.load("model.joblib")
row = pd.DataFrame([{
    "N": 90, "P": 42, "K": 43, "temperature": 20.9,
    "humidity": 82.0, "ph": 6.5, "rainfall": 202.9,
}])
print("Crop:", model.predict(row)[0])
print("Confidence:", round(model.predict_proba(row)[0].max(), 3))
print("Steps:", list(model.named_steps))