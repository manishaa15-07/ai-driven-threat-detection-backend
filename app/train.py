# app/train.py
import pandas as pd, joblib, os
from app.db import events_col
from app.processor import extract_features
from sklearn.ensemble import IsolationForest

def build_dataset():
    events = list(events_col.find().limit(1000))
    feats = [extract_features(e) for e in events]
    return pd.DataFrame(feats).fillna(0)

if __name__=="__main__":
    df = build_dataset()
    if not df.empty:
        model = IsolationForest(contamination=0.01, random_state=42)
        model.fit(df.values)
        os.makedirs("models", exist_ok=True)
        joblib.dump(model, "models/if_model.joblib")
        print("✅ Model trained and saved.")
    else:
        print("⚠️ Not enough events to train.")
