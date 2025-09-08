# app/processor.py
from datetime import datetime, timedelta
from app.db import events_col, alerts_col   # ✅ fixed import
import numpy as np, joblib, os

# Path to anomaly detection model
MODEL_PATH = "models/if_model.joblib"

# Default configuration
CONFIG = {
    "alert_threshold": 70,  # risk score above this triggers alert
    "weights": {
        "rule": 0.6,
        "anomaly": 0.4
    },
    "malicious_ip_list": ["123.45.67.89", "111.222.333.444"]
}

# Load ML model (Isolation Forest)
def load_model():
    return joblib.load(MODEL_PATH) if os.path.exists(MODEL_PATH) else None

# Rule-based detection
def run_rules(event):
    hits = []
    if event.get("action") == "login_failed":
        window = datetime.utcnow() - timedelta(minutes=5)
        count = events_col.count_documents({
            "src_ip": event.get("src_ip"),
            "action": "login_failed",
            "ts": {"$gte": window}
        })
        if count >= 5:
            hits.append({
                "name": "multiple_failed_logins",
                "severity": 80,
                "count": count
            })

    if event.get("src_ip") in CONFIG["malicious_ip_list"]:
        hits.append({"name": "ioc_src_ip", "severity": 90})

    return hits

# Feature extraction
def extract_features(event):
    hour = event["ts"].hour
    msglen = len(event.get("message", ""))
    is_failed = 1 if event.get("action") == "login_failed" else 0

    window = datetime.utcnow() - timedelta(hours=1)
    unique_hosts = len(events_col.distinct("host", {
        "src_ip": event.get("src_ip"),
        "ts": {"$gte": window}
    }))

    return {
        "hour": hour,
        "msglen": msglen,
        "is_failed": is_failed,
        "unique_hosts_1h": unique_hosts
    }

# Anomaly score
def compute_anomaly(features):
    model = load_model()
    if not model:
        return None
    feat_order = ["hour", "msglen", "is_failed", "unique_hosts_1h"]
    x = np.array([features[k] for k in feat_order]).reshape(1, -1)
    score = model.decision_function(x)[0]
    anomaly = float(1.0 / (1.0 + np.exp(score)))
    return anomaly

# Risk calculation
def compute_risk(rule_hits, anomaly):
    w_rule = CONFIG["weights"]["rule"]
    w_anom = CONFIG["weights"]["anomaly"]
    rule_score = max([h["severity"] for h in rule_hits]) if rule_hits else 0
    an = (anomaly or 0) * 100
    return w_rule * rule_score + w_anom * an

# Main processing
def process_event(event):
    rule_hits = run_rules(event)
    features = extract_features(event)
    anomaly = compute_anomaly(features)
    risk = compute_risk(rule_hits, anomaly)

    if risk >= CONFIG["alert_threshold"] or rule_hits:
        alert = {
            "ts": datetime.utcnow(),
            "event": event,
            "rule_hits": rule_hits,
            "features": features,
            "anomaly_score": anomaly,
            "risk": risk,
            "status": "open"
        }
        alerts_col.insert_one(alert)
        return alert
    return None
