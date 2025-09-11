# app/main.py
from flask import Flask, request, jsonify
from datetime import datetime
from flask_cors import CORS  # Add this import
from app.db import events_col, alerts_col        # package import
from app.processor import process_event          # package import

app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

@app.route("/ingest", methods=["POST"])
def ingest():
    data = request.json
    data["ts"] = datetime.utcnow()
    result = events_col.insert_one(data)
    alert = process_event(data)
    return jsonify({
        "event_id": str(result.inserted_id),
        "alert_created": bool(alert)
    })

@app.route("/alerts", methods=["GET"])
def get_alerts():
    alerts = list(alerts_col.find().sort("ts", -1).limit(20))
    for a in alerts:
        # Convert Mongo ObjectId to string
        a["_id"] = str(a["_id"])
        # If your event has nested ObjectIds, convert them too
        if "event" in a and "_id" in a["event"]:
            a["event"]["_id"] = str(a["event"]["_id"])
    return jsonify(alerts)


if __name__ == "__main__":
    app.run(port=5000, debug=True)
