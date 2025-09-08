# app/db.py
from pymongo import MongoClient
import os

# ⚠️ Replace with your Atlas connection string
DB_URL = os.getenv("MONGO_URL", "mongodb+srv://u23cs035_db_user:a1b2c3d4@cluster0.gikjv1k.mongodb.net/?retryWrites=true&w=majority&appName=Cluster0")

# Connect to MongoDB Atlas
client = MongoClient(DB_URL, tls=True)

# Select database
db = client["threat_db"]  # database
try:
    # The ping command checks the connection
    client.admin.command("ping")
    print("✅ Connected to MongoDB Atlas!")
except Exception as e:
    print("❌ Could not connect to MongoDB:", e)

events_col = db["events"]  # raw events
alerts_col = db["alerts"]  # alerts

def init_db():
    """
    MongoDB creates collections automatically when you first insert data.
    This function is just a placeholder to keep structure consistent.
    """
    print("✅ Connected to MongoDB Atlas")
