# app/simulate.py
import requests, time, random

URL = "http://localhost:5000/ingest"

def send(event):
    r = requests.post(URL, json=event)
    print(r.json())

for i in range(10):
    ev = {
        "source": "auth",
        "user": "alice",
        "host": "host1",
        "src_ip": "10.0.0.2",
        "action": "login_failed",
        "message": "failed auth"
    }
    send(ev)
    time.sleep(1)
