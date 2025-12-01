import requests
import json
import os

url = "https://archive-api.open-meteo.com/v1/archive?latitude=51.5074&longitude=-0.1278&start_date=2025-01-01&end_date=2025-05-20&hourly=temperature_2m"

os.makedirs("data", exist_ok=True)
response = requests.get(url).json()

with open("data/raw_data.json", "w") as f:
    json.dump(response, f, indent=4)

print("Data downloaded → data/raw_data.json")
