from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestRegressor
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input, decode_predictions
from tensorflow.keras.preprocessing import image
import numpy as np
import random
import os

# ----- FastAPI Setup -----
app = FastAPI(title="Outback Guardian 🐨🔥")

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ----- Models -----
class FireRiskInput(BaseModel):
    ndvi: Optional[float] = None
    temperature: float
    humidity: float
    wind_speed: float

# ----- Phase 1: Data Acquisition -----
fire_csv_path = "backend/data/fire_data.csv"
if os.path.exists(fire_csv_path):
    fire_df = pd.read_csv(fire_csv_path)
else:
    # fallback dummy data
    fire_df = pd.DataFrame([
        {"latitude": -33.86, "longitude": 151.21, "ndvi": 0.2, "temperature": 35, "humidity": 20, "wind_speed": 15},
        {"latitude": -37.81, "longitude": 144.96, "ndvi": 0.1, "temperature": 32, "humidity": 25, "wind_speed": 12},
        {"latitude": -34.92, "longitude": 138.6, "ndvi": 0.3, "temperature": 30, "humidity": 30, "wind_speed": 10}
    ])
# Normalize features
scaler = MinMaxScaler()
fire_df[['ndvi','temperature','humidity','wind_speed']] = scaler.fit_transform(
    fire_df[['ndvi','temperature','humidity','wind_speed']]
)

# Dummy fire risk computation
fire_df['fire_risk'] = 0.4*fire_df['ndvi'] + 0.3*fire_df['temperature'] + 0.3*fire_df['wind_speed']

# Train RandomForest for quick prediction
X = fire_df[['ndvi','temperature','humidity','wind_speed']]
y = fire_df['fire_risk']
fire_model = RandomForestRegressor()
fire_model.fit(X, y)

# Pretrained MobileNetV2 for wildlife classification
mobilenet_model = MobileNetV2(weights='imagenet')
wildlife_folder = "backend/static/wildlife/"
wildlife_species = os.listdir(wildlife_folder) if os.path.exists(wildlife_folder) else []

# ----- Endpoints -----
@app.get("/")
def root():
    return {"message": "Welcome to Outback Guardian API"}

@app.post("/predict_fire_risk")
async def predict_fire_risk(data: FireRiskInput):
    ndvi = data.ndvi
    temperature = data.temperature
    humidity = data.humidity
    wind_speed = data.wind_speed

    # Dummy prediction logic
    risk = "Low"
    if temperature > 35 or wind_speed > 30 or (ndvi is not None and ndvi < 0.3):
        risk = "High"
    elif temperature > 30 or wind_speed > 20 or (ndvi is not None and ndvi < 0.5):
        risk = "Medium"

    return {"risk": risk}

@app.post("/classify_wildlife")
async def classify_wildlife(file: UploadFile = File(...)):
    # Ensure the folder exists
    upload_folder = "backend/static"
    os.makedirs(upload_folder, exist_ok=True)

    # Save uploaded image temporarily
    temp_path = os.path.join(upload_folder, f"temp_{file.filename}")
    with open(temp_path, "wb") as f:
        f.write(await file.read())

    # Preprocess image
    img = image.load_img(temp_path, target_size=(224, 224))
    x = image.img_to_array(img)
    x = np.expand_dims(x, axis=0)
    x = preprocess_input(x)

    preds = mobilenet_model.predict(x)
    species = decode_predictions(preds, top=1)[0][0][1]

    # Cleanup temp file
    os.remove(temp_path)

    return {"species": species, "confidence": float(preds[0][np.argmax(preds)])}

@app.get("/get_map_data")
def get_map_data():
    fire_list = fire_df[['latitude','longitude','fire_risk']].rename(
        columns={'latitude':'lat','longitude':'lon'}
    ).to_dict(orient='records')

    wildlife_list = []
    for species_file in wildlife_species:
        species_name = species_file.split(".")[0]
        wildlife_list.append({
            "lat": -25 + random.uniform(-5,5),
            "lon": 133 + random.uniform(-5,5),
            "species": species_name
        })

    return {"fire_zones": fire_list, "wildlife": wildlife_list}
