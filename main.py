from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
import joblib
import json
import numpy as np
import logging
import os

app = FastAPI(title="Heart Disease Prediction Microservice", version="1.0")

# Logging setup — writes to shared volume for telemetry persistence
LOG_DIR = "/app/logs"
os.makedirs(LOG_DIR, exist_ok=True)

logging.basicConfig(
    filename=os.path.join(LOG_DIR, "predictions.log"),
    level=logging.INFO,
    format="%(asctime)s | %(message)s"
)
prediction_logger = logging.getLogger("predictions")

# Load model, scaler, bounds, feature order 
model = joblib.load("model/heart_model.pkl")
scaler = joblib.load("model/heart_scaler.pkl")
with open("model/bounds.json") as f:
    BOUNDS = json.load(f)
with open("model/feature_order.json") as f:
    FEATURE_ORDER = json.load(f)

# Global validation error handler (422 instead of 500 crash) 
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request, exc):
    return JSONResponse(status_code=422, content={"detail": exc.errors()})

# Input Schema
class HeartInput(BaseModel):
    age: int = Field(..., description="Age in years")
    sex: int = Field(..., description="1 = male, 0 = female")
    cp: int = Field(..., description="Chest pain type (0-3)")
    trestbps: int = Field(..., description="Resting blood pressure")
    chol: int = Field(..., description="Serum cholesterol in mg/dl")
    fbs: int = Field(..., description="Fasting blood sugar > 120 mg/dl (1=true, 0=false)")
    restecg: int = Field(..., description="Resting ECG results (0-2)")
    thalach: int = Field(..., description="Max heart rate achieved")
    exang: int = Field(..., description="Exercise induced angina (1=yes, 0=no)")
    oldpeak: float = Field(..., description="ST depression induced by exercise")
    slope: int = Field(..., description="Slope of peak exercise ST segment")
    ca: int = Field(..., description="Number of major vessels (0-4)")
    thal: int = Field(..., description="Thalassemia (0-3)")

# Output Schema
class PredictionResponse(BaseModel):
    heart_disease_prediction: int
    probability: float

@app.post("/predict", response_model=PredictionResponse)
def predict(data: HeartInput):
    input_dict = data.dict()

    # OOD Guardrail Check (real bounds from training data)
    for feature in FEATURE_ORDER:
        value = input_dict[feature]
        low = BOUNDS[feature]["min"]
        high = BOUNDS[feature]["max"]
        if not (low <= value <= high):
            raise HTTPException(
                status_code=400,
                detail=f"'{feature}' value {value} is out of allowed range [{low}, {high}]"
            )

    # Build array in EXACT training column order
    input_array = np.array([[input_dict[feat] for feat in FEATURE_ORDER]])

    # Scale
    scaled = scaler.transform(input_array)

    # Predict
    prediction = model.predict(scaled)[0]
    probability = model.predict_proba(scaled)[0].max()

    result = PredictionResponse(
        heart_disease_prediction=int(prediction),
        probability=round(float(probability), 4)
    )

    # Log prediction to shared telemetry volume (Day 22 requirement)
    prediction_logger.info(f"input={input_dict} | prediction={result.dict()}")

    return result

@app.get("/health")
def health_check():
    return {"status": "healthy"}

@app.get("/metrics")
def get_metrics():
    log_path = os.path.join(LOG_DIR, "predictions.log")
    if not os.path.exists(log_path):
        return {"total_predictions": 0}
    with open(log_path, "r") as f:
        count = len(f.readlines())
    return {"total_predictions": count}

@app.get("/")
def root():
    return {"message": "Heart Disease Prediction API running. Visit /docs for Swagger UI."}