# Heart Disease Prediction AI Microservice

Production-ready FastAPI microservice for predicting heart disease risk using a Random Forest Classifier trained on the UCI Heart Disease dataset.

## Features
- FastAPI REST API with Pydantic input validation
- Out-of-Distribution (OOD) guardrails based on real training data bounds
- Graceful error handling (422 for validation errors, 400 for OOD, no raw 500 crashes)
- Swagger UI documentation at `/docs`

## Tech Stack
- FastAPI, scikit-learn, Pydantic, joblib, uvicorn

## Model
- Random Forest Classifier (n_estimators=100, max_depth=5)
- Trained on 1025 rows, 13 features

## Endpoints
- `POST /predict` — Returns heart disease prediction + probability
- `GET /` — Health check

## Run Locally
\`\`\`bash
pip install -r requirements.txt
uvicorn main:app --reload
\`\`\`
Visit `http://127.0.0.1:8000/docs`

## Testing
See `/screenshots` folder for hostile QA test results (422, 400, 200 scenarios).
# ai_microservice
