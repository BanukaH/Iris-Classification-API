# main.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import numpy as np

# Load model on startup
model_data = joblib.load("model.pkl")
model = model_data["model"]
target_names = model_data["target_names"]
feature_names = model_data["feature_names"]

app = FastAPI(
    title="Iris Classification API",
    description="API to predict Iris flower species",
    version="1.0.0"
)

# Input schema
class IrisInput(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float

# Output schema
class PredictionOutput(BaseModel):
    prediction: str
    confidence: float

@app.get("/")
def health_check():
    return {"status": "healthy", "message": "ML Model API is running"}

@app.post("/predict", response_model=PredictionOutput)
def predict(input_data: IrisInput):
    try:
        features = np.array([[input_data.sepal_length,
                              input_data.sepal_width,
                              input_data.petal_length,
                              input_data.petal_width]])
        pred_probs = model.predict_proba(features)[0]
        pred_class = np.argmax(pred_probs)
        prediction = target_names[pred_class]
        confidence = float(np.max(pred_probs))
        return PredictionOutput(prediction=prediction, confidence=confidence)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/model-info")
def model_info():
    return {
        "model_type": "Logistic Regression (with StandardScaler)",
        "problem_type": "classification",
        "features": feature_names.tolist(),
        "classes": target_names.tolist()
    }
