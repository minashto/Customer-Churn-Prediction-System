from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd
from pydantic import BaseModel, ConfigDict

app = FastAPI(
    title="Customer Churn Prediction API",
    description="ML-powered API to predict customer churn probability and assign business risk levels.",
    version="1.0.0"
)

# Load trained model
model = joblib.load("models/churn_model.pkl")


# Define Input Schema
class CustomerData(BaseModel):

    model_config = ConfigDict(extra="forbid")
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float


@app.get("/")
def home():
    return {"message": "Churn Prediction API is running"}


@app.post("/predict")
def predict(data: CustomerData):
    input_df = pd.DataFrame([data.dict()])
    
    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]

    risk = "High" if probability > 0.7 else "Medium" if probability > 0.4 else "Low"

    return {
        
        "churn_prediction": int(prediction),
        "churn_probability": round(float(probability), 3),
        "risk_level": risk
    }