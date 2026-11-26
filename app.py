from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
app = FastAPI(title="Telecom Churn Predictor")
model = joblib.load(BASE_DIR / "churn_model.joblib")


class Customer(BaseModel):
    tenure: int = Field(ge=0, description="Months as a customer")
    MonthlyCharges: float = Field(gt=0, description="Monthly charge")
    Contract: Literal["Month-to-month", "One year", "Two year"]
    InternetService: Literal["DSL", "Fiber optic", "No"]


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(BASE_DIR / "static" / "index.html")


@app.post("/predict")
def predict(customer: Customer):
    row = pd.DataFrame([customer.model_dump()])
    probability = float(model.predict_proba(row)[0, 1])
    return {
        "predicted_churn": probability > 0.5,
        "churn_probability": round(probability, 4),
    }
