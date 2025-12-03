from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd
import uvicorn


# 1. Define the Input Shape
# This ensures users send the right data types
class Customer(BaseModel):
    Contract: str
    InternetService: str
    TotalCharges: float


# 2. Load Model
app = FastAPI()
model = joblib.load('model.pkl')


@app.get("/")
def home():
    return {"message": "Churn Prediction API is running!"}


@app.post("/predict")
def predict(data: Customer):
    # Convert input to DataFrame
    input_data = {
        "Contract": data.Contract,
        "InternetService": data.InternetService,
        "TotalCharges": data.TotalCharges
    }
    input_df = pd.DataFrame([input_data])

    # Predict
    prediction = model.predict(input_df)[0]

    return {"churn_prediction": int(prediction)}


# This allows us to run it locally with "python app.py"
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860)