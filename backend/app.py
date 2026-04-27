from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import numpy as np
import tensorflow as tf
import joblib  # For loading the scaler
import os

# Load your trained model and scaler
MODEL_PATH = r"C:\Users\Aditya\heart_disease_app\backend\backend\my_model.h5"
SCALER_PATH = r"C:\Users\Aditya\heart_disease_app\backend\scaler.pkl"

model = tf.keras.models.load_model(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)  # Load the saved scaler

# Initialize FastAPI app
app = FastAPI()

# Allow CORS for all origins (update if needed)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Replace "*" with specific origins for security in production
    allow_credentials=True,
    allow_methods=["*"],  # Allow all HTTP methods
    allow_headers=["*"],  # Allow all headers
)

# Define input data schema
class HeartDiseaseInput(BaseModel):
    age: int
    sex: int
    cp: int
    trestbps: int
    chol: int
    fbs: int
    restecg: int
    thalach: int
    exang: int
    oldpeak: float
    slope: int
    ca: int
    thal: int

# Preprocessing function
def preprocess_input(input_data: dict):
    try:
        # Convert input data to a numpy array
        input_array = np.array([[
            input_data["age"], input_data["sex"], input_data["cp"], input_data["trestbps"],
            input_data["chol"], input_data["fbs"], input_data["restecg"], input_data["thalach"],
            input_data["exang"], input_data["oldpeak"], input_data["slope"],
            input_data["ca"], input_data["thal"]
        ]])

        # Scale the input using the saved scaler
        scaled_input = scaler.transform(input_array)

        # Reshape for Conv1D model input
        reshaped_input = scaled_input.reshape(1, scaled_input.shape[1], 1)
        return reshaped_input
    except Exception as e:
        raise ValueError(f"Error during preprocessing: {e}")

# API route for prediction
@app.post("/predict/")
def predict(input_data: HeartDiseaseInput):
    try:
        # Convert the input data to a dictionary
        input_dict = input_data.dict()

        # Preprocess the input
        preprocessed_input = preprocess_input(input_dict)

        # Predict with the model
        prediction = model.predict(preprocessed_input)[0][0]  # Get the single output value

        # Map the predicted probability to a label
        heart_disease_prob = float(prediction)  # Probability of Heart Disease
        no_heart_disease_prob = 1 - heart_disease_prob  # Probability of No Heart Disease

        # Return the response
        return {
            "Heart_Disease_Probability": round(heart_disease_prob * 100, 2),
            "No_Heart_Disease_Probability": round(no_heart_disease_prob * 100, 2),
            "Prediction": "Heart Disease" if heart_disease_prob > 0.5 else "No Heart Disease"
        }
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
