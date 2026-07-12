from fastapi import FastAPI, HTTPException
import tensorflow as tf
from pydantic import BaseModel
import numpy as np
import os

app = FastAPI(title="VoltVision API")

MODEL_PATH = "./results/lstm/multivariate/lstm_model.h5"
model = None

# We assume a fixed feature input format for the model
# For a multivariate model trained here, sequence tensor shape typically looks like (1, time_steps, features)
# Here a simple wrapper expects a flattened feature array
class ForecastRequest(BaseModel):
    # A list of sequential arrays required for the lag mapping (time_steps * features, 24)
    matrix_vector: list

@app.on_event("startup")
async def load_neural_network():
    # This runs automatically when the web server starts up.
    # It looks for our trained AI 'brain' file (lstm_model.h5) and wakes it up.
    # This way, it is ready to answer prediction questions quickly!
    global model
    if os.path.exists(MODEL_PATH):
        model = tf.keras.models.load_model(MODEL_PATH)
        print("Successfully loaded Keras LSTM Neural Engine.")
    else:
        print("Warning: Network binary not found. Please trigger the training script first.")

@app.get("/")
def home():
    # This is the front page of our API. 
    # If someone visits the main website address, it replies with a friendly status message
    # letting them know the server is active and healthy.
    return {"status": "Active", "engine": "TensorFlow LSTM", "available": model is not None}

@app.post("/predict")
def generate_prediction(data: ForecastRequest):
    # This is where the magic happens!
    # Someone sends us past electricity and weather data over the internet, and this function
    # feeds that data into the AI. The AI calculates the future electricity demand,
    # and we send the calculated answer back.
    if model is None:
        raise HTTPException(status_code=503, detail="The Neural Network has not been trained or loaded.")
    
    try:
        # Re-cast python native arrays back to NumPy tensors
        input_tensor = np.array(data.matrix_vector, dtype=np.float32)
        
        # Ensure it acts as a batch of 1
        if len(input_tensor.shape) == 2:
            input_tensor = np.expand_dims(input_tensor, axis=0)
            
        prediction = model.predict(input_tensor)
        
        # Forecast structure typically returns multiple outputs; we format them elegantly 
        return {"forecast_mw": prediction.tolist()}
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid matrix configuration provided: {str(e)}")

# To deploy locally run:
# uvicorn api:app --host 0.0.0.0 --port 8000
