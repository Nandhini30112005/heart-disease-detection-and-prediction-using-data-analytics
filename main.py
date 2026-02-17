from fastapi import FastAPI, UploadFile, File
from app.predict_utils import predict_risk

app = FastAPI()

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    
    # ⭐ STEP 1: Read uploaded image as bytes
    file_bytes = await file.read()

    # ⭐ STEP 2: Send to prediction function
    result = predict_risk(file_bytes)

    # ⭐ STEP 3: Return result
    return result

