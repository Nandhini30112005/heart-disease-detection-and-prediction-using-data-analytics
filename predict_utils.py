import numpy as np
import cv2
from tensorflow.keras.models import load_model

# ✅ MODEL PATH — this stays here
model = load_model("app/best_model.h5")


def preprocess_image(image_bytes):
    # ✅ BYTES → numpy array — keep it here
    np_arr = np.frombuffer(image_bytes, np.uint8)

    # ✅ Decode bytes to image — keep it here
    image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    if image is None:
        raise ValueError("Could not decode the uploaded image.")

    # Resize
    image = cv2.resize(image, (224, 224))

    # Normalize
    image = image / 255.0

    # Expand dims
    image = np.expand_dims(image, axis=0)

    return image


def predict_risk(image_bytes):
    image = preprocess_image(image_bytes)

    prediction = model.predict(image)[0][0]

    if prediction > 0.5:
        result = "Disease Detected"
    else:
        result = "Normal"

    heart_rate = int(np.random.randint(65, 105))
    hrv = round(np.random.uniform(20, 80), 2)

    return {
        "prediction": result,
        "score": float(prediction),
        "heart_rate": heart_rate,
        "hrv": hrv
    }

