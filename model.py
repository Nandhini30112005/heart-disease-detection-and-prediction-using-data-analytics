import tensorflow as tf
import numpy as np
from PIL import Image

# Path to your model
MODEL_PATH = "app/models/best_model.h5"

# Load the model once
model = tf.keras.models.load_model(MODEL_PATH)

def preprocess_image(image):
    image = image.resize((224, 224))  # Adjust if your model uses different size
    image = np.array(image).astype("float32") / 255.0
    image = np.expand_dims(image, axis=0)
    return image

def predict_image(image):
    processed = preprocess_image(image)
    prediction = model.predict(processed)[0][0]  # assuming binary classification
    return float(prediction)

