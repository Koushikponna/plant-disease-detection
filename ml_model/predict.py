import tensorflow as tf
import numpy as np
import os
from PIL import Image

# ===== Paths =====
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(CURRENT_DIR)

MODEL_PATH = os.path.join(BASE_DIR, "ml_model", "model.h5")
DATASET_PATH = os.path.join(BASE_DIR, "dataset_small", "train")

# ===== Load Model =====
model = tf.keras.models.load_model(MODEL_PATH)

# ===== Read class names automatically =====
class_names = sorted(os.listdir(DATASET_PATH))

def predict_disease(image_path):

    img = Image.open(image_path).convert("RGB")
    img = img.resize((128,128))
    img = np.array(img)/255.0
    img = np.expand_dims(img,axis=0)

    prediction = model.predict(img, verbose=0)

    index = np.argmax(prediction)
    confidence = float(np.max(prediction))

    disease_name = class_names[index]

    # Clean label for display
    disease_name = disease_name.replace("___"," - ").replace("_"," ")

    return disease_name, confidence