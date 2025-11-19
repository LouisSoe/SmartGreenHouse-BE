from flask import Flask, request, jsonify
import numpy as np
from tensorflow import keras
from PIL import Image
import json
import os

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "coffee_leaf_model_resnet50.h5")
LABEL_PATH = os.path.join(BASE_DIR, "labels.json")

model = keras.models.load_model(MODEL_PATH)

with open(LABEL_PATH, "r", encoding="utf-8") as f:
    LABELS = json.load(f)


def preprocess_image(file, target_size=(224, 224)):
    img = Image.open(file).convert("RGB")
    img = img.resize(target_size)
    arr = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)


@app.route("/predict", methods=["POST"])
def predict():
    file = request.files["file"]

    img = preprocess_image(file.stream)
    preds = model.predict(img)[0]

    idx = int(np.argmax(preds))
    confidence = float(preds[idx])
    label_name = LABELS[str(idx)]

    return jsonify({
        "label_index": idx,
        "label_name": label_name,
        "confidence": confidence,
        "probabilities": preds.tolist()
    })


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, debug=True)
