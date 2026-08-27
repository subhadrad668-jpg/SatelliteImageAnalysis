from flask import Flask, render_template, request, jsonify
import tensorflow as tf
import numpy as np
from PIL import Image


# -----------------------------------------
# Create Flask application
# -----------------------------------------

app = Flask(__name__)


# -----------------------------------------
# Load trained CNN model
# -----------------------------------------

MODEL_PATH = "models/eurosat_cnn_baseline.keras"

model = tf.keras.models.load_model(MODEL_PATH)


# -----------------------------------------
# EuroSAT class names
# -----------------------------------------

CLASS_NAMES = [
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake"
]


# -----------------------------------------
# Home page
# -----------------------------------------

@app.route("/")
def home():
    return render_template("index.html")


# -----------------------------------------
# Prediction API
# -----------------------------------------

@app.route("/predict", methods=["POST"])
def predict():

    # Check whether an image was uploaded
    if "image" not in request.files:
        return jsonify({
            "error": "No image uploaded."
        }), 400


    file = request.files["image"]


    # Check filename
    if file.filename == "":
        return jsonify({
            "error": "No image selected."
        }), 400


    try:

        # ---------------------------------
        # Open image
        # ---------------------------------

        image = Image.open(file).convert("RGB")


        # ---------------------------------
        # Resize to model input size
        # ---------------------------------

        image = image.resize((64, 64))


        # ---------------------------------
        # Convert image to NumPy array
        # ---------------------------------

        image_array = np.array(image)


        # ---------------------------------
        # Add batch dimension
        # ---------------------------------

        image_array = np.expand_dims(
            image_array,
            axis=0
        )


        # ---------------------------------
        # Make prediction
        # ---------------------------------

        predictions = model.predict(
            image_array,
            verbose=0
        )[0]


        # ---------------------------------
        # Find top 3 predictions
        # ---------------------------------

        top_indices = np.argsort(
            predictions
        )[::-1][:3]


        top_predictions = []


        for index in top_indices:

            top_predictions.append({
                "class": CLASS_NAMES[index],
                "confidence": round(
                    float(predictions[index] * 100),
                    2
                )
            })


        # ---------------------------------
        # Best prediction
        # ---------------------------------

        best_index = top_indices[0]

        best_class = CLASS_NAMES[best_index]

        best_confidence = (
            predictions[best_index] * 100
        )


        # ---------------------------------
        # All class probabilities
        # ---------------------------------

        probabilities = []

        for i in range(len(CLASS_NAMES)):

            probabilities.append({
                "class": CLASS_NAMES[i],
                "probability": round(
                    float(predictions[i] * 100),
                    2
                )
            })


        # ---------------------------------
        # Send response to frontend
        # ---------------------------------

        return jsonify({

            "prediction": best_class,

            "confidence": round(
                float(best_confidence),
                2
            ),

            "top_predictions": top_predictions,

            "probabilities": probabilities

        })


    except Exception as e:

        return jsonify({
            "error": str(e)
        }), 500


# -----------------------------------------
# Run Flask server
# -----------------------------------------

if __name__ == "__main__":

    app.run(
        debug=True
    )