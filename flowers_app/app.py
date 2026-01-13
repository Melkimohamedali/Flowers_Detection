from flask import Flask, render_template, request
import os
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array, load_img

# ============================================================
# CONFIG
# ============================================================
app = Flask(__name__)
UPLOAD_FOLDER = "static/uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Charger le modèle
MODEL_PATH = "flowers_classifier.h5"
model = load_model(MODEL_PATH)

# Classes
class_names = ['daisy', 'dandelion', 'rose', 'sunflower', 'tulip']

IMAGE_SIZE = (150, 150)

# ============================================================
# PAGE D'ACCUEIL
# ============================================================
@app.route("/")
def index():
    return render_template("index.html")

# ============================================================
# PREDICTION
# ============================================================
@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return "Aucune image trouvée"
    
    image = request.files["image"]
    if image.filename == "":
        return "Aucun fichier sélectionné"
    
    # Sauvegarde
    image_path = os.path.join(app.config["UPLOAD_FOLDER"], image.filename)
    image.save(image_path)

    # Prétraitement
    img = load_img(image_path, target_size=IMAGE_SIZE)
    img = img_to_array(img) / 255.0
    img = np.expand_dims(img, axis=0)

    # Prédiction
    pred = model.predict(img)[0]
    class_index = np.argmax(pred)
    confidence = float(pred[class_index]) * 100
    predicted_label = class_names[class_index]

    return render_template(
        "index.html",
        prediction=predicted_label,
        confidence=round(confidence, 2),
        image_path=image_path
    )

# ============================================================
# LANCEMENT
# ============================================================
if __name__ == "__main__":
    app.run(debug=True)
