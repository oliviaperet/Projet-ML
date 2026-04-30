from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Chargement du modèle et du scaler
with open("models/model.pkl", "rb") as f:
    model = pickle.load(f)

with open("models/scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

# ============================================
# PAGE ACCUEIL
# ============================================

@app.route("/")
def index():
    return render_template("index.html")


# ============================================
# PAGE PRÉDICTION
# ============================================

@app.route("/prediction", methods=["GET", "POST"])
def prediction():
    result = None
    if request.method == "POST":
        features = [
            float(request.form["nums_length_fullname"]),
            float(request.form["name_eq_username"]),
            float(request.form["external_url"]),
            float(request.form["is_private"]),
            float(request.form["has_profile_pic"]),
            float(request.form["followers"]),
            float(request.form["following"]),
            float(request.form["posts"]),
            float(request.form["bio_length"]),
            float(request.form["username_digit_ratio"]),
            float(request.form["username_length"]),
        ]
        features_scaled = scaler.transform([features])
        prediction = model.predict(features_scaled)[0]
        result = "🚨 Faux profil détecté !" if prediction == 1 else "✅ Profil réel"
    return render_template("prediction.html", result=result)


# ============================================
# PAGE RÉSULTATS ML
# ============================================

@app.route("/resultats")
def resultats():
    scores = {
        "KNN": 0.910,
        "Decision Tree": 0.918,
        "SVM": 0.929
    }
    return render_template("resultats.html", scores=scores)


if __name__ == "__main__":
    app.run(debug=True)