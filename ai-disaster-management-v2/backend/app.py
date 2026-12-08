"""
AI Powered Disaster Management System - Flask backend + web dashboard.

Run:  python app.py      then open  http://127.0.0.1:5000
"""
import io
import os
import sqlite3
from datetime import datetime

import joblib
import pandas as pd
from flask import Flask, jsonify, request, send_from_directory

import image_analysis as ia
import services
from data_generator import FEATURES
from train_models import MODEL_DIR, train_all

BASE = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE, "alerts.db")
FRONTEND = os.path.join(BASE, "..", "frontend")

app = Flask(__name__, static_folder=FRONTEND, static_url_path="")
app.config["MAX_CONTENT_LENGTH"] = 15 * 1024 * 1024   # 15 MB upload limit

# ---- load (or train on first run) the models
if not os.path.exists(os.path.join(MODEL_DIR, "risk_model.joblib")):
    print("First run: training models...")
    train_all()
risk_model = joblib.load(os.path.join(MODEL_DIR, "risk_model.joblib"))
text_model = joblib.load(os.path.join(MODEL_DIR, "text_model.joblib"))


# ---- tiny SQLite database for alerts
def db():
    con = sqlite3.connect(DB_PATH)
    con.execute("""CREATE TABLE IF NOT EXISTS alerts(
        id INTEGER PRIMARY KEY AUTOINCREMENT, created TEXT, location TEXT,
        disaster TEXT, level TEXT, message TEXT)""")
    return con


def assess(features):
    """Core AI function: weather/seismic numbers -> disaster type + risk level."""
    X = pd.DataFrame([[float(features[f]) for f in FEATURES]], columns=FEATURES)
    proba = dict(zip(risk_model.classes_, risk_model.predict_proba(X)[0]))
    p_normal = proba.get("Normal", 0.0)
    risk_score = 1 - p_normal
    threats = {k: v for k, v in proba.items() if k != "Normal"}
    top = max(threats, key=threats.get)
    disaster = top if risk_score >= 0.5 or p_normal < max(threats.values()) else "Normal"
    level = services.level_from_score(risk_score if disaster != "Normal" else 1 - p_normal)
    return {
        "disaster": disaster,
        "risk_score": round(risk_score * 100, 1),
        "level": level,
        "probabilities": {k: round(v * 100, 1) for k, v in proba.items()},
        "advice": services.ADVICE[disaster],
        "features": {f: float(features[f]) for f in FEATURES},
    }


# ------------------------------------------------------------------- routes
@app.route("/")
def index():
    return send_from_directory(FRONTEND, "index.html")


@app.route("/api/cities")
def cities():
    return jsonify({k: {"lat": v[0], "lon": v[1]} for k, v in services.CITIES.items()})


@app.route("/api/risk")
def risk_live():
    lat, lon = float(request.args["lat"]), float(request.args["lon"])
    weather, wsrc = services.fetch_weather(lat, lon)
    quakes, qsrc = services.fetch_quakes()
    weather["quake_mag"] = services.nearby_quake_mag(quakes, lat, lon)
    result = assess(weather)
    result.update({"weather_source": wsrc, "quake_source": qsrc,
                   "shelters": services.shelters_near(lat, lon)})
    return jsonify(result)


@app.route("/api/predict", methods=["POST"])
def predict_manual():
    data = request.get_json(force=True)
    try:
        return jsonify(assess({f: data[f] for f in FEATURES}))
    except (KeyError, ValueError):
        return jsonify({"error": "send all of: " + ", ".join(FEATURES)}), 400


@app.route("/api/earthquakes")
def earthquakes():
    quakes, src = services.fetch_quakes()
    return jsonify({"source": src, "quakes": sorted(quakes, key=lambda q: -q["mag"])[:60]})


@app.route("/api/classify-text", methods=["POST"])
def classify_text():
    text = (request.get_json(force=True).get("text") or "").strip()
    if not text:
        return jsonify({"error": "text is empty"}), 400
    proba = dict(zip(text_model.classes_, text_model.predict_proba([text])[0]))
    label = max(proba, key=proba.get)
    return jsonify({"label": label, "confidence": round(proba[label] * 100, 1),
                    "is_disaster": label != "None",
                    "probabilities": {k: round(v * 100, 1) for k, v in proba.items()}})


@app.route("/api/alerts", methods=["GET", "POST"])
def alerts():
    con = db()
    if request.method == "POST":
        d = request.get_json(force=True)
        msg = (f"[SIMULATED SMS/Push] {d.get('level')} {d.get('disaster')} risk at "
               f"{d.get('location')}. Follow instructions of local authorities.")
        con.execute("INSERT INTO alerts(created,location,disaster,level,message) VALUES(?,?,?,?,?)",
                    (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), d.get("location", "?"),
                     d.get("disaster", "?"), d.get("level", "?"), msg))
        con.commit()
    rows = con.execute("SELECT created,location,disaster,level,message FROM alerts "
                       "ORDER BY id DESC LIMIT 20").fetchall()
    con.close()
    return jsonify([dict(zip(["created", "location", "disaster", "level", "message"], r)) for r in rows])


@app.errorhandler(413)
def too_big(_):
    return jsonify({"error": "Image is larger than 15 MB. Please upload a smaller file."}), 413


@app.route("/api/status")
def status():
    return jsonify({"server": "online", "clip": ia.clip_status()})


@app.route("/api/analyze-image", methods=["POST"])
def analyze_image():
    """Upload an image -> disaster type + authenticity checks + file/capture/location information."""
    f = request.files.get("image")
    if f is None or not f.filename:
        return jsonify({"error": "No image received. Choose a JPG, PNG or WebP file."}), 400
    data = f.read()
    try:
        from PIL import Image, ImageOps
        img = Image.open(io.BytesIO(data))
        fmt = img.format
        img.load()
    except Exception:
        return jsonify({"error": "This file is not a readable image (JPG, PNG, WebP supported)."}), 400
    if fmt not in ("JPEG", "PNG", "WEBP", "BMP", "GIF", "TIFF"):
        return jsonify({"error": f"Unsupported image format: {fmt}"}), 400

    try:
        last_mod = float(request.form.get("last_modified") or 0) or None
    except ValueError:
        last_mod = None

    info, ev = ia.read_info(data, img, os.path.basename(f.filename), last_mod)
    upright = ImageOps.exif_transpose(img)
    disaster = ia.classify_disaster(upright)
    disaster["advice"] = services.ADVICE.get(disaster["label"], services.ADVICE["Uncertain"])

    ela_stats, ela_img, ela_note = ia.ela(img, fmt)
    auth = ia.authenticity(ev, ela_stats)
    auth["ela"] = {"stats": ela_stats, "image": ela_img, "note": ela_note}
    auth["search_links"] = [
        {"name": "Google Lens", "url": "https://lens.google.com/"},
        {"name": "TinEye", "url": "https://tineye.com/"},
        {"name": "Bing Visual Search", "url": "https://www.bing.com/visualsearch"},
    ]

    loc = info["location"]
    if loc["lat"] is not None:
        loc["place"] = ia.reverse_geocode(loc["lat"], loc["lon"])
        loc["maps_link"] = f"https://www.openstreetmap.org/?mlat={loc['lat']}&mlon={loc['lon']}#map=14/{loc['lat']}/{loc['lon']}"
        info["nearest_camps"] = services.shelters_near(loc["lat"], loc["lon"])
    return jsonify({"disaster": disaster, "authenticity": auth, "info": info})


@app.route("/api/metrics")
def metrics():
    import json
    with open(os.path.join(MODEL_DIR, "metrics.json")) as f:
        return jsonify(json.load(f))


if __name__ == "__main__":
    app.run(debug=False, port=5000)
