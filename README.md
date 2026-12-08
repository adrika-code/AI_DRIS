# 🛰️ AI Powered Disaster Management System

An end-to-end prototype that **detects, verifies, predicts and alerts** for natural disasters using machine learning. It combines live weather and earthquake data, an NLP classifier for emergency posts, and an **image-analysis module** that identifies the disaster in a photo, checks it for signs of AI generation or editing, and reads when and where it was captured.

> Major Project (Phase 1 / v2) · B.Tech Computer Science & Engineering · Graphic Era University, Dehradun

---

## ✨ Features

| Module | What it does |
|---|---|
| **Live risk monitoring** | Fetches live weather (Open-Meteo) and earthquakes (USGS) for a city, then a Random Forest predicts **Flood / Wildfire / Storm / Earthquake / Normal** with a risk score and severity level (Low → Critical). |
| **Image analysis** | Upload a photo to get the **disaster type**, **authenticity evidence** (AI-generator markers, editing software, Error Level Analysis heatmap) and **file details** (capture date, GPS location and place, camera, software, original vs downloaded/WhatsApp/screenshot guess). |
| **What-if simulator** | Move sliders (temperature, rain, wind, quake magnitude) or use presets to see predictions offline. |
| **Post classifier (NLP)** | TF-IDF + Logistic Regression classifies emergency messages as Flood, Wildfire, Earthquake, Storm or not disaster-related. |
| **Alerts & relief camps** | Recommended actions per disaster, nearest (demo) relief camps on a map, and a simulated SMS/push alert log stored in SQLite. |
| **Modern UI** | Tabbed dashboard, risk gauge, dark mode, drag-and-drop upload, responsive layout. |

## 🖼️ Screenshots

> Add your screenshots to `docs/screenshots/` and keep these lines.

| Dashboard | Image Analysis |
|---|---|
| ![Dashboard](docs/screenshots/dashboard.png) | ![Image analysis](docs/screenshots/image-analysis.png) |

## 🧱 Architecture

```
 Open-Meteo API ─┐
 USGS API ───────┼─► Feature extraction ─► Random Forest ──┐
                                                           ├─► Decision engine ─► Flask REST API ─► Web dashboard
 Emergency posts ───► TF-IDF + Logistic Regression ────────┤    (severity,          (Leaflet map,
 Uploaded image ────► CLIP + metadata + ELA ───────────────┘     actions, camps,     simulator, alerts)
                                                                  SQLite alerts)
```

## 🛠️ Tech Stack

- **Language:** Python 3
- **ML / AI:** scikit-learn (Random Forest, TF-IDF, Logistic Regression), pandas, NumPy, Pillow, optional CLIP (PyTorch + Hugging Face Transformers)
- **Backend:** Flask REST API, SQLite
- **Frontend:** HTML, CSS, vanilla JavaScript, Leaflet.js
- **Live data:** Open-Meteo (weather), USGS (earthquakes), Nominatim (place names). All free, no API keys.

## 📁 Project Structure

```
AI_DRIS/
├── README.md
├── requirements.txt          # required packages
├── requirements-clip.txt     # optional: accurate image recognition (CLIP)
├── backend/
│   ├── app.py                # Flask server + REST API
│   ├── image_analysis.py     # disaster recognition, metadata, authenticity checks, ELA
│   ├── data_generator.py     # scenario-based synthetic training data
│   ├── train_models.py       # trains the risk model and text model
│   ├── services.py           # live weather, earthquakes, shelters, advice
│   └── models/               # created automatically on first run
└── frontend/
    └── index.html            # dashboard
```

## 🚀 Getting Started

**Requirements:** Python 3.9+ and an internet connection (for live data and map tiles).

### Windows (PowerShell)

```powershell
git clone https://github.com/adrika-code/AI_DRIS.git
cd AI_DRIS
python -m venv venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
venv\Scripts\Activate.ps1
pip install -r requirements.txt
cd backend
python app.py
```

### macOS / Linux

```bash
git clone https://github.com/adrika-code/AI_DRIS.git
cd AI_DRIS
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cd backend
python3 app.py
```

Open **http://127.0.0.1:5000** in your browser. The first run trains both models automatically (about 10 seconds).

### Optional: accurate image recognition (CLIP)

Without CLIP the image module runs in **basic mode** (simple colour analysis, low reliability). For real recognition:

```bash
pip install -r requirements-clip.txt
```

The model (about 600 MB) downloads once, the first time you upload an image. The top bar shows **Image AI: CLIP (accurate)** when it is active. If `torch` does not install on your Python version, use Python 3.11 or 3.12.

## 🔌 API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/risk?lat=&lon=` | Live data → AI risk assessment + nearest camps |
| POST | `/api/predict` | Risk assessment from manual feature values |
| POST | `/api/classify-text` | Classify an emergency post |
| POST | `/api/analyze-image` | Upload an image → disaster type, authenticity evidence, file info |
| GET | `/api/earthquakes` | Earthquakes from the last 24 hours |
| GET / POST | `/api/alerts` | View / log simulated alerts |
| GET | `/api/status` | Server and image-AI status |
| GET | `/api/metrics` | Model accuracy, confusion matrix, feature importance |

## 🔍 How the Image Checks Work

1. **Disaster type:** CLIP compares the image with text descriptions such as *"a photo of a flood with muddy water covering streets"* (zero-shot, no training needed).
2. **Metadata (EXIF):** cameras store capture time, camera model and GPS in the file. WhatsApp, social media, screenshots and most websites remove it, so missing metadata suggests a downloaded or re-shared copy.
3. **AI markers:** many generators leave their name or an "AI generated" tag in the file or file name.
4. **Error Level Analysis (ELA):** the JPEG is re-saved and the difference is visualised. Edited or pasted areas can react differently from the rest.
5. **Reverse image search:** links to Google Lens, TinEye and Bing help check whether an old photo is being reused.

## 📊 Results (Phase 1)

| Model | Data | Result |
|---|---|---|
| Risk model (Random Forest) | 6,000 synthetic scenario-based samples, 80/20 split | ~98.1% test accuracy |
| Text model (TF-IDF + LogReg) | Template-based corpus | 91.7% on 12 hand-written unseen sentences |

## ⚠️ Limitations (please read)

- The risk model is trained on **synthetic, rule-based data**. The accuracy shows the pipeline works, **not real-world performance**. Retraining on real datasets is the main Phase 2 task.
- **No tool can prove an image is real or fake.** The module reports evidence only. Metadata can be removed or forged, genuine photos can be from older events, and some AI images carry no markers.
- Basic (non-CLIP) image mode is unreliable.
- Relief camps are generated demo locations and alerts are simulated, not real SMS.
- This is a learning prototype, **not** an official early-warning service.
- Uploaded images are processed in memory and are never stored.

## 🗺️ Future Scope

- Train on real datasets (historical rainfall and floods, USGS catalogue, NASA FIRMS fire data)
- Fine-tuned CNN for flood/fire/damage detection in satellite and drone images
- IoT sensor layer (water level, smoke, temperature) posting to the API
- Fine-tuned multilingual transformer for social-media posts
- 24–72 hour forecasting with time-series models
- Real SMS/WhatsApp alerts, user login and admin dashboard, Docker deployment

## 👩‍💻 Author

**Adrika Srivastava**
B.Tech CSE (2023–2027), Graphic Era University, Dehradun

[GitHub](https://github.com/adrika-code) · [LinkedIn](https://www.linkedin.com/in/adrika05)

## 🙏 Data Sources

[Open-Meteo](https://open-meteo.com) · [USGS Earthquake Hazards Program](https://earthquake.usgs.gov) · [OpenStreetMap / Nominatim](https://www.openstreetmap.org) · [Leaflet](https://leafletjs.com) · [OpenAI CLIP](https://github.com/openai/CLIP)
