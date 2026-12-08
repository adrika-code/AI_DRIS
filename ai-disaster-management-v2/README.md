# AI Powered Disaster Management System - v2

New in v2
* **Image Analysis tab**: upload a disaster photo and get
  1. the **disaster type** (Flood / Wildfire / Earthquake / Storm / Landslide / none),
  2. **real-or-fake evidence** (AI-generator markers, editing software, Error Level Analysis heatmap),
  3. **file information**: when it was captured, GPS location + place name + map, camera, software,
     and a best guess whether it is an original camera file or a downloaded / WhatsApp / screenshot copy.
* **Redesigned UI**: tabs, KPI cards, risk gauge, dark mode, drag-and-drop upload, toast messages.

## Run (Windows PowerShell, inside VS Code)

```
python -m venv venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
venv\Scripts\Activate.ps1
pip install -r requirements.txt
cd backend
python app.py
```
Open http://127.0.0.1:5000   (first run trains the text/risk models, ~10 s)

## Optional but recommended: accurate image recognition (CLIP)

Without it, the app works in **basic mode** (simple colour analysis - low reliability).
For real recognition install the CLIP model (one-time ~600 MB download on first image upload):

```
pip install -r requirements-clip.txt
```
If `torch` fails to install on your Python version (very new versions like 3.14 may not be supported yet),
install Python 3.11 or 3.12 for this project. Everything else works without CLIP.
The top bar shows **Image AI: CLIP (accurate)** or **basic mode**.

## Folder structure
```
backend/
  app.py              Flask server + REST API (adds /api/analyze-image, /api/status)
  image_analysis.py   NEW: disaster recognition, metadata reader, authenticity checks, ELA
  data_generator.py   synthetic data for the risk model
  train_models.py     trains risk model + text model
  services.py         live weather, earthquakes, shelters, advice
frontend/index.html   redesigned dashboard
requirements.txt      required packages (adds pillow)
requirements-clip.txt optional packages for CLIP
```

## How the image checks work (explain this in your viva)
* **Disaster type**: CLIP (OpenAI) compares the picture with text descriptions such as
  "a photo of a flood with muddy water covering streets" (zero-shot, no training needed).
* **Metadata (EXIF)**: cameras store capture time, camera model and GPS inside the file. WhatsApp,
  Facebook, screenshots and most websites remove it, so missing metadata suggests a downloaded copy.
* **AI markers**: many AI tools leave their name or an "AI generated" tag in the file or file name.
* **Error Level Analysis (ELA)**: re-save the JPEG and see which areas change most; pasted/edited areas
  often react differently. It is only a hint.
* **Honest limits**: no tool can PROVE an image is real or fake. Metadata can be removed or forged,
  a real photo may be from an older event, and a good AI image can contain no markers.
  That is why the app shows evidence and links to reverse image search (Google Lens, TinEye, Bing).
* Images are processed in memory and never stored.

## Other notes
* Training data for the risk model is still synthetic (Phase 1); relief camps and SMS alerts are demo/simulated.
* Internet is needed for live weather, earthquakes, map tiles and place-name lookup.
