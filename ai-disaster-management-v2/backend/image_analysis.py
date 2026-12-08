"""
Image analysis for the Disaster Management System (v2).

Three jobs:
  1. classify_disaster()  - WHAT disaster is in the picture?
        * CLIP zero-shot model (accurate)  - used if `torch` + `transformers` are installed
        * colour-analysis fallback ("basic mode") - always available, much less reliable
  2. read_info()          - WHEN / WHERE / HOW the file was created (EXIF, GPS, software, origin guess)
  3. authenticity()       - signs of AI generation / editing (metadata markers, Error Level Analysis)

IMPORTANT (be honest in your viva): no tool can PROVE an image is real or fake.
We report *evidence*. Missing metadata is not proof of fakery, and metadata can be edited.
Images are processed in memory and are never stored on the server.
"""
import base64
import hashlib
import io
import re
from datetime import datetime

import numpy as np
from PIL import ExifTags, Image, ImageChops, ImageOps

Image.MAX_IMAGE_PIXELS = 60_000_000

DISASTER_LABELS = ["Flood", "Wildfire", "Earthquake", "Storm", "Landslide", "None"]

# ------------------------------------------------------------------ 1. CLASSIFY
CLIP_NAME = "openai/clip-vit-base-patch32"
CLIP_PROMPTS = {
    "Flood": ["a photo of a flood with muddy water covering streets and houses",
              "a photo of people wading through flood water",
              "an aerial photo of a flooded town or river overflow"],
    "Wildfire": ["a photo of a wildfire with flames burning a forest",
                 "a photo of thick smoke and fire on a hillside",
                 "a photo of a building on fire with flames"],
    "Earthquake": ["a photo of collapsed buildings and rubble after an earthquake",
                   "a photo of cracked roads and damaged houses after an earthquake",
                   "a photo of destroyed buildings with debris"],
    "Storm": ["a photo of a cyclone or hurricane with fallen trees and storm damage",
              "a photo of a tornado or violent storm with dark clouds",
              "a photo of heavy storm waves and wind damage"],
    "Landslide": ["a photo of a landslide with mud and rocks blocking a road",
                  "a photo of a mountain slope that has collapsed"],
    "None": ["a normal photo of an ordinary street on a regular day",
             "a photo of a peaceful landscape with no disaster",
             "a portrait photo of a person",
             "a photo of a building, room, food or an object"],
}

_clip = {"model": None, "processor": None, "error": None, "tried": False}


def clip_status():
    """Tell the UI which mode is active (does not load the model)."""
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
        installed = True
    except Exception as e:  # not installed
        installed = False
        _clip["error"] = f"{type(e).__name__}: {e}"
    return {"installed": installed, "loaded": _clip["model"] is not None,
            "error": None if installed else _clip["error"], "model": CLIP_NAME}


def _load_clip():
    if _clip["model"] is not None:
        return True
    if _clip["tried"]:
        return False
    _clip["tried"] = True
    try:
        from transformers import CLIPModel, CLIPProcessor
        _clip["processor"] = CLIPProcessor.from_pretrained(CLIP_NAME)
        _clip["model"] = CLIPModel.from_pretrained(CLIP_NAME).eval()
        return True
    except Exception as e:
        _clip["error"] = f"{type(e).__name__}: {e}"
        return False


def aggregate_probs(prompt_probs):
    """prompt_probs: list of probabilities in the order of CLIP_PROMPTS. Sum per disaster class."""
    out, i = {}, 0
    for label, prompts in CLIP_PROMPTS.items():
        out[label] = float(sum(prompt_probs[i:i + len(prompts)]))
        i += len(prompts)
    total = sum(out.values()) or 1.0
    return {k: v / total for k, v in out.items()}


def _classify_clip(img):
    import torch
    prompts = [p for ps in CLIP_PROMPTS.values() for p in ps]
    inputs = _clip["processor"](text=prompts, images=img, return_tensors="pt", padding=True)
    with torch.no_grad():
        logits = _clip["model"](**inputs).logits_per_image
    return aggregate_probs(logits.softmax(dim=1)[0].tolist())


def _classify_basic(img):
    """Very simple colour/texture analysis. Weak - only a fallback when CLIP is not installed."""
    small = ImageOps.fit(img.convert("RGB"), (256, 256))
    hsv = np.asarray(small.convert("HSV")).astype(float)
    h, s, v = hsv[..., 0] * 360 / 255, hsv[..., 1] / 255, hsv[..., 2] / 255
    gray = np.asarray(small.convert("L")).astype(float) / 255
    gy, gx = np.gradient(gray)
    edge = float(np.mean(np.hypot(gx, gy)))

    fire = float(np.mean(((h < 45) | (h > 340)) & (s > 0.55) & (v > 0.6)))
    lower = slice(128, 256)
    muddy = ((h > 15) & (h < 50) & (s > 0.2) & (s < 0.7) & (v > 0.25) & (v < 0.75))[lower]
    blue = ((h > 170) & (h < 250) & (s > 0.15) & (v > 0.25))[lower]
    water = float(np.mean(muddy | blue))
    dark_sky = float(np.mean((s[:100] < 0.25) & (v[:100] < 0.45)))
    rubble = float(np.mean((s < 0.3) & (v > 0.2) & (v < 0.75))) * min(edge * 12, 1.0)

    raw = {"Wildfire": fire * 4.0, "Flood": max(water - 0.35, 0) * 2.2,
           "Storm": max(dark_sky - 0.4, 0) * 2.0, "Earthquake": max(rubble - 0.25, 0) * 2.0,
           "Landslide": 0.0}
    best = max(raw.values())
    raw["None"] = max(0.0, 0.45 - best)
    total = sum(raw.values()) or 1.0
    return {k: v / total for k, v in raw.items()}


def classify_disaster(img):
    mode, note = "basic", None
    if _load_clip():
        probs, mode = _classify_clip(img), "clip"
    else:
        probs = _classify_basic(img)
        note = ("Basic mode (colour analysis) - low reliability. Install the optional CLIP model "
                "for accurate recognition: pip install -r requirements-clip.txt")
    probs = {k: round(v * 100, 1) for k, v in probs.items()}
    label = max(probs, key=probs.get)
    conf = probs[label]
    threshold = 40 if mode == "clip" else 35
    if label != "None" and conf < threshold:
        label, conf = "Uncertain", round(100 - conf, 1)
    return {"label": label, "confidence": conf, "probabilities": probs, "mode": mode,
            "note": note, "model_error": _clip["error"] if mode == "basic" else None}


# ------------------------------------------------------------------- 2. INFO
EDITORS = ["photoshop", "lightroom", "gimp", "snapseed", "canva", "picsart", "facetune", "pixlr",
           "paint.net", "affinity", "capture one", "luminar", "photoscape", "fotor", "vsco", "remini",
           "meitu", "beautyplus", "youcam", "polarr", "adobe express", "illustrator"]
AI_MARKERS = {  # lower-case bytes found in file  ->  readable name
    b"trainedalgorithmicmedia": "IPTC 'AI generated' tag", b"midjourney": "Midjourney",
    b"dall-e": "DALL-E", b"dall\xc2\xb7e": "DALL-E", b"stable diffusion": "Stable Diffusion",
    b"stable-diffusion": "Stable Diffusion", b"adobe firefly": "Adobe Firefly", b"comfyui": "ComfyUI",
    b"automatic1111": "Automatic1111", b"leonardo.ai": "Leonardo.ai", b"playgroundai": "Playground AI",
    b"nightcafe": "NightCafe", b"craiyon": "Craiyon", b"ideogram": "Ideogram",
    b"made with google ai": "Google AI", b"ai-generated": "AI-generated tag", b"ai generated": "AI-generated tag",
    b"generated by ai": "AI-generated tag",
}
AI_NAME_RE = re.compile(r"(midjourney|dall[-_ ]?e|stable[-_ ]?diffusion|firefly|sdxl|leonardo|"
                        r"gemini_generated|chatgpt image|ideogram|craiyon|generated)", re.I)
AI_SIZES = {512, 768, 1024, 1536, 2048}


def _num(v):
    try:
        return float(v)
    except Exception:
        return None


def _dms(v, ref):
    try:
        d, m, s = (float(x) for x in v)
        val = d + m / 60 + s / 3600
        return -val if ref in ("S", "W") else val
    except Exception:
        return None


def _parse_dt(text):
    if not text:
        return None
    text = str(text).strip().replace("\x00", "")
    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y:%m:%d %H:%M:%S%z"):
        try:
            return datetime.strptime(text[:19], fmt[:17] if "%z" in fmt else fmt)
        except Exception:
            continue
    return None


def estimate_jpeg_quality(img):
    q = getattr(img, "quantization", None)
    if not q or 0 not in q:
        return None
    std = [16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69,
           56, 14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81,
           104, 113, 92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99]
    table = list(q[0])
    if len(table) != 64:
        return None
    scale = 100.0 * sum(table) / sum(std)
    quality = 5000 / scale if scale >= 100 else (200 - scale) / 2
    return int(max(1, min(100, round(quality))))


def _filename_hints(name):
    n = name or ""
    hints = []
    if re.match(r"^IMG-\d{8}-WA\d+", n) or "whatsapp" in n.lower():
        hints.append(("WhatsApp", "File name follows WhatsApp's naming pattern, so it was likely received through WhatsApp (WhatsApp removes camera metadata)."))
    if n.lower().startswith(("screenshot", "screen shot", "capture", "snip")):
        hints.append(("Screenshot", "File name looks like a screenshot, so it is not an original camera photo."))
    if n.startswith("FB_IMG") or re.match(r"^\d{6,}_\d{6,}_\d{6,}_n\.", n):
        hints.append(("Facebook", "File name follows Facebook's download pattern."))
    if n.lower().startswith(("received_", "telegram", "photo_20", "photo_1")) or re.match(r"^photo_\d+@", n):
        hints.append(("Messenger/Telegram", "File name looks like it came through a messaging app."))
    if re.match(r"^download( \(\d+\))?\.", n.lower()) or n.lower().startswith(("images", "unsplash", "istock", "shutterstock", "gettyimages", "pexels", "pixabay")):
        hints.append(("Web download", "File name looks like it was saved from a website."))
    if AI_NAME_RE.search(n):
        hints.append(("AI name", "File name contains a word used by AI image generators."))
    return hints


def read_info(data, img, filename, last_modified_ms):
    """Return (info dict, internal evidence dict used by the authenticity step)."""
    fmt = img.format or "?"
    w, h = img.size
    exif = img.getexif()
    tags = {ExifTags.TAGS.get(k, k): v for k, v in exif.items()}
    try:
        exif_ifd = exif.get_ifd(0x8769)
    except Exception:
        exif_ifd = {}
    for k, v in exif_ifd.items():
        tags[ExifTags.TAGS.get(k, k)] = v
    try:
        gps_ifd = exif.get_ifd(0x8825)
    except Exception:
        gps_ifd = {}

    taken = _parse_dt(tags.get("DateTimeOriginal"))
    digitized = _parse_dt(tags.get("DateTimeDigitized"))
    modified = _parse_dt(tags.get("DateTime"))
    make = str(tags.get("Make", "")).replace("\x00", "").strip() or None
    model = str(tags.get("Model", "")).replace("\x00", "").strip() or None
    software = str(tags.get("Software", "")).replace("\x00", "").strip() or None

    lat = lon = None
    if gps_ifd.get(2) and gps_ifd.get(4):
        lat = _dms(gps_ifd[2], gps_ifd.get(1))
        lon = _dms(gps_ifd[4], gps_ifd.get(3))
        if lat is not None and lon is not None and not (-90 <= lat <= 90 and -180 <= lon <= 180):
            lat = lon = None

    exposure = tags.get("ExposureTime")
    fnum, iso, focal = _num(tags.get("FNumber")), tags.get("ISOSpeedRatings") or tags.get("PhotographicSensitivity"), _num(tags.get("FocalLength"))
    camera = {
        "make": make, "model": model, "lens": (str(tags["LensModel"]).strip() if tags.get("LensModel") else None),
        "software": software,
        "exposure": (f"1/{round(1 / float(exposure))} s" if exposure and float(exposure) > 0 and float(exposure) < 1 else (f"{float(exposure):g} s" if exposure else None)),
        "aperture": f"f/{fnum:g}" if fnum else None,
        "iso": str(iso) if iso else None,
        "focal_length": f"{focal:g} mm" if focal else None,
    }

    # text chunks / XMP (PNG, WebP, JPEG) - generators love to leave their name here
    skip = {"icc_profile", "exif", "dpi", "jfif", "jfif_version", "jfif_unit", "jfif_density", "adobe",
            "adobe_transform", "progressive", "progression", "interlace", "gamma", "transparency"}
    text_blob = " ".join(f"{k}={str(v)[:300]}" for k, v in img.info.items()
                         if isinstance(k, str) and k.lower() not in skip and not isinstance(v, (bytes, tuple)))
    text_blob_l = text_blob.lower()
    if any(w in text_blob_l for w in ("parameters=", "prompt=", "negative prompt", "sampler", "workflow=")):
        text_blob_l += " stable diffusion"          # A1111 / ComfyUI write their settings into PNG text

    scan = (data[:524288] + data[-131072:]).lower()   # metadata lives at the start / end of a file
    scan_all = scan + text_blob_l.encode('utf-8', 'ignore')
    ai_found = sorted({name for key, name in AI_MARKERS.items() if key in scan_all})
    c2pa = b"c2pa" in scan and b"jumb" in scan           # Content Credentials = provenance record
    editor_found = next((e for e in EDITORS if e in ((software or "").lower() + " " + text_blob.lower())), None)
    if not editor_found:
        editor_found = next((e for e in ("adobe photoshop", "lightroom", "gimp", "snapseed", "canva", "picsart", "facetune")
                             if e.encode() in scan), None)

    name_hints = _filename_hints(filename)
    has_camera = bool(make or model)
    has_exif = bool(tags)
    dev_mod = datetime.fromtimestamp(last_modified_ms / 1000) if last_modified_ms else None

    # ---- origin guess
    evidence = []
    if has_camera and taken:
        guess = "Looks like an original camera file"
        evidence.append("Camera make/model and the original capture time are stored in the file.")
    elif any(k == "WhatsApp" for k, _ in name_hints):
        guess = "Downloaded / forwarded copy (WhatsApp)"
    elif any(k == "Screenshot" for k, _ in name_hints):
        guess = "Screenshot"
    elif name_hints and not has_camera:
        guess = f"Downloaded / shared copy ({name_hints[0][0]})"
    elif editor_found:
        guess = f"Edited / exported with {editor_found.title()}"
    elif not has_exif:
        guess = "Likely a downloaded or re-shared copy (metadata stripped)"
        evidence.append("No EXIF metadata at all. Cameras always write it; websites and chat apps usually remove it.")
    else:
        guess = "Origin unclear (partial metadata)"
    for _, txt in name_hints:
        evidence.append(txt)
    if editor_found:
        evidence.append(f"Editing software mentioned in the file: {editor_found.title()}.")
    quality = estimate_jpeg_quality(img) if fmt == "JPEG" else None
    if quality is not None and quality < 75:
        evidence.append(f"Estimated JPEG quality is about {quality}%, which suggests the picture was re-compressed (typical of sharing apps).")
    if fmt == "PNG" and not has_exif and not name_hints:
        evidence.append("PNG without camera data: usually a screenshot, graphic or AI-generated image, not a camera photo.")
    if fmt == "WEBP":
        evidence.append("WebP format is mostly produced by websites and apps, rarely by cameras.")

    info = {
        "file": {"name": filename, "format": fmt, "size_kb": round(len(data) / 1024, 1),
                 "dimensions": f"{w} x {h} px", "megapixels": round(w * h / 1e6, 2),
                 "sha256": hashlib.sha256(data).hexdigest(),
                 "jpeg_quality_estimate": quality,
                 "device_last_modified": dev_mod.strftime("%Y-%m-%d %H:%M") if dev_mod else None},
        "capture": {
            "taken": taken.strftime("%d %b %Y, %H:%M:%S") if taken else None,
            "digitized": digitized.strftime("%d %b %Y, %H:%M:%S") if digitized else None,
            "last_edited": modified.strftime("%d %b %Y, %H:%M:%S") if modified else None,
            "note": None if taken else "The capture date is not stored in this file (removed by a website/app or never written)."},
        "camera": camera,
        "location": {"lat": lat, "lon": lon, "place": None,
                     "note": None if lat is not None else "No GPS location stored (phones usually remove it when sharing; many apps do it for privacy)."},
        "origin": {"guess": guess, "evidence": evidence},
    }
    ev = {"has_exif": has_exif, "has_camera": has_camera, "has_gps": lat is not None, "taken": taken,
          "ai_found": ai_found, "editor": editor_found, "software": software, "name_hints": name_hints,
          "quality": quality, "format": fmt, "size": (w, h), "c2pa": c2pa}
    return info, ev


def reverse_geocode(lat, lon):
    import requests
    try:
        r = requests.get("https://nominatim.openstreetmap.org/reverse",
                         params={"format": "jsonv2", "lat": lat, "lon": lon, "zoom": 14},
                         headers={"User-Agent": "AI-Disaster-Mgmt-StudentProject/2.0"}, timeout=6)
        return r.json().get("display_name")
    except Exception:
        return None


# -------------------------------------------------------------- 3. AUTHENTICITY
def ela(img, fmt):
    """Error Level Analysis: re-save at JPEG quality 90 and look at how much each area changes.
    Pasted / edited areas often compress differently from the rest of the picture."""
    w, h = img.size
    if w * h > 16_000_000:
        return None, None, "Image is too large for Error Level Analysis."
    rgb = img.convert("RGB")
    buf = io.BytesIO()
    rgb.save(buf, "JPEG", quality=90)
    buf.seek(0)
    diff = ImageChops.difference(rgb, Image.open(buf).convert("RGB"))
    arr = np.asarray(diff).astype(float).mean(axis=2)

    gh, gw = max(arr.shape[0] // 6, 1), max(arr.shape[1] // 6, 1)
    tiles = np.array([arr[i * gh:(i + 1) * gh, j * gw:(j + 1) * gw].mean() for i in range(6) for j in range(6)])
    cv = float(tiles.std() / (tiles.mean() + 1e-6))
    stats = {"mean": round(float(arr.mean()), 2), "p99": round(float(np.percentile(arr, 99)), 2),
             "unevenness": round(cv, 2)}

    gray = Image.fromarray(np.clip(arr / (np.percentile(arr, 99.5) + 1e-6) * 255, 0, 255).astype("uint8"))
    heat = ImageOps.colorize(gray, black="#0b1020", mid="#6a2c91", white="#ffb000")
    heat.thumbnail((640, 640))
    out = io.BytesIO()
    heat.save(out, "PNG")
    data_url = "data:image/png;base64," + base64.b64encode(out.getvalue()).decode()
    note = None if fmt == "JPEG" else "ELA works best on JPEG files; for this format treat the heatmap as a rough hint only."
    return stats, data_url, note


def authenticity(ev, ela_stats):
    pts, reasons = 0, []

    def add(kind, text, p=0):
        nonlocal pts
        pts += p
        reasons.append({"type": kind, "text": text})

    if ev["ai_found"]:
        add("bad", "AI-generator markers found inside the file: " + ", ".join(ev["ai_found"][:4]) + ".", 70)
    if any(k == "AI name" for k, _ in ev["name_hints"]):
        add("bad", "The file name contains a word used by AI image generators.", 25)
    if ev.get("c2pa"):
        add("good", "Content Credentials (C2PA) data found. This is a signed provenance record - verify it at contentcredentials.org/verify.", -10)
    if ev["editor"]:
        add("warn", f"Editing software appears in the file ({ev['editor'].title()}). Editing is not the same as faking, but the picture may have been altered.", 15)
    if not ev["has_exif"]:
        add("warn", "No camera metadata (EXIF) at all, so the original source cannot be verified.", 10)
    w, h = ev["size"]
    if not ev["has_camera"] and w % 64 == 0 and h % 64 == 0 and w >= 512:
        add("warn", f"Size {w}x{h} has both sides divisible by 64, which is common for AI generators (weak hint).", 8)
    if not ev["has_camera"] and w == h and w in AI_SIZES:
        add("warn", f"Perfect square of {w} px is a typical AI-generator output size (weak hint).", 6)
    if ev["taken"] and ev["taken"] > datetime.now():
        add("bad", "The capture date stored in the file is in the future, which is impossible for a real camera.", 25)
    if ela_stats:
        if ela_stats["unevenness"] > 1.0:
            add("warn", f"Error Level Analysis shows very uneven compression across the picture (score {ela_stats['unevenness']}); some areas may have been pasted or edited.", 15)
        elif ela_stats["unevenness"] > 0.7:
            add("warn", f"Error Level Analysis shows somewhat uneven compression (score {ela_stats['unevenness']}); inconclusive.", 7)
        else:
            add("info", f"Error Level Analysis found no obvious uneven areas (score {ela_stats['unevenness']}). This does not prove the image is untouched; ELA cannot catch every edit.")
    if ev["has_camera"]:
        add("good", "Camera make/model is stored in the file, which is consistent with a real camera photo.", -15)
    if ev["taken"]:
        add("good", "An original capture date/time is stored in the file.", -5)
    if ev["has_gps"]:
        add("good", "GPS coordinates are stored in the file.", -5)

    score = int(max(0, min(100, pts)))
    if ev["ai_found"] or any(k == "AI name" for k, _ in ev["name_hints"]):
        verdict, level = "Likely AI-generated", "bad"
    elif score >= 45:
        verdict, level = "Suspicious - verify before trusting", "bad"
    elif score >= 20 or not ev["has_camera"]:
        verdict, level = "Inconclusive - origin cannot be verified", "warn"
    else:
        verdict, level = "No signs of manipulation found", "good"
    return {"verdict": verdict, "level": level, "suspicion_score": score, "reasons": reasons}
