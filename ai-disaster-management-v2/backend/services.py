"""
Data services: live weather (Open-Meteo), live earthquakes (USGS),
demo shelters and advice text.  Both live APIs are FREE and need NO key.
If the internet is down, sample data is returned so the demo never breaks.
"""
import math
from datetime import datetime

import requests

CITIES = {
    "Dehradun": (30.3165, 78.0322),
    "Delhi": (28.6139, 77.2090),
    "Mumbai": (19.0760, 72.8777),
    "Chennai": (13.0827, 80.2707),
    "Kolkata": (22.5726, 88.3639),
    "Guwahati": (26.1445, 91.7362),
    "Lucknow": (26.8467, 80.9462),
}

# used only when the internet / API is not reachable
OFFLINE_WEATHER = {"temperature": 28.0, "humidity": 60.0, "wind_kmh": 12.0,
                   "rain_24h": 2.0, "rain_3d": 5.0}


def haversine(lat1, lon1, lat2, lon2):
    """Distance in km between two lat/lon points."""
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


# --------------------------------------------------------------------- weather
def fetch_weather(lat, lon):
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat, "longitude": lon,
        "current": "temperature_2m,relative_humidity_2m,wind_speed_10m",
        "hourly": "precipitation", "past_days": 3, "forecast_days": 1,
        "timezone": "auto",
    }
    try:
        d = requests.get(url, params=params, timeout=8).json()
        cur = d["current"]
        times = d["hourly"]["time"]
        rain = [x or 0.0 for x in d["hourly"]["precipitation"]]
        key = cur["time"][:13] + ":00"
        idx = times.index(key) if key in times else len(times) - 1
        return {
            "temperature": cur["temperature_2m"],
            "humidity": cur["relative_humidity_2m"],
            "wind_kmh": cur["wind_speed_10m"],
            "rain_24h": round(sum(rain[max(0, idx - 23): idx + 1]), 1),
            "rain_3d": round(sum(rain[max(0, idx - 71): idx + 1]), 1),
        }, "live (Open-Meteo)"
    except Exception:
        return dict(OFFLINE_WEATHER), "offline sample data"


# ------------------------------------------------------------------ earthquakes
SAMPLE_QUAKES = [
    {"mag": 4.6, "place": "Sample: Hindu Kush region", "lat": 36.5, "lon": 70.9, "time": "sample"},
    {"mag": 3.8, "place": "Sample: Uttarakhand", "lat": 30.7, "lon": 79.4, "time": "sample"},
    {"mag": 5.2, "place": "Sample: Andaman Sea", "lat": 11.5, "lon": 93.0, "time": "sample"},
]


def fetch_quakes():
    url = "https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/all_day.geojson"
    try:
        feats = requests.get(url, timeout=8).json()["features"]
        out = []
        for f in feats:
            p, c = f["properties"], f["geometry"]["coordinates"]
            if p.get("mag") is None:
                continue
            out.append({"mag": p["mag"], "place": p.get("place", ""), "lon": c[0], "lat": c[1],
                        "time": datetime.utcfromtimestamp(p["time"] / 1000).strftime("%Y-%m-%d %H:%M UTC")})
        return out, "live (USGS)"
    except Exception:
        return SAMPLE_QUAKES, "offline sample data"


def nearby_quake_mag(quakes, lat, lon, radius_km=300):
    mags = [q["mag"] for q in quakes if haversine(lat, lon, q["lat"], q["lon"]) <= radius_km]
    return max(mags) if mags else 0.0


# -------------------------------------------------------------------- shelters
def shelters_near(lat, lon, k=3):
    """Demo relief camps generated around the 7 demo cities (NOT real locations)."""
    offsets = [(0.012, 0.010), (-0.015, 0.008), (0.006, -0.018), (-0.009, -0.012)]
    shelters = []
    for city, (clat, clon) in CITIES.items():
        for i, (dy, dx) in enumerate(offsets, 1):
            shelters.append({"name": f"Demo Relief Camp {city}-{i}", "lat": clat + dy,
                             "lon": clon + dx, "capacity": 200 + 50 * i})
    for s in shelters:
        s["distance_km"] = round(haversine(lat, lon, s["lat"], s["lon"]), 1)
    return sorted(shelters, key=lambda s: s["distance_km"])[:k]


# ---------------------------------------------------------------------- advice
ADVICE = {
    "Normal": ["No action needed. Continue routine monitoring."],
    "Flood": ["Move people from low-lying areas to higher ground / relief camps.",
              "Switch off electricity at the mains in flooded buildings.",
              "Deploy boats and pumps; keep drinking water and food ready."],
    "Wildfire": ["Evacuate settlements near forest edges upwind of the fire.",
                 "Alert the fire department and forest guards immediately.",
                 "Close roads near the fire zone; keep ambulances on standby."],
    "Storm": ["Move people from kutcha houses and coastal belts to shelters.",
              "Secure loose objects, stay away from trees and electric poles.",
              "Suspend fishing / flights / transport until winds drop."],
    "Landslide": ["Evacuate houses below the slope and keep people away from the debris path.",
                  "Close the road and warn vehicles; watch for further slides after rain.",
                  "Send rescue teams with earth-moving equipment; check for trapped people."],
    "Uncertain": ["The picture does not clearly show a disaster. Ask for more photos or a location.",
                  "Cross-check with live weather / earthquake data and local reports before acting."],
    "None": ["No disaster visible in this picture."],
    "Earthquake": ["Drop, Cover and Hold On; move to open ground after shaking stops.",
                   "Check gas leaks, switch off power; expect aftershocks.",
                   "Dispatch search-and-rescue and medical teams to dense areas."],
}


def level_from_score(score):
    if score < 0.20:
        return "Low"
    if score < 0.50:
        return "Moderate"
    if score < 0.80:
        return "High"
    return "Critical"
