"""
Synthetic training data generator (Phase 1).

Real disaster datasets are scattered, large and often need registration.
For Phase 1 we generate realistic *scenario-based* data so the full
AI pipeline (data -> model -> prediction -> alert) works end to end.
In Phase 2 you replace this file with real data (IMD rainfall, USGS
catalogue, NASA FIRMS fire data, etc.) - the rest of the code stays same.
"""
import numpy as np
import pandas as pd

FEATURES = ["temperature", "humidity", "wind_kmh", "rain_24h", "rain_3d", "quake_mag"]
CLASSES = ["Normal", "Flood", "Wildfire", "Storm", "Earthquake"]


def _label(row):
    """Rule that defines the 'ground truth' for synthetic data."""
    label = "Normal"
    if row.temperature > 36 and row.humidity < 30 and row.wind_kmh > 18 and row.rain_3d < 3:
        label = "Wildfire"
    if row.wind_kmh > 65:
        label = "Storm"
    if row.rain_24h > 70 or row.rain_3d > 140:
        label = "Flood"
    if row.quake_mag >= 5.0:
        label = "Earthquake"
    return label


def generate(n=6000, seed=42):
    rng = np.random.default_rng(seed)
    scenarios = rng.choice(
        ["normal", "flood", "fire", "storm", "quake"], size=n, p=[0.42, 0.15, 0.14, 0.14, 0.15]
    )
    rows = []
    for s in scenarios:
        temp = rng.normal(26, 7)
        hum = rng.uniform(30, 90)
        wind = min(rng.gamma(2, 8), 55)
        r24 = rng.gamma(0.5, 8) * rng.binomial(1, 0.4)
        r3 = r24 + rng.gamma(0.6, 10) * rng.binomial(1, 0.4)
        quake = rng.uniform(0, 3.9) if rng.random() < 0.15 else 0.0

        if s == "flood":
            r24 = rng.uniform(60, 250)
            r3 = r24 + rng.uniform(20, 200)
            hum = rng.uniform(75, 100)
            temp = rng.normal(25, 4)
        elif s == "fire":
            temp = rng.uniform(36, 47)
            hum = rng.uniform(8, 28)
            wind = rng.uniform(19, 50)
            r24, r3 = 0.0, rng.uniform(0, 2)
        elif s == "storm":
            wind = rng.uniform(66, 140)
            r24 = rng.uniform(10, 120)
            r3 = r24 + rng.uniform(0, 80)
            hum = rng.uniform(70, 100)
        elif s == "quake":
            quake = rng.uniform(5.0, 7.8)
        rows.append([temp, hum, wind, r24, r3, quake])

    df = pd.DataFrame(rows, columns=FEATURES).round(2)
    df["label"] = df.apply(_label, axis=1)

    # 2% label noise so the model is not "too perfect" (real data is messy)
    flip = rng.random(n) < 0.02
    df.loc[flip, "label"] = rng.choice(CLASSES, size=int(flip.sum()))
    return df


if __name__ == "__main__":
    print(generate().label.value_counts())
