"""
Trains the two AI models of the project and saves them in backend/models/

  1. Risk model  : RandomForest on weather + seismic features -> disaster type
  2. Text model  : TF-IDF + Logistic Regression on social-media style posts

Run:  python train_models.py
"""
import json
import os
import random

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

from data_generator import CLASSES, FEATURES, generate

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

# ----------------------------------------------------------------- text data
PLACES = ["near the market", "in our colony", "close to the bridge", "in sector 4",
          "in the old town", "on the highway", "near the school", "in my village",
          "at the bus stand", "in the main square"]
TEMPLATES = {
    "Flood": [
        "Water is entering our houses {p}, river has overflowed",
        "Heavy flooding {p}, roads are under water",
        "Flood alert! water level rising fast {p}, people are stuck",
        "Streets completely submerged {p}, please send boats",
        "Dam released water and the area {p} is flooded",
        "Waterlogging everywhere {p}, cars are floating",
    ],
    "Wildfire": [
        "Huge fire spreading in the forest {p}, smoke everywhere",
        "Wildfire is out of control {p}, flames are near the houses",
        "Forest on fire {p}, we are evacuating",
        "Thick black smoke and burning trees {p}, fire brigade needed",
        "Fire has engulfed the dry grass {p}, spreading with the wind",
        "Flames visible on the hills {p}, air is full of ash",
    ],
    "Earthquake": [
        "Strong earthquake just now {p}, buildings were shaking",
        "Massive tremors felt {p}, everyone ran out of their homes",
        "Earthquake! walls cracked and the ground shook {p}",
        "Felt a big quake {p}, aftershocks continuing",
        "Buildings collapsed after the earthquake {p}, people trapped",
        "The ground was shaking violently {p}, power is out",
    ],
    "Storm": [
        "Cyclone is hitting the coast {p}, winds are terrifying",
        "Violent storm {p}, trees uprooted and roofs flying",
        "Severe thunderstorm and gale winds {p}, stay indoors",
        "Hurricane level winds {p}, electric poles have fallen",
        "Storm destroyed many huts {p}, heavy rain and wind",
        "Tornado like winds {p}, sheets of tin flying around",
    ],
    "None": [
        "Had a great lunch {p} today",
        "Traffic is slow {p}, going to be late for work",
        "Cricket match this evening {p}, who is coming?",
        "Loved the new movie, going to watch it again",
        "Just finished my assignment, time to sleep",
        "The weather is lovely today {p}, perfect for a walk",
        "Light drizzle this morning {p}, enjoying my chai",
        "Birthday party at my place {p}, everyone is invited",
        "Studying for the exam tomorrow, wish me luck",
        "Festival decorations look beautiful {p}",
        "Power cut for an hour {p}, back now",
        "New cafe opened {p}, coffee is amazing",
    ],
}

# hand-written sentences the model has NEVER seen (different wording)
UNSEEN = [
    ("The river burst its banks overnight and our ground floor is under water", "Flood"),
    ("Rescue teams are using boats because the whole lane is flooded", "Flood"),
    ("Smoke is rising from the hillside, the forest is burning badly", "Wildfire"),
    ("Flames are racing through the dry bushes behind our house", "Wildfire"),
    ("Everything shook for almost a minute, then the building cracked", "Earthquake"),
    ("Felt a strong tremor, people are standing outside on the road", "Earthquake"),
    ("Cyclone warning, powerful winds ripped the roof off our shop", "Storm"),
    ("A violent gale knocked down trees all over the neighbourhood", "Storm"),
    ("Going to the gym after college, then dinner with friends", "None"),
    ("Cannot believe how good this biryani is", "None"),
    ("Watching a match tonight, what a wonderful game", "None"),
    ("Sunny morning, perfect day to study at the library", "None"),
]


def build_text_data(per_template=10, seed=7):
    random.seed(seed)
    texts, labels = [], []
    for label, templates in TEMPLATES.items():
        for t in templates:
            for p in random.sample(PLACES, per_template):
                texts.append(t.format(p=p) if "{p}" in t else t)
                labels.append(label)
    df = pd.DataFrame({"text": texts, "label": labels}).drop_duplicates()
    return df


# ------------------------------------------------------------------- training
def train_risk_model():
    df = generate()
    X, y = df[FEATURES], df["label"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    model = RandomForestClassifier(n_estimators=200, max_depth=12, random_state=42,
                                   class_weight="balanced")
    model.fit(Xtr, ytr)
    pred = model.predict(Xte)
    labels = CLASSES
    metrics = {
        "samples": int(len(df)),
        "train_size": int(len(Xtr)),
        "test_size": int(len(Xte)),
        "accuracy": round(float(accuracy_score(yte, pred)), 4),
        "report": classification_report(yte, pred, labels=labels, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(yte, pred, labels=labels).tolist(),
        "labels": labels,
        "feature_importance": dict(zip(FEATURES, [round(float(v), 4) for v in model.feature_importances_])),
    }
    joblib.dump(model, os.path.join(MODEL_DIR, "risk_model.joblib"))
    return metrics


def train_text_model():
    df = build_text_data()
    Xtr, Xte, ytr, yte = train_test_split(df["text"], df["label"], test_size=0.2,
                                          stratify=df["label"], random_state=42)
    pipe = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), lowercase=True),
                         LogisticRegression(max_iter=2000, C=5))
    pipe.fit(Xtr, ytr)
    test_acc = accuracy_score(yte, pipe.predict(Xte))
    unseen_pred = pipe.predict([u[0] for u in UNSEEN])
    unseen_acc = accuracy_score([u[1] for u in UNSEEN], unseen_pred)
    # retrain on everything for the final saved model
    pipe.fit(df["text"], df["label"])
    joblib.dump(pipe, os.path.join(MODEL_DIR, "text_model.joblib"))
    return {
        "samples": int(len(df)),
        "test_accuracy": round(float(test_acc), 4),
        "unseen_sentences": len(UNSEEN),
        "unseen_accuracy": round(float(unseen_acc), 4),
        "unseen_details": [{"text": t, "true": l, "pred": p}
                           for (t, l), p in zip(UNSEEN, unseen_pred)],
    }


def train_all():
    metrics = {"risk_model": train_risk_model(), "text_model": train_text_model()}
    with open(os.path.join(MODEL_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    return metrics


if __name__ == "__main__":
    m = train_all()
    print("Risk model accuracy :", m["risk_model"]["accuracy"])
    print("Text model accuracy :", m["text_model"]["test_accuracy"],
          "| unseen sentences:", m["text_model"]["unseen_accuracy"])
    print("Models saved in", MODEL_DIR)
