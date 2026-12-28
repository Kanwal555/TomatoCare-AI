import json
import os
import sys
import urllib.request
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

METRICS = ROOT / "results" / "metrics"
PLOTS = ROOT / "results" / "plots"
PROCESSED = ROOT / "data" / "processed"
SAMPLES = ROOT / "assets" / "samples"
MODEL_PATH = ROOT / "models" / "best_model.pt"
EXPERIMENT = "tomato-disease-cnn"
MLFLOW_UI_URL = os.getenv("MLFLOW_UI_URL", "http://127.0.0.1:5000")


def short(name):
    return name.replace("Tomato___", "")


def pretty(name):
    s = short(name).replace("_", " ")
    return s[:1].upper() + s[1:]


@st.cache_data
def read_json(path):
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else None


@st.cache_data
def read_csv(path):
    p = Path(path)
    return pd.read_csv(p) if p.exists() else None


def class_names():
    return read_json(str(METRICS / "class_names.json")) or []


def metadata():
    return read_csv(str(PROCESSED / "plantvillage_metadata.csv"))


def split_frames():
    files = (("Train", "train"), ("Validation", "validation"), ("Test", "test"))
    return {name: read_csv(str(PROCESSED / f"{f}.csv")) for name, f in files}


def sample_images(label):
    d = SAMPLES / label
    if not d.exists():
        return []
    return sorted(p for p in d.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})


# ---------- model (sirf ek baar load hota hai) ----------
@st.cache_resource(show_spinner=False)
def get_model():
    from predict import load_model
    return load_model()


def param_count():
    model, _ = get_model()
    return sum(p.numel() for p in model.parameters())


def run_prediction(image):
    from predict import predict_image
    model, names = get_model()
    return predict_image(image, model, names, top_k=len(names))  # [(short_name, prob)] sorted


# ---------- MLflow ----------
@st.cache_data(ttl=60)
def mlflow_runs():
    db = ROOT / "mlflow.db"
    if not db.exists():
        return None
    try:
        import mlflow
        mlflow.set_tracking_uri(f"sqlite:///{db.as_posix()}")
        return mlflow.search_runs(experiment_names=[EXPERIMENT], output_format="pandas")
    except Exception:
        return None


def mlflow_reachable():
    try:
        with urllib.request.urlopen(MLFLOW_UI_URL, timeout=1.5) as r:
            return r.status == 200
    except Exception:
        return False
