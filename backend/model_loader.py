# backend/model_loader.py
#
# Loads all models ONCE at startup and keeps them in memory.
# FastAPI dependency injection then passes them to each endpoint.
# This avoids reloading 100MB+ of model files on every request.

import joblib
import json
import numpy as np
import os

# TF import — handle both Windows (tensorflow-cpu) and WSL2 (tensorflow[and-cuda])
try:
    import tensorflow as tf
    from tensorflow.keras.models import load_model as tf_load_model
except ImportError:
    tf = None

MODELS_DIR = "models"


class ModelStore:
    """
    Central store for all loaded models and scalers.
    Instantiated once at app startup via lifespan event.
    """

    def __init__(self):
        self.flood_model = None
        self.flood_scaler = None
        self.flood_threshold = None
        self.flood_features = None

        self.heat_model = None
        self.heat_scaler = None
        self.heat_features = None

        self.energy_model = None
        self.energy_feat_scaler = None
        self.energy_load_scalers = {}  # per city

        self.loaded = False

    def load_all(self):
        print("Loading models...")

        # ── Flood ─────────────────────────────────────────────────────
        self.flood_model = joblib.load(f"{MODELS_DIR}/flood_model.pkl")
        self.flood_scaler = joblib.load(f"{MODELS_DIR}/flood_scaler.pkl")

        with open(f"{MODELS_DIR}/flood_model_metadata.json") as f:
            flood_meta = json.load(f)
        self.flood_threshold = flood_meta["threshold"]
        self.flood_features = list(flood_meta["feature_importance"].keys())
        print(f"  ✅ Flood model loaded (threshold={self.flood_threshold:.3f})")

        # ── Heat ──────────────────────────────────────────────────────
        self.heat_model = joblib.load(f"{MODELS_DIR}/heat_model.pkl")
        self.heat_scaler = joblib.load(f"{MODELS_DIR}/heat_scaler.pkl")

        with open(f"{MODELS_DIR}/heat_model_metadata.json") as f:
            heat_meta = json.load(f)
        self.heat_features = list(heat_meta["feature_importance"].keys())
        print(f"  ✅ Heat model loaded")

        # ── Energy ────────────────────────────────────────────────────
        if tf is not None:
            model_path = f"{MODELS_DIR}/energy_model.h5"
            if os.path.exists(model_path):
                self.energy_model = tf_load_model(model_path, compile=False)
                self.energy_model.compile(
                    optimizer="adam", loss="huber", metrics=["mae"]
                )
                print(f"  ✅ Energy LSTM loaded")
            else:
                print(f"  ⚠️  Energy model file not found at {model_path}")
        else:
            print("  ⚠️  TensorFlow not available — energy endpoint disabled")

        self.energy_feat_scaler = joblib.load(f"{MODELS_DIR}/energy_feature_scaler.pkl")
        for city in ["london", "berlin", "paris"]:
            scaler_path = f"{MODELS_DIR}/energy_load_scaler_{city}.pkl"
            if os.path.exists(scaler_path):
                self.energy_load_scalers[city] = joblib.load(scaler_path)
        print(f"  ✅ Energy scalers loaded: {list(self.energy_load_scalers.keys())}")

        self.loaded = True
        print("All models ready.\n")


# Singleton — imported by main.py and all routers
store = ModelStore()
