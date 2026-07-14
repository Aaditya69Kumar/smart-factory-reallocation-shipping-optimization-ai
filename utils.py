import joblib
import numpy as np
import pandas as pd

def load_model_assets(model_path='models/trained_model.pkl', encoder_path='models/encoder.pkl'):
    """Loads the trained model and label encoders."""
    model = joblib.load(model_path)
    encoders = joblib.load(encoder_path)
    return model, encoders

def calculate_haversine(lat1, lon1, lat2, lon2):
    """Calculates distance between two points in km."""
    R = 6371
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi/2)**2 + np.cos(phi1)*np.cos(phi2)*np.sin(dlambda/2)**2
    return R * (2 * np.arctan2(np.sqrt(a), np.sqrt(1-a)))
