"""Clean weather records and encode cyclic wind direction."""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

DIRECTIONS = ["avg_wind_direction", "max_wind_direction", "min_wind_direction"]
FEATURES = ["air_pressure", "air_temp", "avg_wind_direction", "avg_wind_speed",
            "max_wind_direction", "max_wind_speed", "min_wind_direction",
            "min_wind_speed", "rain_accumulation", "rain_duration", "relative_humidity"]


def prepare_frame(raw):
    """Return cleaned numeric features and auditable row counts."""
    missing = set(FEATURES) - set(raw.columns)
    if missing:
        raise ValueError(f"Missing required weather columns: {sorted(missing)}")
    clean = raw[FEATURES].apply(pd.to_numeric, errors="raise")
    clean = clean.replace([np.inf, -np.inf], np.nan).dropna().copy()
    if clean.empty:
        raise ValueError("No complete numeric observations remain.")
    stats = {"raw_rows": len(raw), "clean_rows": len(clean), "dropped_rows": len(raw) - len(clean),
             "raw_columns": raw.shape[1]}
    for col in DIRECTIONS:
        angle = np.deg2rad(clean.pop(col))
        clean[col + "_sin"] = np.sin(angle)
        clean[col + "_cos"] = np.cos(angle)
    stats["encoded_features"] = clean.shape[1]
    return clean, stats


def load_weather(path):
    return prepare_frame(pd.read_csv(path))


def standardize(features):
    """Fit scaling over all complete rows for descriptive clustering."""
    scaler = StandardScaler()
    return scaler.fit_transform(features), scaler


def sample_indices(n, count, seed):
    """Deterministic random sample without replacement."""
    if n < 1 or count < 1:
        raise ValueError("Sample size and population must be positive.")
    return np.random.default_rng(seed).choice(n, min(n, count), replace=False)
