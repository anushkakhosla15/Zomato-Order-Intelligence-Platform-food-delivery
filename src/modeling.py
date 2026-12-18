import hashlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

SEED = 42

def load_split():
    return tuple(pd.read_csv(f"data/{name}.csv") for name in ("train", "test"))

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def save_pipeline(model, path):
    path = Path(path)
    path.parent.mkdir(exist_ok=True)
    joblib.dump(model, path, compress=3)
    assert path.stat().st_size < 25_000_000
    return path.stat().st_size, digest(path)

def cancellation_flags(probabilities, threshold):
    return (np.asarray(probabilities) >= threshold).astype(int)


def cost_at(y, probabilities, threshold):
    tn, fp, fn, tp = confusion_matrix(y, probabilities >= threshold, labels=[0, 1]).ravel()
    return (120 * fn + 15 * fp) * 1000 / len(y), tn, fp, fn, tp

def cost_sweep(y, probabilities):
    rows = [(i / 100, *cost_at(y, probabilities, i / 100)) for i in range(5, 96)]
    return rows, min(rows, key=lambda row: (row[1], row[0]))[0]
