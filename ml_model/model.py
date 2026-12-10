import pickle
from math import isfinite
from pathlib import Path

from sklearn.datasets import load_iris

MODEL_PATH = Path(__file__).with_name("model.pkl")
CLASS_NAMES = load_iris().target_names

def load_model():
    with MODEL_PATH.open("rb") as f:
        return pickle.load(f)

"""Prepare one flower in the same feature order used for training."""
def preprocess(sepal_length: float, sepal_width: float, petal_length: float, petal_width: float) -> list[list[float]]:
    features = [
        float(sepal_length),
        float(sepal_width),
        float(petal_length),
        float(petal_width),
    ]

    if any(not isfinite(value) or value <= 0 for value in features):
        raise ValueError("All four flower measurements must be finite and positive")

    return [features]



def predict(sepal_length: float, sepal_width: float, petal_length: float, petal_width: float):
    model = load_model()
    features = preprocess(sepal_length, sepal_width, petal_length, petal_width)
    target = model.predict(features)
    return CLASS_NAMES[target[0]]

    
    


