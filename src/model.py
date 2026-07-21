import pickle
from pathlib import Path

from src.config import get_active_model


def load_model():
    model_path = get_active_model()
    if not Path(model_path).is_absolute():
        model_path = str((Path(__file__).resolve().parent.parent / model_path).resolve())

    with open(model_path, "rb") as f:
        model = pickle.load(f)
    return model