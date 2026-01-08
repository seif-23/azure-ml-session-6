import os, json
import pandas as pd
import joblib
from pathlib import Path

_model = None

def init():
    global _model
    model_dir = Path(os.environ.get("AZUREML_MODEL_DIR", "."))
    candidates = list(model_dir.rglob("model.joblib"))
    if not candidates:
        raise FileNotFoundError(f"model.joblib not found under {model_dir}")
    _model = joblib.load(candidates[0])

def run(raw_data):
    data = json.loads(raw_data)
    rows = data.get("input_data", [])
    df = pd.DataFrame(rows)
    preds = _model.predict(df)
    return {"predictions": preds.tolist()}
