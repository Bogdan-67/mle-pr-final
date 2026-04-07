import joblib
from pathlib import Path

class RecModel:
    def __init__(self):
        self.model = None

    def load(self, model_path: str):
        self.model = joblib.load(model_path)

    def predict(self, data):
        if not self.model:
            raise RuntimeError("Model is not loaded")
        return self.model.predict(data), self.model.predict_proba(data)

model_wrapper = RecModel()