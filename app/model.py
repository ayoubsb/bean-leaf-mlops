"""Loads the ONNX feature extractor, the classifier and the model card."""
import json
from pathlib import Path

import joblib
import onnxruntime as ort

from app.preprocess import load_image, to_tensor


class LeafModel:
    def __init__(self, directory: Path):
        self.card = json.loads((directory / "model_card.json").read_text(encoding="utf-8"))
        self.backbone = ort.InferenceSession(
            str(directory / "backbone.onnx"), providers=["CPUExecutionProvider"]
        )
        self.classifier = joblib.load(directory / "classifier.joblib")

    def predict(self, data: bytes) -> dict:
        tensor = to_tensor(load_image(data))
        features = self.backbone.run(None, {"image": tensor})[0]
        probabilities = self.classifier.predict_proba(features)[0]
        scores = {
            self.card["classes"][int(label)]: round(float(p), 4)
            for label, p in zip(self.classifier.classes_, probabilities)
        }
        best = max(scores, key=scores.get)
        return {
            "label": best,
            "confidence": scores[best],
            "scores": scores,
            "model_version": self.card["model_version"],
        }
