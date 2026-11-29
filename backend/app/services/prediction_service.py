from typing import Any

from mlmon.config import CLASSES
from mlmon.data import prepare_inference


class PredictionService:
    def __init__(self, artifacts) -> None:
        self.artifacts = artifacts

    def predict(self, payload: dict[str, Any]) -> dict[str, Any]:
        if not self.artifacts.ready:
            raise RuntimeError(self.artifacts.load_error or "ML artifacts are unavailable")
        proba = self.artifacts.model.predict_proba(prepare_inference([payload]))[0]
        idx = int(proba.argmax())
        return {
            "predicted_class": idx,
            "predicted_label": CLASSES[idx],
            "confidence": float(proba[idx]),
            "probabilities": {c: float(proba[i]) for i, c in enumerate(CLASSES)},
            "model_version": self.artifacts.meta.get("version"),
        }
