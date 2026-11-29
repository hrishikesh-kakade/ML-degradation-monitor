"""Loads the latest registered model (artifacts/models/vNNN) produced by `python -m mlmon.pipeline`."""
import logging
from functools import cached_property

import pandas as pd

from mlmon.config import ART
from mlmon.modeling import load_latest

logger = logging.getLogger(__name__)


class MLArtifactService:
    def __init__(self) -> None:
        self.model = None
        self.meta: dict = {}
        self.load_error: str | None = None

    @property
    def ready(self) -> bool:
        return self.model is not None

    def load(self) -> None:
        try:
            self.model, self.meta = load_latest()
            self.load_error = None
            self.__dict__.pop("reference", None)
        except Exception as exc:  # missing/incompatible artifacts must not stop the API from starting
            self.model, self.meta = None, {}
            self.load_error = f"{type(exc).__name__}: {exc}. Run: python -m mlmon.pipeline --data data/raw/train.csv"
            logger.warning("Model artifacts unavailable: %s", self.load_error)

    @cached_property
    def reference(self) -> pd.DataFrame:
        return pd.read_csv(ART / "reference_sample.csv.gz")
