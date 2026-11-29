import json
import hashlib
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from .config import ART, CAT_FEATURES, FEATURES, NUM_FEATURES, TARGET
from .metrics import evaluate
from .utils import sanitize


def build_pipeline(kind: str, fast=False) -> Pipeline:
    prep = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), NUM_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_FEATURES),
    ])
    if kind == "random_forest":
        clf = RandomForestClassifier(n_estimators=60 if fast else 200, max_depth=12 if fast else 18,
                                     min_samples_leaf=3, class_weight="balanced_subsample", n_jobs=-1, random_state=42)
    elif kind == "hist_gb":
        clf = HistGradientBoostingClassifier(max_iter=120 if fast else 300, learning_rate=0.08, max_depth=8,
                                             class_weight="balanced", random_state=42)
    else:
        raise ValueError(kind)
    return Pipeline([("prep", prep), ("clf", clf)])


def fit_select(train: pd.DataFrame, val: pd.DataFrame, fast=False):
    """Train both candidates, pick the best by validation macro-F1."""
    results, fitted = [], {}
    for kind in ["random_forest", "hist_gb"]:
        m = build_pipeline(kind, fast).fit(train[FEATURES], train[TARGET])
        met = evaluate(val[TARGET], m.predict_proba(val[FEATURES]))
        results.append({"model": kind, **met})
        fitted[kind] = m
    comp = pd.DataFrame(results)
    best = comp.sort_values("macro_f1", ascending=False).iloc[0]["model"]
    return best, fitted[best], comp


def retrain(kind: str, df: pd.DataFrame, fast=False) -> Pipeline:
    return build_pipeline(kind, fast).fit(df[FEATURES], df[TARGET])


def save_version(model: Pipeline, meta: dict) -> str:
    models_dir = ART / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    n = len(list(models_dir.glob("v*"))) + 1
    version = f"v{n:03d}"
    d = models_dir / version
    d.mkdir()
    joblib.dump(model, d / "model.joblib", compress=3)
    meta = {**meta, "version": version, "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "sklearn_version": sklearn.__version__, "features": FEATURES}
    (d / "metadata.json").write_text(json.dumps(sanitize(meta), indent=2, default=str))
    (ART / "latest.json").write_text(json.dumps({"version": version}))
    return version


def load_latest(version: str | None = None):
    version = version or json.loads((ART / "latest.json").read_text())["version"]
    d = ART / "models" / version
    return joblib.load(d / "model.joblib"), json.loads((d / "metadata.json").read_text())


def data_fingerprint(df: pd.DataFrame) -> str:
    return hashlib.sha1(pd.util.hash_pandas_object(df.head(2000), index=False).values.tobytes()).hexdigest()[:12]
