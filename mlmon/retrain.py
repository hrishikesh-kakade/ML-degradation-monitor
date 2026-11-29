"""Register a new model version trained on all months <= --through-month.

    python -m mlmon.retrain --data data/raw/train.csv --through-month 6
"""
import argparse

from .config import DATA_RAW, FEATURES, TARGET
from .data import clean, load_raw
from .metrics import evaluate
from .modeling import load_latest, retrain, save_version

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DATA_RAW))
    ap.add_argument("--through-month", type=int, required=True)
    ap.add_argument("--fast", action="store_true")
    a = ap.parse_args()
    _, meta = load_latest()
    df, _ = clean(load_raw(a.data))
    tr, rest = df[df.Month_idx <= a.through_month], df[df.Month_idx > a.through_month]
    model = retrain(meta["model_type"], tr, a.fast)
    info = {"model_type": meta["model_type"], "data_source": meta["data_source"], "train_months": sorted(tr.Month_idx.unique().tolist()),
            "parent": meta["version"], "baseline": meta["baseline"]}
    if len(rest):
        info["holdout_metrics"] = evaluate(rest[TARGET], model.predict_proba(rest[FEATURES]))
        print("holdout:", {k: round(v, 4) for k, v in info["holdout_metrics"].items() if k in ("macro_f1", "roc_auc", "accuracy")})
    print("registered", save_version(model, info))
