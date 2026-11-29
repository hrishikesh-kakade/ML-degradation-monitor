"""End-to-end run: clean -> split -> train/select -> monitor -> reports + artifacts.

    python -m mlmon.pipeline --data data/raw/train.csv
    python -m mlmon.pipeline --synthetic --customers 3000 --fast     # offline demo
"""
import argparse
import json
import shutil
import time

import numpy as np
import pandas as pd

from . import monitoring as mon_
from .config import ART, CAT_FEATURES, CLASSES, DATA_RAW, FEATURES, NUM_FEATURES, REPORTS, TARGET, THRESHOLDS
from .data import clean, load_raw, split_by_month
from .drift import drift_report, summarize
from .metrics import evaluate
from .utils import sanitize
from .modeling import data_fingerprint, fit_select, retrain, save_version


def run(data_path=None, synthetic=False, customers=12500, train_months=3, val_months=1, fast=False, fresh=True):
    t0 = time.time()
    if synthetic:
        from .synthetic import generate
        raw, source = generate(customers), f"synthetic ({customers} customers) - NOT the Kaggle data"
    else:
        path = data_path or DATA_RAW
        raw, source = load_raw(path), f"kaggle file: {path}"
    df, flags = clean(raw)
    train, val, mon = split_by_month(df, train_months, val_months)
    if min(len(train), len(val), len(mon)) == 0:
        raise SystemExit("Need at least train+val+1 monitoring months in the data.")
    print(f"[data] {source}: {len(df):,} rows | train {len(train):,} | val {len(val):,} | monitor {len(mon):,}")

    if fresh and ART.exists():
        shutil.rmtree(ART)
    ART.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(exist_ok=True)

    kind, model, comp = fit_select(train, val, fast)
    val_proba = model.predict_proba(val[FEATURES])
    base = evaluate(val[TARGET], val_proba)
    print(f"[model] selected {kind}: validation macro-F1 {base['macro_f1']:.4f}, AUC {base['roc_auc']:.4f}")

    ref = pd.concat([train, val])
    perf, probas = mon_.score_months(model, mon)
    d_detail, d_summ = mon_.monthly_drift(ref, mon)
    alerts = mon_.build_alerts(perf, base, d_summ)
    overall_drift = drift_report(ref, mon)
    pdrift = mon_.prediction_drift(val_proba, val[TARGET].to_numpy(), probas, mon)
    quality = mon_.quality_report(mon, flags, ref)
    sim = mon_.retrain_simulation(kind, lambda k, d: retrain(k, d, fast), df, perf, int(mon.Month_idx.min()))

    # artifacts
    ref_sample = ref.sample(min(len(ref), 20000), random_state=0)
    ref_sample[FEATURES].to_csv(ART / "reference_sample.csv.gz", index=False)
    schema = {"numeric": {c: [float(ref[c].quantile(.01)), float(ref[c].quantile(.99))] for c in NUM_FEATURES},
              "categorical": {c: sorted(ref[c].unique().tolist()) for c in CAT_FEATURES}, "classes": CLASSES}
    (ART / "feature_schema.json").write_text(json.dumps(schema, indent=2))
    version = save_version(model, {"model_type": kind, "data_source": source, "train_months": sorted(train.Month_idx.unique().tolist()),
                                   "val_months": sorted(val.Month_idx.unique().tolist()), "baseline": base,
                                   "data_fingerprint": data_fingerprint(df), "thresholds": THRESHOLDS,
                                   "synthetic": bool(synthetic)})

    # reports
    for name, frame in {"model_comparison": comp, "monthly_performance": perf, "alerts": alerts, "drift_monthly_detail": d_detail,
                        "drift_monthly_summary": d_summ, "drift_overall": overall_drift, "prediction_drift": pdrift,
                        "data_quality": quality, "retrain_simulation": sim}.items():
        frame.to_csv(REPORTS / f"{name}.csv", index=False)
    summary = {"data_source": source, "synthetic": bool(synthetic), "model_version": version, "model_type": kind,
               "rows": {"train": len(train), "validation": len(val), "monitoring": len(mon)},
               "baseline": base, "thresholds": THRESHOLDS, "drift_overall": summarize(overall_drift),
               "status_counts": alerts.status.value_counts().to_dict(),
               "alerts": alerts.round(5).to_dict("records"), "performance": perf.round(5).to_dict("records"),
               "drift_monthly": d_summ.round(5).to_dict("records"),
               "drift_top": overall_drift.head(15).round(5).to_dict("records"),
               "prediction_drift": pdrift.round(5).to_dict("records"),
               "retrain_simulation": sim.round(5).to_dict("records"),
               "model_comparison": comp.round(5).to_dict("records")}
    (REPORTS / "summary.json").write_text(json.dumps(sanitize(summary), indent=2, allow_nan=False))
    print(alerts[["month", "macro_f1", "delta_f1", "roc_auc", "drifted_features", "status"]].round(4).to_string(index=False))
    print(f"[done] {version} in {time.time() - t0:.0f}s -> reports/ and artifacts/")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--customers", type=int, default=12500)
    ap.add_argument("--train-months", type=int, default=3)
    ap.add_argument("--val-months", type=int, default=1)
    ap.add_argument("--fast", action="store_true", help="smaller models (quick demo)")
    a = ap.parse_args()
    if not a.synthetic and not (a.data or DATA_RAW.exists()):
        raise SystemExit(f"Put the Kaggle train.csv at {DATA_RAW} (or pass --data / --synthetic).")
    run(a.data, a.synthetic, a.customers, a.train_months, a.val_months, a.fast)
