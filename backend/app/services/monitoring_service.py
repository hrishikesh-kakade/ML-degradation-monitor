import json
from pathlib import Path
from typing import Any, Callable

import pandas as pd


class ReportReadError(RuntimeError):
    pass


def read_csv_report(
    reports_dir: Path,
    filename: str,
    transform: Callable[[pd.DataFrame], pd.DataFrame] | None = None,
) -> dict[str, Any]:
    path = reports_dir / filename
    if not path.is_file():
        return {
            "available": False,
            "report": filename,
            "message": f"Report file '{filename}' is not available. Run: python -m mlmon.pipeline",
            "row_count": 0,
            "data": [],
        }
    try:
        frame = pd.read_csv(path)
        if transform is not None:
            frame = transform(frame)
        # to_json turns NaN into null, so the response is always strict JSON
        records = json.loads(frame.to_json(orient="records"))
        return {"available": True, "report": filename, "message": None, "row_count": len(records), "data": records}
    except Exception as exc:
        raise ReportReadError(f"Could not read report '{filename}': {type(exc).__name__}") from exc


PERFORMANCE_COLUMNS = ["month", "n", "accuracy", "macro_f1", "balanced_accuracy", "roc_auc", "log_loss",
                       "recall_Poor", "recall_Standard", "recall_Good", "f1_ci_low", "f1_ci_high"]


class MonitoringService:
    def __init__(self, reports_dir: Path) -> None:
        self.reports_dir = reports_dir

    def summary(self) -> dict[str, Any]:
        return read_csv_report(self.reports_dir, "alerts.csv")

    def performance(self) -> dict[str, Any]:
        return read_csv_report(self.reports_dir, "monthly_performance.csv",
                               lambda f: f[[c for c in PERFORMANCE_COLUMNS if c in f]])

    def drift(self) -> dict[str, Any]:
        return read_csv_report(self.reports_dir, "drift_monthly_summary.csv", lambda f: f.drop(columns=["month_idx"], errors="ignore"))

    def prediction_drift(self) -> dict[str, Any]:
        return read_csv_report(self.reports_dir, "prediction_drift.csv", lambda f: f.drop(columns=["month_idx"], errors="ignore"))

    def quality(self) -> dict[str, Any]:
        return read_csv_report(self.reports_dir, "data_quality.csv", lambda f: f[f.rate > 0.01].drop(columns=["month_idx"], errors="ignore"))

    def retrain_simulation(self) -> dict[str, Any]:
        return read_csv_report(self.reports_dir, "retrain_simulation.csv", lambda f: f.drop(columns=["month_idx"], errors="ignore"))

    def model_comparison(self) -> dict[str, Any]:
        return read_csv_report(self.reports_dir, "model_comparison.csv", lambda f: f[[c for c in ["model", "accuracy", "macro_f1", "balanced_accuracy", "roc_auc", "log_loss"] if c in f]])
