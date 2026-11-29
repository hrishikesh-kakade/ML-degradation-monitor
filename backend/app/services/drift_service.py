from pathlib import Path
from typing import Any

from .monitoring_service import read_csv_report

_COLS = ["feature", "psi", "effect", "statistic", "p_value", "p_adj", "raw_significant", "fdr_significant", "severity", "drifted"]


class DriftService:
    """Overall drift of the monitoring months (May-Aug) against the training reference."""

    def __init__(self, reports_dir: Path) -> None:
        self.reports_dir = reports_dir

    def _by_type(self, kind: str) -> dict[str, Any]:
        def pick(frame):
            sub = frame[frame["type"] == kind]
            extra = ["ref_mean", "cur_mean", "std_mean_diff"] if kind == "numerical" else []
            return sub[[c for c in _COLS[:2] + extra + _COLS[2:] if c in sub]]
        return read_csv_report(self.reports_dir, "drift_overall.csv", pick)

    def numerical(self) -> dict[str, Any]:
        return self._by_type("numerical")

    def categorical(self) -> dict[str, Any]:
        return self._by_type("categorical")

    def summary(self) -> dict[str, Any]:
        return read_csv_report(self.reports_dir, "drift_monthly_summary.csv",
                               lambda f: f.drop(columns=["month_idx"], errors="ignore"))
