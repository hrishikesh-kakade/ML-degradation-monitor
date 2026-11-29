import json
from pathlib import Path
from typing import Any

from .monitoring_service import read_csv_report


class AlertService:
    def __init__(self, reports_dir: Path) -> None:
        self.reports_dir = reports_dir

    def alert_report(self) -> dict[str, Any]:
        result = read_csv_report(self.reports_dir, "alerts.csv", lambda f: f.drop(columns=["month_idx"], errors="ignore"))
        if not result["available"]:
            return result
        counts: dict[str, int] = {}
        for row in result["data"]:
            counts[str(row.get("status"))] = counts.get(str(row.get("status")), 0) + 1
        baseline: dict[str, float] | None = None
        summary = self.reports_dir / "summary.json"
        if summary.is_file():
            raw = json.loads(summary.read_text(encoding="utf-8")).get("baseline", {})
            baseline = {k: float(v) for k, v in raw.items() if isinstance(v, (int, float)) and v is not None}
        result["summary_counts"] = counts
        result["baseline_comparison"] = baseline
        return result
