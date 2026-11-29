from pydantic import BaseModel
from typing import Any


class DegradationSummaryResponse(BaseModel):
    available: bool
    report: str
    message: str | None = None
    row_count: int = 0
    summary_counts: dict[str, int] = {}
    baseline_comparison: dict[str, float] | None = None
    data: list[dict[str, Any]] = []