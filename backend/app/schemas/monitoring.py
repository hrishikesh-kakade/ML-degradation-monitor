from pydantic import BaseModel, Field
from typing import Any


class ReportResponse(BaseModel):
    available: bool
    report: str
    message: str | None = None
    row_count: int = 0
    data: list[dict[str, Any]] = []

class LabelledBatch(BaseModel):
    records: list[dict[str, Any]] = Field(
        ..., min_length=50, max_length=50000,
        description="Raw rows incl. Credit_Score (Poor/Standard/Good); Month optional",
    )
