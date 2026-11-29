from typing import Any, Optional

from pydantic import BaseModel, Field, create_model

from mlmon.config import CAT_FEATURES
from mlmon.data import RAW_NUM

_fields: dict[str, Any] = {c: (Optional[float], Field(None, ge=lo, le=hi)) for c, (lo, hi) in RAW_NUM.items()}
_fields["Credit_History_Age_Months"] = (Optional[float], Field(None, ge=0, le=700))
_fields["Type_of_Loan"] = (Optional[str], Field(None, max_length=300))
for _c in CAT_FEATURES:
    _fields[_c] = (Optional[str], Field(None, max_length=60))

# All fields are optional: missing numerics are median-imputed, missing categoricals become "Unknown".
PredictionRequest = create_model("PredictionRequest", **_fields)


class PredictionResponse(BaseModel):
    predicted_class: int
    predicted_label: str
    confidence: float
    probabilities: dict[str, float]
    model_version: str | None = None
