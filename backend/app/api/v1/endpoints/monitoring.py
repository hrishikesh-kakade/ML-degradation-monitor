import pandas as pd
from fastapi import APIRouter, Depends, HTTPException

from backend.app.api.dependencies import artifacts, get_current_user, monitoring_service
from backend.app.db.models import User
from backend.app.db.repository import MonitoringEventRepository
from backend.app.db.session import get_db
from backend.app.schemas.monitoring import LabelledBatch, ReportResponse
from mlmon.config import TARGET
from mlmon.data import clean
from mlmon.monitoring import evaluate_batch
from mlmon.utils import sanitize

router = APIRouter()


@router.get("/summary", response_model=ReportResponse)
def monitoring_summary() -> dict:
    return monitoring_service.summary()


@router.get("/performance", response_model=ReportResponse)
def monitoring_performance() -> dict:
    return monitoring_service.performance()


@router.get("/drift", response_model=ReportResponse)
def monitoring_drift() -> dict:
    return monitoring_service.drift()


@router.get("/prediction-drift", response_model=ReportResponse)
def prediction_drift() -> dict:
    return monitoring_service.prediction_drift()


@router.get("/quality", response_model=ReportResponse)
def data_quality() -> dict:
    return monitoring_service.quality()


@router.get("/retrain-simulation", response_model=ReportResponse)
def retrain_simulation() -> dict:
    return monitoring_service.retrain_simulation()


@router.get("/events", summary="Recent monitoring events stored in SQLite")
def events(db=Depends(get_db)) -> dict:
    rows = MonitoringEventRepository(db).recent()
    return {"available": db is not None, "report": "monitoring_events", "message": None, "row_count": len(rows), "data": rows}


@router.post("/evaluate", summary="Score a labelled production batch against baseline and training reference")
def evaluate_new_batch(body: LabelledBatch, user: User = Depends(get_current_user), db=Depends(get_db)) -> dict:
    if not artifacts.ready:
        raise HTTPException(503, artifacts.load_error or "ML artifacts are unavailable")
    df, _ = clean(pd.DataFrame(body.records))
    if TARGET not in df or df.empty:
        raise HTTPException(422, "records must contain a valid Credit_Score label (Poor/Standard/Good)")
    result = sanitize(evaluate_batch(artifacts.model, artifacts.meta["baseline"], artifacts.reference, df))
    MonitoringEventRepository(db).add(user.id, "batch_evaluation", result["status"], {
        "rows": len(df), "metrics": result["metrics"], "delta_f1": result["delta_f1"],
        "delta_auc": result["delta_auc"], "drift_summary": result["drift_summary"],
        "drifted_features": result["drifted_features"],
    })
    return result
