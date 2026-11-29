from fastapi import APIRouter

from backend.app.api.dependencies import artifacts, monitoring_service
from backend.app.schemas.monitoring import ReportResponse
from mlmon.config import ART

router = APIRouter()


@router.get("", summary="Registered model")
def list_models() -> dict:
    m = artifacts.meta
    return {
        "available": artifacts.ready,
        "models": [{
            "version": m.get("version"),
            "model_type": m.get("model_type"),
            "estimator": type(artifacts.model.named_steps["clf"]).__name__,
            "feature_count": len(m.get("features", [])),
            "trained_months": ", ".join(str(x) for x in m.get("train_months", [])),
            "validation_months": ", ".join(str(x) for x in m.get("val_months", [])),
            "created_utc": m.get("created_utc"),
            "data_source": m.get("data_source"),
        }] if artifacts.ready else [],
        "load_error": artifacts.load_error,
    }


@router.get("/health", summary="Model health")
def model_health() -> dict:
    return {
        "status": "ready" if artifacts.ready else "unavailable",
        "model_loaded": artifacts.model is not None,
        "metadata_loaded": bool(artifacts.meta),
        "reference_sample_present": (ART / "reference_sample.csv.gz").is_file(),
    }


@router.get("/metrics", summary="Baseline (validation) metrics")
def model_metrics() -> dict:
    base = artifacts.meta.get("baseline")
    if not base:
        return {"available": False, "message": "Baseline metrics are missing. Run the pipeline.", "metrics": {}}
    return {"available": True, "message": None,
            "metrics": {k: float(v) for k, v in base.items() if isinstance(v, (int, float)) and v == v}}


@router.get("/comparison", response_model=ReportResponse, summary="Candidate model comparison")
def model_comparison() -> dict:
    return monitoring_service.model_comparison()
