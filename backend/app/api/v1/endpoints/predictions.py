from fastapi import APIRouter, Depends, HTTPException, status

from backend.app.api.dependencies import artifacts, get_current_user, prediction_service
from backend.app.db.models import User
from backend.app.db.repository import PredictionRepository
from backend.app.db.session import get_db
from backend.app.schemas.prediction import PredictionRequest, PredictionResponse

router = APIRouter()


@router.post("", response_model=PredictionResponse, summary="Predict credit score class")
def predict(request: PredictionRequest, user: User = Depends(get_current_user), db=Depends(get_db)) -> PredictionResponse:
    if not artifacts.ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=artifacts.load_error or "ML artifacts are unavailable",
        )
    try:
        payload = request.model_dump()
        result = prediction_service.predict(payload)
        PredictionRepository(db).add_prediction(user.id, result, payload)
        return PredictionResponse(**result)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except Exception:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Prediction could not be completed.")


@router.get("/history", summary="Your most recent predictions (stored in SQLite)")
def history(user: User = Depends(get_current_user), db=Depends(get_db)) -> dict:
    rows = PredictionRepository(db).recent(user.id)
    return {"available": db is not None, "report": "prediction_history", "message": None,
            "row_count": len(rows), "data": rows}


@router.get("/health", summary="Prediction service health")
def prediction_health() -> dict:
    return {
        "status": "ready" if artifacts.ready else "unavailable",
        "model_loaded": artifacts.model is not None,
        "feature_count": len(artifacts.meta.get("features", [])),
    }
