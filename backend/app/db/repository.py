from typing import Any


class PredictionRepository:
    def __init__(self, db: Any | None) -> None:
        self.db = db

    def add_prediction(self, user_id: int | None, result: dict[str, Any], payload: dict[str, Any]) -> bool:
        if self.db is None:
            return False
        try:
            from .models import PredictionHistory
            self.db.add(PredictionHistory(
                user_id=user_id,
                predicted_class=result["predicted_class"],
                predicted_label=result["predicted_label"],
                confidence=result.get("confidence"),
                probabilities=result["probabilities"],
                model_version=result.get("model_version"),
                input_payload=payload,
            ))
            self.db.commit()
            return True
        except Exception:
            self.db.rollback()
            return False

    def recent(self, user_id: int, limit: int = 25) -> list[dict[str, Any]]:
        if self.db is None:
            return []
        from sqlalchemy import select
        from .models import PredictionHistory
        rows = self.db.execute(
            select(PredictionHistory)
            .where(PredictionHistory.user_id == user_id)
            .order_by(PredictionHistory.id.desc())
            .limit(limit)
        ).scalars().all()
        return [{
            "id": r.id, "created_at": r.created_at.isoformat() if r.created_at else None,
            "predicted_label": r.predicted_label, "confidence": r.confidence,
            "model_version": r.model_version,
            **{f"p_{k}": round(float(v), 4) for k, v in (r.probabilities or {}).items()},
            "Age": r.input_payload.get("Age"), "Annual_Income": r.input_payload.get("Annual_Income"),
            "Outstanding_Debt": r.input_payload.get("Outstanding_Debt"),
            "Credit_Mix": r.input_payload.get("Credit_Mix"),
        } for r in rows]


class MonitoringEventRepository:
    def __init__(self, db: Any | None) -> None:
        self.db = db

    def add(self, user_id: int | None, event_type: str, status: str, payload: dict[str, Any]) -> bool:
        if self.db is None:
            return False
        try:
            from .models import MonitoringEvent
            self.db.add(MonitoringEvent(user_id=user_id, event_type=event_type, status=status, payload=payload))
            self.db.commit()
            return True
        except Exception:
            self.db.rollback()
            return False

    def recent(self, limit: int = 25) -> list[dict[str, Any]]:
        if self.db is None:
            return []
        from sqlalchemy import select
        from .models import MonitoringEvent
        rows = self.db.execute(select(MonitoringEvent).order_by(MonitoringEvent.id.desc()).limit(limit)).scalars().all()
        return [{"id": r.id, "created_at": r.created_at.isoformat() if r.created_at else None,
                 "event_type": r.event_type, "status": r.status, "payload": r.payload} for r in rows]
