"""Модуль сохраняет, читает и удаляет записи об обращениях к модели"""

from collections.abc import Sequence

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from .models import PredictionHistory


def save_prediction(db: Session, prediction: PredictionHistory) -> None:
    with db.begin():
        db.add(prediction)


def list_predictions(
    db: Session, world_id: str | None, limit: int, offset: int
) -> Sequence[PredictionHistory]:
    query = select(PredictionHistory).order_by(PredictionHistory.id.desc())
    if world_id is not None:
        query = query.where(
            PredictionHistory.request["world_id"].as_string() == world_id
        )
    return db.scalars(query.limit(limit).offset(offset)).all()


def prediction_timings(db: Session) -> Sequence[tuple[int, float]]:
    query = select(PredictionHistory.status_code, PredictionHistory.response_time_ms)
    return [(status, elapsed) for status, elapsed in db.execute(query)]


def delete_predictions(db: Session) -> int:
    with db.begin():
        result = db.connection().execute(delete(PredictionHistory))
        return result.rowcount
