"""Начальный снимок партии и подтверждённые изменения мира"""

from pydantic import BaseModel

from .world.location_models import PlacementChange
from .world.world_state import WorldChange, WorldState


class Event(BaseModel, frozen=True):
    id: int
    time: int
    kind: str
    location_id: int
    participants: tuple[int, ...]
    changes: tuple[WorldChange, ...]

    def apply(self, state: WorldState, *, reverse: bool = False) -> None:
        state.apply_changes(self.changes, reverse=reverse)


class EventLog:
    def __init__(self, initial: WorldState) -> None:
        self._initial = initial.model_copy(deep=True)
        self._events: list[Event] = []

    @property
    def events(self) -> tuple[Event, ...]:
        return tuple(self._events)

    def record(
        self,
        kind: str,
        location_id: int,
        actor_id: int,
        changes: tuple[WorldChange, ...],
    ) -> Event:
        if not changes:
            raise ValueError("Нет изменений для записи")
        participants = [actor_id]
        ids: tuple[int | None, int | None]
        for change in changes:
            if isinstance(change, PlacementChange):
                ids = (change.before.parent_id, change.after.parent_id)
            else:
                ids = (change.before.owner_id, change.after.owner_id)
            for person in ids:
                if person is None or person not in self._initial.actors:
                    continue
                if person not in participants:
                    participants.append(person)

        number = len(self._events) + 1
        event = Event(
            id=number,
            time=number,
            kind=kind,
            location_id=location_id,
            participants=tuple(participants),
            changes=changes,
        )
        self._events.append(event)
        return event

    def replay(self, step: int | None = None) -> WorldState:
        """Мир после первых step событий, где ноль означает старт"""
        if step is not None and not 0 <= step <= len(self._events):
            raise ValueError("Такого шага нет в журнале")
        snapshot = self._initial.model_copy(deep=True)
        for event in self._events[:step]:
            event.apply(snapshot)
        return snapshot
