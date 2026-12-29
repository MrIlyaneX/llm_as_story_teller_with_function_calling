"""Начальный снимок партии и подтверждённые изменения мира"""

from pydantic import BaseModel

from .world.location_models import PlacementChange
from .world.world_state import WorldState


class Event(BaseModel, frozen=True):
    id: int
    time: int
    kind: str
    location_id: int
    participants: tuple[int, ...]
    changes: tuple[PlacementChange, ...]

    def apply(self, state: WorldState, *, reverse: bool = False) -> None:
        """Применить событие целиком, проверив исходные позиции всех участников"""
        updates = {}
        for change in self.changes:
            old, new = change.before, change.after
            if reverse:
                old, new = new, old
            if state.placements.get(old.child_id) != old:
                raise ValueError(f"Событие {self.id} не соответствует состоянию мира")
            updates[new.child_id] = new
        state.placements.update(updates)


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
        changes: tuple[PlacementChange, ...],
    ) -> Event:
        if not changes:
            raise ValueError("Нет изменений для записи")
        participants = [actor_id]
        for change in changes:
            for holder in (change.before.parent_id, change.after.parent_id):
                if holder in self._initial.actors and holder not in participants:
                    participants.append(holder)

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
