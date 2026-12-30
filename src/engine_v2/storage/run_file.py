"""Формат траектории для сохранения и просмотра"""

from pydantic import BaseModel, ConfigDict

from ..events import Event
from ..session import Attempt, GameSession
from ..world.world_state import WorldState


class RunFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    initial: WorldState
    events: tuple[Event, ...] = ()
    trace: tuple[Attempt, ...] | None = None

    @classmethod
    def from_session(cls, session: GameSession) -> "RunFile":
        return cls(
            initial=session.log.replay(0),
            events=session.log.events,
            trace=tuple(session.trace),
        )

    def restore(self) -> GameSession:
        """Продолжить партию из записанных изменений без повторного вызова действий"""
        session = GameSession(self.initial)
        for event in self.events:
            if not event.participants:
                raise ValueError(f"У события {event.id} нет действующего лица")
            for actor in event.participants:
                session.game.state.get_actor(actor)
            session.game.state.get_location(event.location_id)
            rebuilt = session.log.record(
                event.kind, event.location_id, event.participants[0], event.changes
            )
            if rebuilt != event:
                raise ValueError(
                    f"Событие {event.id} не соответствует формату EventLog"
                )
            event.apply(session.game.state)
        session.trace.extend(self.trace or ())
        return session
