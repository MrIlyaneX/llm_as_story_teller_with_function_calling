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
