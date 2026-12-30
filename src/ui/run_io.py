"""Чтение экспорта игровых моделей"""

import json

from src.engine_v2 import EventLog, WorldState
from src.engine_v2.session import Attempt
from src.engine_v2.storage.run_file import RunFile


def read_run(data: bytes) -> tuple[WorldState, EventLog, tuple[Attempt, ...] | None]:
    payload = json.loads(data)
    if not isinstance(payload, dict):
        raise ValueError("Ожидается JSON-объект")
    if payload.keys() <= WorldState.model_fields.keys():
        run = RunFile(initial=WorldState.model_validate(payload))
    else:
        trace = payload.get("trace")
        if isinstance(trace, list):
            for index, attempt in enumerate(trace, start=1):
                if isinstance(attempt, dict):
                    attempt.setdefault("id", index)
        run = RunFile.model_validate(payload)

    log = EventLog(run.initial)
    current = run.initial.model_copy(deep=True)
    for event in run.events:
        if not event.participants:
            raise ValueError(f"У события {event.id} нет действующего лица")
        for actor in event.participants:
            current.get_actor(actor)
        current.get_location(event.location_id)
        children = {change.before.child_id for change in event.changes}
        if len(children) != len(event.changes) or any(
            change.before.child_id != change.after.child_id for change in event.changes
        ):
            raise ValueError(f"Некорректные связи события {event.id}")
        rebuilt = log.record(
            event.kind, event.location_id, event.participants[0], event.changes
        )
        if rebuilt != event:
            raise ValueError(f"Событие {event.id} не соответствует формату EventLog")
        event.apply(current)
        current.check_links()
    return current, log, run.trace
