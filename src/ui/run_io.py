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

    session = run.restore()
    return session.game.state, session.log, run.trace
