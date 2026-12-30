"""Проверка и исполнение одного вызова модели"""

from dataclasses import dataclass, replace

from src.engine_v2 import ActionResult, GameSession

from .parsers import Reply
from .server import Request
from .tools import validate_reply


@dataclass(slots=True)
class Step:
    request: Request
    reply: Reply
    result: ActionResult | None = None


def execute_tool(
    session: GameSession, actor_id: int, request: Request, reply: Reply
) -> Step:
    """Передать в игру только один корректный вызов от имени выбранного актора"""
    reply = validate_reply(request, reply)
    if reply.status != "tool_calls":
        return Step(request, reply)
    if len(reply.tool_calls) != 1:
        reply = replace(
            reply, status="invalid", tool_calls=(), error="Нужен один вызов"
        )
        return Step(request, reply)

    (call,) = reply.tool_calls
    result = session.execute(actor_id, call["name"], call["arguments"])
    return Step(request, reply, result)
