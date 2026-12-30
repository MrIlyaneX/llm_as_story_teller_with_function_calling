"""Схемы действий и проверка вызовов до обращения к игре"""

from dataclasses import replace
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .parsers import Reply
from .server import Request


class Arguments(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")


class Inspect(Arguments):
    """Осмотреть объект или текущую локацию"""

    target_id: int | None = Field(None, description="ID объекта, без него осмотреться")


class Move(Arguments):
    """Переместить только действующее лицо в другую локацию без спутников"""

    destination_id: int = Field(description="ID конечной локации")


class Talk(Arguments):
    """Передать реплику собеседникам без генерации их ответа"""

    target_ids: list[int] = Field(min_length=1, description="Список ID собеседников")
    text: str = Field(pattern=r"\S", description="Слова, которые игрок просит сказать")


class Transfer(Arguments):
    """Поднять, положить или переложить предмет"""

    item_id: int = Field(description="ID предмета")
    destination_id: int = Field(description="ID персонажа, контейнера или локации")
    position: str | None = Field(
        None, description="Положение предмета, например на столе"
    )


ACTIONS: dict[str, type[Arguments]] = {
    "inspect": Inspect,
    "move": Move,
    "talk": Talk,
    "transfer": Transfer,
}


def tool_schemas(*names: str) -> list[dict[str, Any]]:
    """Без списка имен предложить все четыре действия"""
    tools = []
    for name in names or ACTIONS:
        params = ACTIONS[name].model_json_schema()
        params.pop("title")
        for field in params["properties"].values():
            field.pop("title", None)
        function = {
            "name": name,
            "description": params.pop("description"),
            "parameters": params,
        }
        tools.append({"type": "function", "function": function})
    return tools


def validate_reply(request: Request, reply: Reply) -> Reply:
    if reply.status != "tool_calls":
        return reply

    offered = {tool["function"]["name"] for tool in request.tools or []}
    for index, call in enumerate(reply.tool_calls, 1):
        name = call["name"]
        if name not in offered or name not in ACTIONS:
            error = f"Вызов {index}: инструмент {name} не предложен"
            return replace(reply, status="invalid", tool_calls=(), error=error)
        try:
            ACTIONS[name].model_validate(call["arguments"])
        except ValidationError as exc:
            issue = exc.errors(include_input=False, include_url=False)[0]
            path = ".".join(map(str, issue["loc"]))
            error = f"Вызов {index}: {name}.{path}: " + issue["msg"]
            return replace(reply, status="invalid", tool_calls=(), error=error)
    return reply
