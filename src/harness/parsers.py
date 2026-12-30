"""Текст ответа и нативные вызовы Qwen3 и LFM3"""

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from typing_extensions import TypedDict


class ToolCall(TypedDict):
    name: str
    arguments: dict[str, Any]


ToolParser = Callable[[str], ToolCall]
ReplyStatus = Literal[
    "text", "tool_calls", "no_call", "empty", "truncated", "invalid", "error", "fatal"
]


@dataclass(frozen=True, slots=True)
class Reply:
    status: ReplyStatus
    raw: str = ""
    text: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    error: str | None = None


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Повторный ключ в JSON")
    return obj


def parse_qwen(block: str) -> ToolCall:
    call = json.loads(block, object_pairs_hook=_unique)
    if not isinstance(call, dict) or call.keys() != {"name", "arguments"}:
        raise ValueError("Ожидаются name и arguments")
    name, args = call["name"], call["arguments"]
    if not isinstance(name, str) or not name.strip() or not isinstance(args, dict):
        raise ValueError("Нужны имя функции и объект аргументов")
    return ToolCall(name=name, arguments=args)


def parse_lfm3(block: str) -> ToolCall:
    function = re.fullmatch(r"<function=([\w.-]+)>(.*)</function>", block, re.S)
    if not function:
        raise ValueError("Ожидается блок function")
    args = {}
    body = function[2].strip()
    while body:
        param = re.match(r"<parameter=([\w.-]+)>(.*?)</parameter>", body, re.S)
        if not param or param[1] in args or "<parameter=" in param[2]:
            raise ValueError("Неверный или повторный параметр")
        key, value = param[1], param[2].strip()
        # LFM3 выводит строки без кавычек и XML-экранирования
        try:
            args[key] = json.loads(value, object_pairs_hook=_unique)
        except json.JSONDecodeError:
            args[key] = value
        body = body[param.end() :].strip()
    return ToolCall(name=function[1], arguments=args)


def parse_reply(
    raw: str, parser: ToolParser, finish: str | None = "stop", *, tools: bool = True
) -> Reply:
    if finish in ("length", None):
        return Reply("truncated", raw)
    if finish != "stop":
        return Reply("error", raw, error=finish)

    text = raw.rpartition("</think>")[2].strip()
    if "<think>" in text:
        return Reply("truncated", raw)
    if not text:
        return Reply("empty", raw)

    prefix, *blocks = text.split("<tool_call>")
    try:
        if tools and text.startswith(("{", "[")):
            if json.loads(text, object_pairs_hook=_unique) in ([], {"calls": []}):
                return Reply("no_call", raw)
            raise ValueError("Вызов без тегов tool_call")
        if re.search(r"</?(?:tool_call|function=|parameter=|\|tool_call)", prefix):
            raise ValueError("Неверная разметка вызова")
        if not blocks:
            return Reply("text", raw, text=text)
        if not tools:
            raise ValueError("Запрос без инструментов")

        calls = []
        for block in blocks:
            payload, end, tail = block.partition("</tool_call>")
            if not end:
                return Reply("truncated", raw)
            if tail.strip():
                raise ValueError("Лишний текст после вызова")
            calls.append(parser(payload.strip()))
        json.dumps(calls, allow_nan=False)
        return Reply("tool_calls", raw, prefix.strip(), tuple(calls))
    except (ValueError, RecursionError) as error:
        return Reply("invalid", raw, error=str(error))
