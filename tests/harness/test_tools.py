import pytest

from src.harness.parsers import Reply, ToolCall, parse_lfm3, parse_qwen, parse_reply
from src.harness.server import Request
from src.harness.tools import tool_schemas, validate_reply


def test_move_accepts_an_id_without_loading_the_world() -> None:
    messages = [{"role": "user", "content": "Пойду на рынок"}]
    request = Request("step", messages, tool_schemas())
    raw = """<tool_call>{"name":"move","arguments":{"destination_id":11}}</tool_call>"""
    result = validate_reply(request, parse_reply(raw, parse_qwen))
    assert result.status == "tool_calls" and result.raw == raw
    assert result.tool_calls == ({"name": "move", "arguments": {"destination_id": 11}},)


def test_only_offered_tools_are_allowed() -> None:
    request = Request("look", [], tool_schemas("inspect"))
    raw = """<tool_call>{"name":"move","arguments":{"destination_id":11}}</tool_call>"""
    result = validate_reply(request, parse_reply(raw, parse_qwen))
    assert result.status == "invalid" and not result.tool_calls
    assert result.error and "move" in result.error


@pytest.mark.parametrize("value", ["лес", "11", True, 11.0, None])
def test_move_requires_an_integer(value: object) -> None:
    request = Request("move", [], tool_schemas("move"))
    call: ToolCall = {"name": "move", "arguments": {"destination_id": value}}
    reply = Reply("tool_calls", tool_calls=(call,))
    result = validate_reply(request, reply)
    assert result.status == "invalid" and not result.tool_calls
    assert result.error and "move.destination_id" in result.error


def test_bad_second_call_keeps_raw_but_returns_no_actions() -> None:
    request = Request("steps", [], tool_schemas())
    raw = """<tool_call>{"name":"inspect","arguments":{}}</tool_call>
<tool_call>
{"name":"transfer","arguments":{"item_id":5,"destination_id":8,"actor_id":3}}
</tool_call>"""
    result = validate_reply(request, parse_reply(raw, parse_qwen))
    assert result.status == "invalid" and not result.tool_calls
    assert result.error and "transfer.actor_id" in result.error
    assert result.raw == raw


def test_lfm3_actions() -> None:
    request = Request("steps", [], tool_schemas())
    raw = """<tool_call><function=inspect></function></tool_call>
<tool_call><function=talk>
<parameter=target_ids>[5, 8]</parameter>
<parameter=text>Где мост?</parameter>
</function></tool_call>
<tool_call><function=transfer>
<parameter=item_id>4</parameter>
<parameter=destination_id>3</parameter>
</function></tool_call>"""
    reply = validate_reply(request, parse_reply(raw, parse_lfm3))
    assert reply.status == "tool_calls"
    assert reply.tool_calls[1]["arguments"] == {
        "target_ids": [5, 8],
        "text": "Где мост?",
    }


def test_non_call_replies_pass_through() -> None:
    request = Request("chat", [], tool_schemas())
    for reply in (
        Reply("text", text="Привет"),
        Reply("no_call"),
        Reply("error", error="Нет GPU"),
    ):
        assert validate_reply(request, reply) == reply
