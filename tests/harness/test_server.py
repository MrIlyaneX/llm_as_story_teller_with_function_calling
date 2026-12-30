import asyncio
from concurrent.futures import wait

import pytest

from src.harness.parsers import parse_lfm3, parse_qwen, parse_reply
from src.harness.server import ModelServer, Request

weather = """<tool_call>
{"name":"forecast","arguments":{"city":"Paris","days":2}}
</tool_call>"""


def test_qwen_calls_in_order() -> None:
    clock = """<tool_call>{"name":"clock","arguments":{}}</tool_call>"""
    raw = f"<think>{clock}</think>Сейчас проверю.\n{weather}\n{clock}"
    reply = parse_reply(raw, parse_qwen)
    assert reply.status == "tool_calls"
    assert reply.text == "Сейчас проверю."
    assert reply.tool_calls == (
        {"name": "forecast", "arguments": {"city": "Paris", "days": 2}},
        {"name": "clock", "arguments": {}},
    )


def test_lfm3_parameters() -> None:
    raw = """</think><tool_call>
<function=filter>
<parameter=condition>x < 5 & y > 2</parameter>
<parameter=ids>[2, 5]</parameter>
<parameter=limit>10</parameter>
<parameter=enabled>true</parameter>
</function>
</tool_call>"""
    (call,) = parse_reply(raw, parse_lfm3).tool_calls
    assert call["name"] == "filter"
    assert call["arguments"] == {
        "condition": "x < 5 & y > 2",
        "ids": [2, 5],
        "limit": 10,
        "enabled": True,
    }


def test_no_call_and_unfinished_answers() -> None:
    assert parse_reply("Не хватает данных", parse_qwen).status == "text"
    assert parse_reply("""{"calls":[]}""", parse_qwen).status == "no_call"
    assert parse_reply("<think>...</think>", parse_qwen).status == "empty"
    assert parse_reply("<think>...", parse_lfm3).status == "truncated"
    assert parse_reply(weather, parse_qwen, tools=False).status == "invalid"
    assert parse_reply(weather, parse_qwen, "abort").status == "error"
    assert parse_reply(weather, parse_qwen, "length").status == "truncated"
    assert (
        parse_reply(weather.removesuffix("</tool_call>"), parse_qwen).status
        == "truncated"
    )


@pytest.mark.parametrize(
    "bad_call",
    [
        "not json",
        """{"name":"bad","arguments":[]}""",
        """{"name":"bad","arguments":{"city":"A","city":"B"}}""",
    ],
)
def test_invalid_second_call_cancels_both(bad_call: str) -> None:
    raw = f"{weather}<tool_call>{bad_call}</tool_call>"
    reply = parse_reply(raw, parse_qwen)
    assert reply.status == "invalid" and reply.error
    assert not reply.tool_calls and reply.raw == raw


def test_lfm3_duplicate_parameter() -> None:
    param = "<parameter=x>2</parameter>"
    raw = f"<tool_call><function=f>{param}{param}</function></tool_call>"
    assert parse_reply(raw, parse_lfm3).status == "invalid"


class FakeModel:
    def start(self) -> None:
        self.ready = asyncio.Event()

    async def async_generate(self, request: Request) -> tuple[str, str]:
        if request.tools:
            await asyncio.wait_for(self.ready.wait(), timeout=3)
            return weather, "stop"
        if request.request_id == "slow":
            await asyncio.sleep(0.15)
            return "Готово", "stop"
        if request.request_id == "dead":
            raise ChildProcessError("Потеряна связь с моделью")
        if not request.messages:
            raise ValueError("Пустой запрос")
        self.ready.set()
        return request.messages[-1]["content"], "stop"

    def shutdown(self) -> None:
        pass


def test_shared_server() -> None:
    server = ModelServer(FakeModel(), parse_qwen, max_concurrent=2)
    messages = [{"role": "user", "content": "Какая погода в Париже?"}]
    tools = [{"type": "function", "function": {"name": "forecast"}}]
    server.start()
    try:
        slow = server.submit(Request("tools", messages, tools))
        bad = server.submit(Request("bad", []))
        assert bad.result(timeout=5).error == "ValueError: Пустой запрос"
        with pytest.raises(TimeoutError):
            slow.result(timeout=0.02)
        with pytest.raises(ValueError, match="уже выполняется"):
            server.submit(Request("tools", messages))

        text = server.submit(Request("text", messages))
        assert text.result(timeout=5).text == "Какая погода в Париже?"
        assert slow.result(timeout=5).tool_calls[0]["name"] == "forecast"
        assert server.is_alive()
    finally:
        server.stop()
    assert server.exitcode == 0


def test_cancelled_reply_does_not_reach_the_next_request() -> None:
    server = ModelServer(FakeModel(), parse_qwen, max_concurrent=1)
    server.start()
    try:
        slow = server.submit(Request("slow", []))
        assert slow.cancel()
        with pytest.raises(ValueError):
            server.submit(Request("slow", []))
        reply = server.submit(Request("next", [{"role": "user", "content": "Привет"}]))
        assert reply.result(timeout=5).text == "Привет"
        assert slow.cancelled()
    finally:
        server.stop()


def test_engine_failure() -> None:
    server = ModelServer(FakeModel(), parse_qwen, max_concurrent=1)
    server.start()
    try:
        for key in ("dead", "next"):
            reply = server.submit(Request(key, [])).result(timeout=5)
            assert reply.status == "fatal" and reply.error == "Потеряна связь с моделью"
    finally:
        server.stop()


def test_process_death_resolves_pending_requests() -> None:
    server = ModelServer(FakeModel(), parse_qwen)
    server.start()
    try:
        pending = server.submit(Request("wait", [], [{"type": "function"}]))
        server.terminate()
        reply = pending.result(timeout=5)
        assert reply.status == "fatal"
        assert reply.error and "Процесс модели" in reply.error
    finally:
        server.stop()


def test_stop_cancels_pending_requests() -> None:
    server = ModelServer(FakeModel(), parse_qwen)
    server.start()
    pending = server.submit(Request("slow", []))
    server.stop()
    assert pending.cancelled()
    assert not wait([pending], timeout=0.1).not_done
