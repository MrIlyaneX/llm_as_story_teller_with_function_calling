"""Ходы в таверне с заданными ответами модели"""

import asyncio
import json
from concurrent.futures import Future
from unittest.mock import Mock

import pytest

from src.config import ROOT, load_config
from src.engine_v2 import GameSession
from src.engine_v2.game import Inspection, Speech
from src.engine_v2.storage.run_file import RunFile
from src.harness.harness import Harness, Turn
from src.harness.parsers import Reply, parse_qwen, parse_reply
from src.harness.server import ModelServer, Request

config = load_config(ROOT / "configs/harness.yaml")


@pytest.fixture
def session() -> GameSession:
    run = RunFile.model_validate_json((ROOT / config["world"]).read_bytes())
    return GameSession(run.initial)


def call(name: str, **args: object) -> str:
    data = json.dumps({"name": name, "arguments": args}, ensure_ascii=False)
    return f"<tool_call>{data}</tool_call>"


def scripted(session: GameSession, *answers: str, **limits: int) -> Harness:
    server = Mock(spec=ModelServer)
    replies = []
    for raw in answers:
        future: Future[Reply] = Future()
        future.set_result(parse_reply(raw, parse_qwen))
        replies.append(future)
    server.submit.side_effect = replies
    return Harness(session, server, **(config["turn"] | limits))


def play(
    session: GameSession, message: str, *answers: str, actor: int = 3, **limits: int
) -> Turn:
    harness = scripted(session, *answers, **limits)
    return asyncio.run(harness.handle(message, actor_id=actor))


def test_yard_reveals_the_well(session: GameSession) -> None:
    turn = play(
        session,
        "Выйду во двор и осмотрю колодец.",
        call("move", destination_id=2),
        call("inspect", target_id=7),
        "Колодец каменный.",
    )
    first, after_move, after_look = turn.steps
    assert "Колодец" not in first.request.messages[0]["content"]
    assert "Колодец [7]" in after_move.request.messages[0]["content"]
    assert "Нер" not in after_move.request.messages[0]["content"]
    assistant, tool = after_move.request.messages[-2:]
    assert assistant["role"] == "assistant" and tool["role"] == "tool"
    assert assistant["tool_calls"][0]["id"] == tool["tool_call_id"]
    assert json.loads(tool["content"]) == {"ok": True, "data": {"path": [1, 2]}}
    assert after_look.request.messages[-1]["name"] == "inspect"
    well = json.loads(after_look.request.messages[-1]["content"])["data"]
    assert well["type"] == "предмет" and well["description"] == "Каменный"
    assert session.game.state.location_of(3) == session.game.state.locations[2]
    assert len(session.trace) == 2 and len(session.log.events) == 1
    assert turn.stop == "text"


def test_look_around_keeps_observer_separate(session: GameSession) -> None:
    turn = play(
        session,
        "Выйду во двор и осмотрюсь.",
        call("move", destination_id=2),
        call("inspect"),
        "Ты видишь колодец у конюшни.",
    )
    initial, look, answer = turn.steps
    hall = initial.request.messages[0]["content"]
    assert "Действующее лицо: Ринн [3]" in hall
    assert "Положение персонажа: у окна" in hall
    assert "Персонажи: Нер [9] (у двери)" in hall
    assert "Предметы: Лютня [4] (на скамье)" in hall
    assert "Выходы: Двор [2]" in hall
    assert "Колодец у конюшни" in look.request.messages[0]["content"]

    yard = json.loads(answer.request.messages[-1]["content"])["data"]
    assert yard["type"] == "локация" and yard["observer"] == "Ринн"
    assert yard["visible_in_location"] == {"Предметы": {"7": "Колодец"}}
    assert "contents" not in yard
    assert look.result and isinstance(look.result.data, Inspection)
    assert look.result.data.contents == {3: "Ринн", 7: "Колодец"}


def test_foreign_bag_hides_its_contents(session: GameSession) -> None:
    state = session.game.state
    state.place(5, 1, "у окна")
    turn = play(
        session,
        "Осмотрюсь и загляну в рюкзак у окна.",
        call("inspect"),
        call("inspect", target_id=5),
        "Ты видишь кожаный рюкзак.",
        actor=9,
    )
    room, bag, answer = turn.steps
    context = room.request.messages[0]["content"]
    assert "Действующее лицо: Нер [9]" in context
    assert "Контейнеры: Рюкзак [5] (у окна)" in context
    visible = json.loads(bag.request.messages[-1]["content"])["data"]
    assert visible["visible_in_location"]["Персонажи"] == {"3": "Ринн"}
    assert all("Кошель" not in msg["content"] for msg in answer.request.messages)
    assert "contents" not in json.loads(answer.request.messages[-1]["content"])["data"]
    assert not session.log.events


def test_put_lute_in_pack(session: GameSession) -> None:
    turn = play(
        session,
        "Загляну в рюкзак, уберу туда лютню и выйду во двор.",
        call("inspect", target_id=5),
        call("transfer", item_id=4, destination_id=5),
        call("move", destination_id=2),
        "[]",
    )
    first = turn.steps[0]
    inventory = first.request.messages[0]["content"]
    assert "Кошель [6] (внутри: Рюкзак [5])" in inventory
    assert first.result and isinstance(first.result.data, Inspection)
    assert first.result.data.contents == {6: "Кошель"}
    bag = json.loads(turn.steps[1].request.messages[-1]["content"])["data"]
    assert bag["type"] == "контейнер" and bag["contents"] == {"6": "Кошель"}
    state = session.game.state
    assert state.placements[4].parent_id == 5
    assert state.ownership[4].owner_id == 3
    assert state.location_of(4) == state.locations[2]
    assert len(session.log.events) == 2 and session.log.replay() == state
    assert turn.stop == "no_call"


def test_unknown_exit_then_correct_move(session: GameSession) -> None:
    turn = play(
        session,
        "Выйду из зала во двор.",
        call("move", destination_id=11),
        call("move", destination_id=2),
        "[]",
    )
    denied, moved = session.trace
    assert not denied.ok and denied.event_id is None
    assert moved.ok and moved.event_id == session.log.events[0].id
    assert turn.steps[0].reply.status == "tool_calls"
    assert session.game.state.location_of(3) == session.game.state.locations[2]
    assert session.game.state == session.log.replay()


def test_ask_ner_after_failed_inspection(session: GameSession) -> None:
    turn = play(
        session,
        "Попробую разглядеть колодец из окна. Если не видно, спрошу у Нера.",
        call("inspect", target_id=7),
        call("talk", target_ids=[9], text="Нер, где здесь колодец?"),
        "[]",
    )
    denied, question, _ = turn.steps
    assert denied.result and not denied.result.ok
    feedback = json.loads(question.request.messages[-1]["content"])
    assert not feedback["ok"] and feedback["reason"] == denied.result.reason
    assert question.result and isinstance(question.result.data, Speech)
    assert [attempt.ok for attempt in session.trace] == [False, True]
    assert not session.log.events and session.game.state == session.log.replay(0)


def test_invalid_args_never_reach_game(session: GameSession) -> None:
    invalid = call("move", destination_id="двор")
    turn = play(
        session,
        "Выйду подышать во двор.",
        invalid,
        call("move", destination_id=2),
        "[]",
        actor=9,
    )
    first = turn.steps[0]
    assert first.reply.status == "invalid" and first.reply.raw == invalid
    assert first.result is None
    assert "Рюкзак" not in first.request.messages[0]["content"]
    assert len(session.trace) == 1 and session.trace[0].actor_id == 9
    assert session.game.state.placements[9].parent_id == 2
    assert session.game.state.placements[3].parent_id == 1


def test_no_partial_execution_or_actor_override(session: GameSession) -> None:
    turn = play(
        session,
        "Возьму лютню с собой во двор.",
        call("transfer", item_id=4, destination_id=3) + call("move", destination_id=2),
        call("move", destination_id=2, actor_id=9),
    )
    assert turn.stop == "invalid" and len(turn.steps) == 2
    assert not session.trace and not session.log.events
    assert session.game.state == session.log.replay(0)


def test_text_is_not_an_action(session: GameSession) -> None:
    turn = play(session, "Выйду во двор.", "Ты уже во дворе.")
    assert turn.stop == "text" and turn.steps[0].result is None
    assert not session.trace and session.game.state == session.log.replay(0)


def test_step_limit_keeps_the_last_confirmed_result(session: GameSession) -> None:
    turn = play(
        session,
        "Выйду и осмотрюсь во дворе.",
        call("move", destination_id=2),
        max_steps=1,
    )
    assert turn.stop == "limit"
    assert len(session.trace) == 1 and session.game.state.placements[3].parent_id == 2


def test_timeout_cancels_the_wait(session: GameSession) -> None:
    server = Mock(spec=ModelServer)
    pending: Future[Reply] = Future()
    server.submit.return_value = pending
    options = config["turn"] | {"timeout": 0.05}
    harness = Harness(session, server, **options)
    turn = asyncio.run(harness.handle("Подниму лютню.", actor_id=3))
    assert turn.stop == "timeout" and pending.cancelled()
    assert not session.trace and not session.log.events


def test_messages_share_one_game(session: GameSession) -> None:
    harness = scripted(
        session,
        call("transfer", item_id=4, destination_id=5),
        "[]",
        call("move", destination_id=2),
        "[]",
        call("inspect", target_id=5),
        "Внутри лютня и кошель.",
    )

    async def play_messages() -> None:
        pack, leave, look = await asyncio.gather(
            harness.handle("Уберу лютню в рюкзак.", actor_id=3),
            harness.handle("Выйду во двор.", actor_id=3),
            harness.handle("Проверю, что лежит в рюкзаке.", actor_id=3),
        )
        assert (pack.stop, leave.stop, look.stop) == ("no_call", "no_call", "text")
        assert "Колодец [7]" in look.steps[0].request.messages[0]["content"]
        result = look.steps[0].result
        assert result and isinstance(result.data, Inspection)
        assert result.data.contents == {4: "Лютня", 6: "Кошель"}

    asyncio.run(play_messages())
    assert [a.action for a in session.trace] == ["transfer", "move", "inspect"]
    assert len(session.log.events) == 2 and session.game.state == session.log.replay()
    assert session.game.state.location_of(4) == session.game.state.locations[2]


def test_actor_is_chosen_for_each_message(session: GameSession) -> None:
    harness = scripted(
        session, call("move", destination_id=2), "[]", call("inspect"), "[]"
    )
    with asyncio.Runner() as runner:
        ner = runner.run(harness.handle("Выйду во двор.", actor_id=9))
        rinn = runner.run(harness.handle("Осмотрюсь в зале.", actor_id=3))

    assert "Рюкзак" not in ner.steps[0].request.messages[0]["content"]
    assert "Рюкзак [5]" in rinn.steps[0].request.messages[0]["content"]
    assert session.game.state.placements[9].parent_id == 2
    assert session.game.state.placements[3].parent_id == 1
    assert [a.actor_id for a in session.trace] == [9, 3]
    assert len(session.log.events) == 1


class SharedModel:
    """Первая партия ждет запроса второй, ответы приходят в обратном порядке"""

    def start(self) -> None:
        self.ready = asyncio.Event()

    async def async_generate(self, request: Request) -> tuple[str, str]:
        last = request.messages[-1]
        if last["role"] == "tool":
            return "[]", "stop"
        if last["content"] == "Выйду во двор.":
            await asyncio.wait_for(self.ready.wait(), timeout=2)
            return call("move", destination_id=2), "stop"
        self.ready.set()
        return call("transfer", item_id=4, destination_id=9), "stop"

    def shutdown(self) -> None:
        pass


def test_games_share_only_server(session: GameSession) -> None:
    other = GameSession(session.log.replay(0))
    server = ModelServer(SharedModel(), parse_qwen, max_concurrent=2)
    server.start()
    try:
        first = Harness(session, server, **config["turn"])
        second = Harness(other, server, **config["turn"])

        async def play_both() -> None:
            left, right = await asyncio.gather(
                first.handle("Выйду во двор.", actor_id=3),
                second.handle("Подниму лютню.", actor_id=9),
            )
            assert left.stop == right.stop == "no_call"

        asyncio.run(play_both())
    finally:
        server.stop()

    assert session.game.state.placements[3].parent_id == 2
    assert session.game.state.ownership[4].owner_id is None
    assert other.game.state.placements[3].parent_id == 1
    assert other.game.state.ownership[4].owner_id == 9
    assert [a.actor_id for a in session.trace] == [3]
    assert [a.actor_id for a in other.trace] == [9]
