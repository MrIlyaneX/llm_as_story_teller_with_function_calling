"""Ходы через HTTP с настоящим движком и заданными ответами модели"""

import asyncio
import json
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from src.api import main, security, sessions
from src.engine_v2.storage.run_file import RunFile
from src.harness.parsers import parse_qwen
from src.harness.server import ModelServer, Request


def call(name: str, **args: object) -> tuple[str, str]:
    body = json.dumps({"name": name, "arguments": args}, ensure_ascii=False)
    return f"<think>Проверю цель</think><tool_call>{body}</tool_call>", "stop"


class TavernModel:
    """Первый ход во двор можно продолжить после запроса другой партии"""

    def start(self) -> None:
        self.ready = asyncio.Event()

    def shutdown(self) -> None:
        pass

    async def async_generate(self, request: Request) -> tuple[str, str]:
        message = request.messages[1]["content"]
        if request.messages[-1]["role"] == "tool":
            if message == "Уберу лютню в рюкзак.":
                return "<tool_call>", "length"
            if (
                message == "Выйду во двор и осмотрю колодец."
                and len(request.messages) == 4
            ):
                await asyncio.wait_for(self.ready.wait(), timeout=6)
                return call("inspect", target_id=7)
            if message == "Выйду во двор и осмотрю колодец.":
                return (
                    "<think>Осмотр завершен</think>Во дворе каменный колодец.",
                    "stop",
                )
            if message == "Осмотрю колодец.":
                return "Из зала колодец не виден.", "stop"
            return "[]", "stop"
        if message == "Осмотрюсь.":
            self.ready.set()
            return call("inspect")
        if message == "Уберу лютню в рюкзак.":
            return call("transfer", item_id=4, destination_id=5)
        if message == "Достану лютню.":
            return call("transfer", item_id=4, destination_id=3)
        if message == "Открою ворота.":
            return "Ворота открыты.", "stop"
        if message == "Осмотрю колодец.":
            return call("inspect", target_id=7)
        return call("move", destination_id=2)


@pytest.fixture(autouse=True)
def database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'games.db'}")


@pytest.fixture
def model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        main, "create_model_server", lambda cfg: ModelServer(TavernModel(), parse_qwen)
    )


def login(client: TestClient, username: str = "testuser") -> dict[str, str]:
    data = {"username": username, "password": "testpassword"}
    response = client.post("/auth/token", json=data)
    assert response.status_code == 200
    return {"Authorization": "Bearer " + response.json()["access_token"]}


def create(client: TestClient) -> str:
    response = client.post("/sessions", json={})
    assert response.status_code == 201
    return "/sessions/" + str(response.json()["id"])


def send(client: TestClient, path: str, message: str) -> None:
    response = client.post(path + "/turns", json={"message": message})
    assert response.status_code == 202
    assert response.json()["stop"] == "running"


def finished(client: TestClient, path: str) -> dict[str, Any]:
    until = time.monotonic() + 8
    while time.monotonic() < until:
        game: dict[str, Any] = client.get(path).json()
        if game["pending"] is None:
            return game
        time.sleep(0.02)
    pytest.fail("Ход не завершился")


def test_private_games(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(main, "create_model_server", lambda cfg: None)
    monkeypatch.setattr(security, "getpass", lambda _: "testpassword")
    with TestClient(main.app) as client:
        security.add_user("lea")
        assert client.get("/sessions").status_code == 401
        admin = login(client)
        client.headers.update(admin)
        path = create(client)
        game = client.get(path).json()
        assert not game["run"]["events"] and not game["turns"]
        assert not game["inference_enabled"]
        assert (
            client.post(path + "/turns", json={"message": "Осмотрюсь."}).status_code
            == 503
        )
        assert client.post("/sessions", json={"owner": "lea"}).status_code == 422
        forged = {"message": "Выйду во двор.", "actor_id": 9}
        assert client.post(path + "/turns", json=forged).status_code == 422
        assert client.get(path + "/trace").json() == []

        client.headers.update(login(client, "lea"))
        assert client.get("/sessions").json() == []
        own = create(client)
        assert own != path
        assert client.get(path).status_code == 404
        assert client.get(path + "/trace").status_code == 404
        assert (
            client.post(path + "/turns", json={"message": "Осмотрюсь."}).status_code
            == 404
        )
        assert client.get("/history").status_code == 403
        assert client.delete("/history").status_code == 403
        client.headers.update(admin)
        assert client.get(own).status_code == 404
        assert len(client.get("/sessions").json()) == 1


@pytest.mark.usefixtures("model")
def test_live_progress_and_parallel_games() -> None:
    with TestClient(main.app) as client:
        client.headers.update(login(client))
        first, second = create(client), create(client)
        send(client, first, "Выйду во двор и осмотрю колодец.")
        until = time.monotonic() + 5
        while time.monotonic() < until:
            current = client.get(first + "/trace").json()[-1]
            if current["steps"]:
                break
            time.sleep(0.02)
        assert current["stop"] == "running" and len(current["steps"]) == 1
        assert not client.get(first).json()["run"]["events"]
        assert (
            client.post(first + "/turns", json={"message": "Подожду."}).status_code
            == 409
        )
        send(client, second, "Осмотрюсь.")
        a, b = finished(client, first), finished(client, second)
        assert a["turns"][0]["id"] == current["id"]
        assert client.get("/health").json()["llm_loaded"] is True
        assert a["turns"][0]["report"] == "Во дворе каменный колодец."
        assert b["turns"][0]["report"] == ""
        assert "steps" not in a["turns"][0]
        assert len(a["run"]["events"]) == 1 and not b["run"]["events"]
        assert [x["action"] for x in b["run"]["trace"]] == ["inspect"]
        steps = client.get(first + "/trace").json()[0]["steps"]
        assert "Колодец [7]" in steps[1]["request"]["messages"][0]["content"]
        assert steps[1]["request"]["messages"][-1]["role"] == "tool"
        assert "<think>" in steps[0]["reply"]["raw"]
        assert steps[1]["result"]["data"]["name"] == "Колодец"


@pytest.mark.usefixtures("model")
def test_resume_partial_turn() -> None:
    with TestClient(main.app) as client:
        client.headers.update(login(client))
        path = create(client)
        send(client, path, "Уберу лютню в рюкзак.")
        saved = finished(client, path)
        assert saved["turns"][0]["stop"] == "truncated"
        assert saved["turns"][0]["report"] == ""
        assert len(saved["run"]["events"][0]["changes"]) == 2

    with TestClient(main.app) as client:
        client.headers.update(login(client))
        assert client.get(path).json()["run"] == saved["run"]
        send(client, path, "Выйду во двор.")
        finished(client, path)
        send(client, path, "Достану лютню.")
        run = RunFile.model_validate(finished(client, path)["run"])
        session = run.restore()
        assert [a.id for a in session.trace] == [1, 2, 3]
        assert [e.id for e in session.log.events] == [1, 2, 3]
        assert session.game.state.placements[4].parent_id == 3
        assert session.game.state.location_of(4) == session.game.state.locations[2]
        assert session.game.state.ownership[4].owner_id == 3
        history = client.get(path + "/trace").json()
        assert len(history) == 3 and len(history[0]["steps"]) == 3
        last = client.get(path + "/trace", params={"turn_id": history[2]["id"]})
        assert last.json() == [history[2]]


@pytest.mark.usefixtures("model")
def test_text_and_rejection_are_not_events() -> None:
    with TestClient(main.app) as client:
        client.headers.update(login(client))
        path = create(client)
        send(client, path, "Открою ворота.")
        first = finished(client, path)
        assert first["turns"][0]["report"] == "Ворота открыты."
        assert not first["run"]["trace"]
        send(client, path, "Осмотрю колодец.")
        view = finished(client, path)
        assert not view["run"]["events"]
        assert view["run"]["trace"][0]["ok"] is False
        assert view["turns"][1]["report"] == "Из зала колодец не виден."
        trace = client.get(path + "/trace").json()
        assert "недоступна" in trace[1]["steps"][0]["result"]["reason"]


@pytest.mark.usefixtures("model")
def test_failed_save_discards_uncommitted_world(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unavailable(*args: object) -> None:
        raise RuntimeError("Нет подключения")

    with TestClient(main.app) as client:
        client.headers.update(login(client))
        path = create(client)
        with monkeypatch.context() as patch:
            patch.setattr(sessions, "_save", unavailable)
            send(client, path, "Выйду во двор.")
            game = finished(client, path)
            assert game["error"] and not game["turns"]
            assert not game["run"]["events"]
        send(client, path, "Выйду во двор.")
        saved = finished(client, path)
        assert not saved["error"]
        assert len(saved["run"]["events"]) == 1 and len(saved["run"]["trace"]) == 1
