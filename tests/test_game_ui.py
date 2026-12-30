"""Клиент Streamlit обращается к настоящему HTTP API на локальном порту"""

import socket
import sys
import time
from concurrent.futures import Future
from pathlib import Path
from threading import Thread
from unittest.mock import Mock

import pytest
import uvicorn

from src.api import main
from src.config import ROOT
from src.harness.parsers import Reply, parse_qwen, parse_reply
from src.harness.server import ModelServer

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest


def test_play_and_rewind(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    move: Future[Reply] = Future()
    finish: Future[Reply] = Future()
    move.set_result(
        parse_reply(
            "<think>Выход во двор</think><tool_call>"
            """{"name":"move","arguments":{"destination_id":2}}</tool_call>""",
            parse_qwen,
        )
    )
    model = Mock(spec=ModelServer)
    model.submit.side_effect = [move, finish]
    monkeypatch.setattr(main, "create_model_server", lambda cfg: model)
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'ui.db'}")
    monkeypatch.setattr(sys, "argv", ["app.py"])
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        monkeypatch.setenv("API_URL", f"http://127.0.0.1:{port}")
        server = uvicorn.Server(uvicorn.Config(main.app, log_level="error", ws="none"))
        thread = Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            until = time.monotonic() + 5
            while not server.started and time.monotonic() < until:
                time.sleep(0.01)
            assert server.started

            ui = AppTest.from_file(
                str(ROOT / "src/ui/app.py"), default_timeout=25
            ).run()
            ui.text_input[0].set_value("testuser")
            ui.text_input[1].set_value("testpassword")
            ui.button[0].click().run()
            next(b for b in ui.button if b.label == "Новая партия").click().run()
            assert not ui.exception
            assert [tab.label for tab in ui.tabs] == [
                "Игра",
                "Состояние мира - дебаг",
                "История LLM",
            ]
            ui.chat_input[0].set_value("Выйду во двор.").run()
            ui.run()
            assert ui.chat_input[0].disabled
            assert any(t.value == "Выход во двор" for t in ui.tabs[2].text)
            assert any(e.label == "Ответ движка" for e in ui.tabs[2].expander)
            finish.set_result(
                parse_reply(
                    "<think>Переход завершен</think>Вы вышли во двор.", parse_qwen
                )
            )
            until = time.monotonic() + 3
            while ui.chat_input[0].disabled and time.monotonic() < until:
                ui.run()
            assert not ui.exception
            assert not ui.chat_input[0].disabled
            assert len(ui.chat_message) == 2
            assert ui.chat_message[1].text[0].value == "Вы вышли во двор."
            assert any("Зал (у окна) → Двор" in t.value for t in ui.tabs[1].text)
            assert not ui.tabs[0].code
            assert ui.slider[0].value == 1
            ui.slider[0].set_value(0).run()
            assert ui.slider[0].value == 0
            assert "Ринн · Двор" in ui.tabs[0].caption[0].value
            first = ui.selectbox(key="game_id").value
            next(b for b in ui.button if b.label == "Новая партия").click().run()
            assert ui.selectbox(key="game_id").options == [
                "Таверна №2 · Без ходов",
                "Таверна №1 · Выйду во двор.",
            ]
            assert not ui.chat_message
            ui.selectbox(key="game_id").set_value(first).run()
            assert ui.chat_message[1].text[0].value == "Вы вышли во двор."
            assert model.submit.call_count == 2
            next(b for b in ui.button if b.label == "Выйти").click().run()
            assert not ui.chat_message and not ui.tabs
        finally:
            finish.cancel()
            server.should_exit = True
            thread.join(timeout=5)
