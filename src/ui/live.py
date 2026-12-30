"""Вход, выбор партии и история ходов через FastAPI"""

import json
from dataclasses import dataclass
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import streamlit as st

from src.engine_v2 import WorldState


@dataclass
class GameAPI:
    url: str
    token: str
    timeout: float

    def request(self, path: str, body: dict[str, str] | None = None) -> Any:
        data = json.dumps(body).encode() if body is not None else None
        req = Request(self.url.rstrip("/") + path, data=data)
        if data is not None:
            req.add_header("Content-Type", "application/json")
        if self.token:
            req.add_header("Authorization", f"Bearer {self.token}")
        try:
            with urlopen(req, timeout=self.timeout) as response:
                return json.load(response)
        except HTTPError as error:
            if error.code == 401 and self.token:
                st.session_state.clear()
                st.rerun()
            message = {
                401: "Проверьте логин и пароль.",
                404: "Партия не найдена.",
                409: "Предыдущий ход еще выполняется.",
                503: "Сервис временно недоступен. Проверьте состояние партии.",
            }.get(error.code, f"Ошибка API ({error.code}).")
            st.error(message)
        except (URLError, TimeoutError, ValueError):
            st.error("Нет ответа API. Обновите партию перед повторной отправкой.")
        st.stop()


def select_game(api: GameAPI, world_names: dict[str, str]) -> dict[str, Any]:
    if not api.token:
        with st.form("login", clear_on_submit=True, width=420):
            username = st.text_input("Логин")
            password = st.text_input("Пароль", type="password")
            if st.form_submit_button("Войти", type="primary"):
                token = api.request(
                    "/auth/token", {"username": username, "password": password}
                )
                st.session_state.token = token["access_token"]
                st.session_state.username = username
                st.rerun()
        st.stop()

    games = api.request("/sessions")
    labels = {}
    for index, row in enumerate(games):
        world = world_names.get(row["world"], row["world"])
        first = " ".join((row["first_message"] or "Без ходов").split())
        if len(first) > 48:
            first = first[:47].rstrip() + "…"
        labels[row["id"]] = f"{world} №{len(games) - index} · {first}"
    picker, create, refresh, logout = st.columns([4, 2, 1.5, 1.3])
    if create.button("Новая партия", type="primary", width="stretch"):
        created = api.request("/sessions", {})
        st.session_state.game_id = created["id"]
        st.rerun()
    refresh.button("Обновить", width="stretch")
    logout.button(
        "Выйти",
        help=st.session_state.username,
        on_click=st.session_state.clear,
        width="stretch",
    )
    if not labels:
        st.info("Создайте первую партию.")
        st.stop()
    selected = picker.selectbox(
        "Партия",
        list(labels),
        format_func=labels.__getitem__,
        key="game_id",
        label_visibility="collapsed",
    )
    game: dict[str, Any] = api.request(f"/sessions/{selected}")
    return game


def render_chat(api: GameAPI, game: dict[str, Any], world: WorldState) -> None:
    actor = world.get_actor(game["actor_id"])
    room = world.location_of(actor.id)
    if room is not None:
        nearby = [obj.name for obj in world.contents_of(room.id) if obj.id != actor.id]
        exits = [
            world.get_location(r.target_id).name for r in world.routes_from(room.id)
        ]
        carried = [obj.name for obj in world.contents_of(actor.id)]
        st.caption(
            " · ".join(
                [
                    actor.name,
                    room.name,
                    room.description,
                    "Рядом: " + (", ".join(nearby) or "никого"),
                    "При себе: " + (", ".join(carried) or "ничего"),
                    "Выходы: " + (", ".join(exits) or "нет"),
                ]
            )
        )
    if not game["inference_enabled"]:
        st.info("Генерация отключена. Доступны просмотр партии и история.")
    if game["error"]:
        st.error(game["error"])
    pending = game["pending"]
    with st.container(height=420, autoscroll=True):
        for turn in game["turns"]:
            with st.chat_message("user"):
                st.text(turn["message"])
            with st.chat_message("assistant"):
                if turn["report"]:
                    st.text(turn["report"])
                else:
                    st.caption("Ход завершился без текстового ответа модели.")
        if pending:
            with st.chat_message("user"):
                st.text(pending["message"])
            st.caption("Ход выполняется. Шаги доступны на вкладке История LLM.")
        elif not game["turns"]:
            st.caption("Что хотите сделать?")
    message = st.chat_input(
        "Ваше действие",
        max_chars=4000,
        disabled=bool(pending) or not game["inference_enabled"],
    )
    if isinstance(message, str) and message.strip():
        game_id = game["id"]
        api.request(f"/sessions/{game_id}/turns", {"message": message})
        st.rerun()


def _render_step(index: int, step: dict[str, Any]) -> None:
    reply, result = step["reply"], step["result"]
    calls = reply["tool_calls"]
    status = calls[0]["name"] if calls else reply["status"]
    if result is not None:
        status += " · " + ("выполнено" if result["ok"] else "отказ")
    st.text(f"Шаг {index} · {status}")
    if reply["error"]:
        st.text(reply["error"])
    if calls:
        st.code(
            json.dumps(calls[0]["arguments"], ensure_ascii=False),
            language="json",
            wrap_lines=True,
        )
    if result is not None:
        with st.expander("Ответ движка"):
            st.json(result)
    with st.expander("Запрос к модели"):
        st.json(step["request"])
    raw = reply["raw"]
    prefix, end, _ = raw.partition("</think>")
    thinking = prefix.rpartition("<think>")[2] if end else raw.partition("<think>")[2]
    if thinking.strip():
        with st.expander("Рассуждение модели"):
            st.text(thinking)
    with st.expander("Ответ модели"):
        st.code(raw, language=None, wrap_lines=True)
        st.json({k: v for k, v in reply.items() if k != "raw"})


def _render_turn(number: int, turn: dict[str, Any]) -> None:
    stop = turn["stop"]
    st.subheader(f"Ход {number} · {stop}")
    st.text(turn["message"])
    for index, step in enumerate(turn["steps"], 1):
        _render_step(index, step)
    if stop == "running":
        st.caption("Ход еще не сохранен")


@st.fragment(run_every=1)
def _progress(api: GameAPI, path: str, turn_id: str, number: int) -> None:
    current = api.request(f"{path}?turn_id={turn_id}")
    if not current or current[0]["stop"] != "running":
        st.rerun()
    _render_turn(number, current[0])


def render_history(api: GameAPI, game: dict[str, Any]) -> None:
    path = "/sessions/" + game["id"] + "/trace"
    pending = game["pending"]
    with st.container(height=540, autoscroll=True):
        if game["turns"]:
            for number, turn in enumerate(api.request(path), 1):
                if turn["stop"] != "running":
                    _render_turn(number, turn)
        elif not pending:
            st.caption("Запросов пока нет")
        if pending:
            _progress(api, path, pending["id"], len(game["turns"]) + 1)
