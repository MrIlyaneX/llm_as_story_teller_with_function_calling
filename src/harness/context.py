"""Наблюдения действующего лица в запросе и ответах инструментов"""

import json

from src.engine_v2 import ActionResult, Game, WorldState
from src.engine_v2.game import Inspection
from src.engine_v2.world.actor_models import Item
from src.engine_v2.world.world_state import WorldError


def _label(state: WorldState, key: int) -> str:
    position = state.placements[key].position
    name = f"{state.get_entity(key).name} [{key}]"
    return f"{name} ({position})" if position else name


def _visible(
    state: WorldState, actor_id: int, room: Inspection
) -> dict[str, dict[int, str]]:
    groups: dict[str, dict[int, str]] = {}
    for key, name in room.contents.items():
        if key == actor_id:
            continue
        if key in state.actors:
            group = "Персонажи"
        else:
            group = "Контейнеры" if state.get_item(key).is_container else "Предметы"
        groups.setdefault(group, {})[key] = name
    return groups


def _inventory(state: WorldState, actor_id: int) -> list[str]:
    """При себе видны вещи и доступные вложенные контейнеры"""
    items = []
    pending = [actor_id]
    while pending:
        parent = pending.pop()
        for item in state.contents_of(parent):
            if not isinstance(item, Item):
                continue
            container = item.is_container and state.allows_access(actor_id, item.id)
            if parent != actor_id and not container:
                continue
            name = _label(state, item.id)
            if container:
                pending.append(item.id)
                name = f"контейнер {name}"
            if parent != actor_id:
                name += f" (внутри: {state.get_item(parent).name} [{parent}])"
            items.append(name)
    return items


def build_actor_context(game: Game, actor_id: int) -> str:
    view = game.inspect(actor_id)
    room = view.data
    if not isinstance(room, Inspection):
        raise WorldError(view.reason or "Нет текущей локации")

    state = game.state
    actor = state.get_actor(actor_id)
    lines = [
        f"Действующее лицо: {actor.name} [{actor_id}]",
        f"Локация: {room.name} [{room.id}]",
    ]
    position = state.placements[actor_id].position
    if position:
        lines.append(f"Положение персонажа: {position}")
    if room.description:
        lines.append(f"Описание локации: {room.description}")
    groups = {
        kind: [_label(state, key) for key in entries]
        for kind, entries in _visible(state, actor_id, room).items()
    }
    groups["При себе"] = _inventory(state, actor_id)
    groups["Выходы"] = [f"{name} [{key}]" for key, name in room.exits.items()]
    for group, entries in groups.items():
        if entries:
            lines.append(f"{group}: {', '.join(entries)}")
    return "\n".join(lines)


def tool_feedback(state: WorldState, actor_id: int, result: ActionResult) -> str:
    """Отделить наблюдателя от видимых объектов, сохранив исходный результат"""
    view = result.data
    if not isinstance(view, Inspection):
        return result.model_dump_json(exclude={"changes"}, exclude_none=True)

    data = view.model_dump(exclude={"contents", "exits"}, exclude_none=True)
    data["observer"] = state.get_actor(actor_id).name
    if view.id in state.locations:
        data["type"] = "локация"
        data["visible_in_location"] = _visible(state, actor_id, view)
        data["exits"] = view.exits
    elif view.id in state.actors:
        data["type"] = "персонаж"
        if view.id == actor_id:
            data["contents"] = view.contents
    else:
        item = state.get_item(view.id)
        data["type"] = "контейнер" if item.is_container else "предмет"
        if item.is_container and state.allows_access(actor_id, item.id):
            data["contents"] = view.contents
    return json.dumps(
        {"ok": result.ok, "data": data}, ensure_ascii=False, separators=(",", ":")
    )
