"""Видимая часть мира для выбора следующего действия"""

from src.engine_v2 import Game
from src.engine_v2.game import Inspection
from src.engine_v2.world.world_state import WorldError


def build_actor_context(game: Game, actor_id: int) -> str:
    """Только текущее помещение, выходы и вещи при себе"""
    actor = game.state.get_actor(actor_id)
    view = game.inspect(actor_id)
    room = view.data
    if not isinstance(room, Inspection):
        raise WorldError(view.reason or "Нет текущей локации")

    lines = [f"Действует: {actor.name} {actor.id}", f"Сейчас: {room.name} {room.id}"]
    groups: dict[str, dict[int, str]] = {
        "Выходы": room.exits,
        "Персонажи": {},
        "Предметы": {},
        "Контейнеры": {},
        "При себе": {obj.id: obj.name for obj in game.state.contents_of(actor_id)},
    }
    for key, name in room.contents.items():
        if key == actor_id:
            continue
        if key in game.state.actors:
            group = "Персонажи"
        else:
            group = (
                "Контейнеры" if game.state.get_item(key).is_container else "Предметы"
            )
        groups[group][key] = name
    for group, entries in groups.items():
        if entries:
            values = ", ".join(f"{label} {key}" for key, label in entries.items())
            lines.append(f"{group}: {values}")
    return "\n".join(lines)
