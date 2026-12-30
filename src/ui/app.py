"""Игра через API и просмотр сохраненных партий"""

import argparse
import os
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import streamlit as st

from src.config import ROOT, load_config
from src.engine_v2 import EventLog, WorldState
from src.engine_v2.events import Event
from src.engine_v2.session import Attempt
from src.engine_v2.storage.run_file import RunFile
from src.engine_v2.world.actor_models import Ownership
from src.engine_v2.world.location_models import Placement, PlacementChange
from src.ui.live import GameAPI, render_chat, render_history, select_game
from src.ui.run_io import read_run

GRAPH_LIMIT = 32
ACTION_LABELS = {
    "inspect": "Осмотр",
    "move": "Переход",
    "transfer": "Перенос",
    "talk": "Реплика",
    "use": "Использование",
    "interact": "Взаимодействие",
}


def name(world: WorldState, entity_id: int) -> str:
    return " ".join(world.get_entity(entity_id).name.split())


def tree_rows(world: WorldState) -> list[tuple[int, int, str]]:
    children: dict[int, list[int]] = defaultdict(list)
    for child, link in sorted(world.placements.items()):
        children[link.parent_id].append(child)

    kinds = (
        {entity_id: "Локация" for entity_id in world.locations}
        | {entity_id: "Актор" for entity_id in world.actors}
        | {entity_id: "Предмет" for entity_id in world.items}
    )
    roots = sorted(kinds.keys() - world.placements.keys())
    stack = [(node, 0) for node in reversed(roots)]
    rows = []
    while stack:
        node, depth = stack.pop()
        rows.append((node, depth, f"{name(world, node)} · {kinds[node]} #{node}"))
        stack.extend((child, depth + 1) for child in reversed(children[node]))
    return rows


def placement_label(world: WorldState, link: Placement) -> str:
    parent = name(world, link.parent_id)
    return f"{parent} ({link.position})" if link.position else parent


def owner_label(world: WorldState, link: Ownership | None) -> str:
    if link is None:
        return "неизвестен"
    if link.owner_id is None:
        return "нет владельца"
    return name(world, link.owner_id)


def event_text(world: WorldState, event: Event, attempt: Attempt | None) -> str:
    changes = []
    for ch in event.changes:
        if isinstance(ch, PlacementChange):
            subject = name(world, ch.after.child_id)
            before = placement_label(world, ch.before)
            after = placement_label(world, ch.after)
        else:
            subject = f"{name(world, ch.after.item_id)} · владелец"
            before = owner_label(world, ch.before)
            after = owner_label(world, ch.after)
        changes.append(f"{subject}: {before} → {after}")
    action = ACTION_LABELS.get(event.kind, event.kind)
    heading = f"Событие #{event.id} · {action}"
    if attempt is None:
        return "\n".join([heading, *changes])

    actor = (
        name(world, attempt.actor_id)
        if attempt.actor_id in world.actors
        else f"#{attempt.actor_id}"
    )
    action = ACTION_LABELS.get(attempt.action, attempt.action)
    outcome = "Успех" if attempt.ok else "Отказ"
    if attempt.reason:
        outcome += f" · {attempt.reason}"
    if attempt.path and len(attempt.path) > 2:
        stops = [
            name(world, node) if node in world.locations else f"#{node}"
            for node in attempt.path
        ]
        changes.append("Путь: " + " → ".join(stops))
    args = getattr(attempt, "arguments", None)
    arguments = str(args) if args is not None else "не записаны"
    return "\n".join(
        [
            f"Попытка #{attempt.id} · {actor} · {action} · {outcome}"
            f" · событие #{event.id}",
            f"Аргументы: {arguments}",
            *changes,
        ]
    )


def reset_reader() -> None:
    st.session_state.pop("reader_step", None)
    st.session_state.pop("reader_node", None)
    st.session_state["graph_view_reset"] = (
        st.session_state.get("graph_view_reset", 0) + 1
    )


def change_step(amount: int) -> None:
    st.session_state["reader_step"] += amount


def render_timeline(log: EventLog) -> int:
    end = len(log.events)
    if not end:
        return 0
    st.session_state.setdefault("reader_step", 0)
    step = st.session_state["reader_step"]
    previous, slider, following = st.columns([1, 3, 1], vertical_alignment="bottom")
    previous.button(
        "← Назад",
        disabled=step == 0,
        on_click=change_step,
        args=(-1,),
        width="stretch",
    )
    with slider:
        chosen = st.slider("Событие · 0 — старт", 0, end, key="reader_step")
    following.button(
        "Вперёд →",
        disabled=step == end,
        on_click=change_step,
        args=(1,),
        width="stretch",
    )
    return chosen


def render_tree(
    rows: list[tuple[int, int, str]],
    labels: dict[int, str],
    selected: int,
    compact: bool,
) -> None:
    st.subheader("Вложенность")
    st.caption("Placement · узел → его родитель")
    with st.container(height=160 if compact else 260):
        lines = [
            f"{'▶' if node == selected else ' '} {'    ' * depth}"
            f"{'↳ ' if depth else ''}{label}"
            for node, depth, label in rows
        ]
        st.text("\n".join(lines))
    st.selectbox(
        "Узел", list(labels), format_func=labels.__getitem__, key="reader_node"
    )


def graph_selection(key: str, node_ids: list[int]) -> None:
    groups = st.session_state[key]["selection"]["selected"]
    for group in groups:
        indices = group["data_indices"]
        if group["data_type"] == "node" and len(indices) == 1:
            index = indices[0]
            if 0 <= index < len(node_ids):
                st.session_state["reader_node"] = node_ids[index]


def local_graph_positions(
    world: WorldState, initial: WorldState, events: Sequence[Event]
) -> tuple[dict[int, tuple[int, int]], int, int]:
    # Резервируем места только в зонах, где узел может появиться за партию
    children: dict[int | None, set[int]] = defaultdict(set)
    rows = tree_rows(initial)
    for node, _, _ in rows:
        if node not in initial.locations:
            parent = initial.placements.get(node)
            children[parent.parent_id if parent else None].add(node)
    for event in events:
        for change in event.changes:
            if not isinstance(change, PlacementChange):
                continue
            if change.after.child_id not in initial.locations:
                children[change.after.parent_id].add(change.after.child_id)

    positions: dict[int, tuple[int, int]] = {}
    slots: dict[tuple[int | None, int], int] = {}
    next_row = 0
    location_depths = [
        (node, depth) for node, depth, _ in rows if node in initial.locations
    ]
    for zone, depth in [*location_depths, (None, 0)]:
        members: set[int] = set()
        pending = list(children[zone])
        while pending:
            node = pending.pop()
            if node not in members:
                members.add(node)
                pending.extend(children[node])
        if zone is not None:
            positions[zone] = (depth * 167, (next_row + len(members) // 2) * 54)
        for node in sorted(members):
            slots[zone, node] = next_row * 54
            next_row += 1
        next_row += 1

    for node, _, _ in tree_rows(world):
        if node not in world.locations:
            placement = world.placements.get(node)
            x = positions[placement.parent_id][0] + 167 if placement else 0
            location = world.location_of(node)
            positions[node] = (x, slots[location.id if location else None, node])

    # Рамка учитывает всю возможную глубину вложений и остаётся общей для всех шагов
    depth = max((depth for _, depth in location_depths), default=0)
    columns = (
        depth
        + bool(initial.actors)
        + sum(i.is_container for i in initial.items.values())
        + 1
    )
    return positions, columns * 167, next_row


def world_graph_spec(
    world: WorldState, initial: WorldState, selected: int, events: Sequence[Event]
) -> tuple[dict[str, Any], list[int], int]:
    rows = tree_rows(initial)
    ordered = [node for node, _, _ in rows]
    if len(rows) > GRAPH_LIMIT:
        placement = initial.placements.get(selected)
        nearby = [placement.parent_id] if placement else []
        nearby.extend(child.id for child in initial.contents_of(selected))
        for route in initial.routes.values():
            if route.source_id == selected:
                nearby.append(route.target_id)
            if route.target_id == selected:
                nearby.append(route.source_id)
        focus = set(list(dict.fromkeys([selected, *nearby]))[:GRAPH_LIMIT])
        ordered = [node for node in ordered if node in focus]

    visible = set(ordered)
    children: dict[int, list[int]] = defaultdict(list)
    depths: dict[int, int] = {}
    for node in ordered:
        placement = initial.placements.get(node)
        if placement and placement.parent_id in visible:
            parent = placement.parent_id
            children[parent].append(node)
            depths[node] = depths[parent] + 1
        else:
            depths[node] = 0

    leaves = [node for node in ordered if node not in children]
    positions: dict[int, float] = {node: i * 66 for i, node in enumerate(leaves)}
    for node in reversed(ordered):
        if node in children:
            first, last = children[node][0], children[node][-1]
            positions[node] = (positions[first] + positions[last]) / 2

    coordinates: Mapping[int, tuple[int, float]] = {
        node: (depths[node] * 167, positions[node]) for node in ordered
    }
    max_x = max(depths.values()) * 167
    max_y = max(positions.values())
    layout_rows = len(leaves)
    if len(rows) <= GRAPH_LIMIT:
        coordinates, max_x, layout_rows = local_graph_positions(world, initial, events)
        max_y = max(0, layout_rows - 2) * 54

    node_ids = sorted(ordered)
    nodes = []
    for node in node_ids:
        if node in world.locations:
            shape, color = "roundRect", "#286B9A"
        elif node in world.actors:
            shape, color = "circle", "#A45427"
        else:
            shape, color = "diamond", "#367653"
        nodes.append(
            {
                "id": str(node),
                "name": name(world, node),
                "x": coordinates[node][0],
                "y": coordinates[node][1],
                "symbol": shape,
                "symbolSize": 25,
                "itemStyle": {
                    "color": color,
                    "borderColor": "#D8B234" if node == selected else color,
                    "borderWidth": 4 if node == selected else 1,
                },
                "label": {"fontWeight": "bold" if node == selected else "normal"},
            }
        )

    # Невидимые границы сохраняют поля и масштаб для одной строки или колонки
    for label, x, y in (
        ("min", -60, -42),
        ("max", max_x + 60, max_y + 32),
    ):
        nodes.append(
            {
                "id": f"bound_{label}",
                "x": x,
                "y": y,
                "symbol": "none",
                "symbolSize": 0,
                "label": {"show": False},
            }
        )

    links = [
        {
            "source": str(placement.child_id),
            "target": str(placement.parent_id),
            "label": {"formatter": "Placement"},
        }
        for placement in world.placements.values()
        if placement.child_id in visible and placement.parent_id in visible
    ]
    for route in sorted(world.routes.values(), key=lambda route: route.id):
        if route.source_id in visible and route.target_id in visible:
            links.append(
                {
                    "source": str(route.source_id),
                    "target": str(route.target_id),
                    "label": {"formatter": "Route"},
                    "lineStyle": {
                        "color": "#BD7850",
                        "type": "dashed",
                        "curveness": 0.36,
                    },
                }
            )

    spec = {
        "animation": False,
        "tooltip": {"show": False},
        "series": [
            {
                "type": "graph",
                "layout": "none",
                "data": nodes,
                "links": links,
                "roam": True,
                "selectedMode": "single",
                "edgeSymbol": ["none", "arrow"],
                "edgeSymbolSize": 9,
                "lineStyle": {"color": "#72828F", "width": 1.5, "opacity": 1},
                "label": {
                    "show": True,
                    "position": "top",
                    "fontSize": 14,
                    "width": 140,
                    "overflow": "truncate",
                },
                "edgeLabel": {"show": True, "fontSize": 11},
                "left": 8,
                "right": 8,
                "top": 6,
                "bottom": 6,
            }
        ],
    }
    return spec, node_ids, layout_rows


def render_world_graph(
    world: WorldState,
    initial: WorldState,
    events: Sequence[Event],
    selected: int,
    compact: bool,
    source: str,
) -> None:
    heading, controls = st.columns([3, 1], vertical_alignment="center")
    heading.subheader("Граф мира")
    reset_count = st.session_state.setdefault("graph_view_reset", 0)
    if controls.button("Сброс вида"):
        reset_count += 1
        st.session_state["graph_view_reset"] = reset_count
    st.caption("▭ Локация · ○ Актор · ◇ Предмет")
    spec, node_ids, layout_rows = world_graph_spec(world, initial, selected, events)
    total = len(world.locations) + len(world.actors) + len(world.items)
    key = f"world_graph_{source}_{reset_count}"
    if len(node_ids) != total:
        key += f"_{selected}"
        st.caption(f"Окрестность выбранного узла · {len(node_ids)} из {total} узлов")
    st.echarts_chart(
        spec,
        key=key,
        height=min(590, max(215 if compact else 235, 58 + 36 * layout_rows)),
        renderer="svg",
        alt="Граф мира со связями размещения и маршрутами",
        on_select=lambda: graph_selection(key, node_ids),
    )


def render_details(world: WorldState, selected: int, label: str) -> None:
    st.subheader("Выбранный узел")
    st.text(label)
    placement = world.placements.get(selected)
    if placement is not None:
        st.text(f"Внутри: {placement_label(world, placement)}")
    contents = sorted(world.contents_of(selected), key=lambda entity: entity.id)
    if contents:
        st.text(
            "Содержимое: " + ", ".join(name(world, entity.id) for entity in contents)
        )
    entity = world.get_entity(selected)
    actor = world.actors.get(selected)
    if actor is not None:
        stats = [
            f"{label} {actor.stats[key].value:g}"
            for key, label in (
                ("hp", "HP"),
                ("mana", "Мана"),
                ("stamina", "Выносливость"),
            )
            if key in actor.stats
        ]
        if stats:
            st.text(" · ".join(stats))
    else:
        description = getattr(entity, "description", "")
        if description:
            st.text(description)
    item = world.items.get(selected)
    if item is not None:
        owner = owner_label(world, world.ownership.get(selected))
        holder = world.holder_of(selected)
        carrier = name(world, holder.id) if holder else "никто"
        st.text(f"Владелец: {owner} · Несет: {carrier}")
        facts = []
        if not item.portable:
            facts.append("Непереносимый")
        if item.is_container:
            facts.append("Контейнер")
        if item.weight:
            facts.append(f"Масса {item.weight:g}")
        if item.volume:
            facts.append(f"Объём {item.volume:g}")
        if facts:
            st.text(" · ".join(facts))

    routes = [
        route
        for route in sorted(world.routes.values(), key=lambda route: route.id)
        if selected in (route.source_id, route.target_id)
    ]
    for route in routes:
        source = name(world, route.source_id)
        target = name(world, route.target_id)
        distance = f" · {route.distance:g}" if route.distance is not None else ""
        st.text(f"Маршрут: {source} → {target}{distance}")
    with st.expander("Сырые данные"):
        st.json(
            {
                "entity": entity.model_dump(mode="json"),
                "placements": [
                    link.model_dump(mode="json")
                    for link in world.placements.values()
                    if selected in (link.child_id, link.parent_id)
                ],
                "routes": [route.model_dump(mode="json") for route in routes],
            }
        )


def render_graph(
    log: EventLog,
    attempts: Sequence[Attempt] | None,
    compact: bool,
    source: str,
) -> None:
    step = render_timeline(log)
    initial = log.replay(0)
    world = log.replay(step) if step else initial
    with st.container(height=128):
        if step:
            event = log.events[step - 1]
            attempt = next((a for a in attempts or () if a.event_id == event.id), None)
            st.text(event_text(world, event, attempt))
        else:
            st.text("Стартовое состояние")

    rows = tree_rows(world)
    labels = {node: label for node, _, label in rows}
    if not labels:
        st.info("В этом снимке нет узлов")
        return
    selected = st.session_state.get("reader_node")
    if selected not in labels:
        selected = next(iter(world.actors), next(iter(labels)))
        st.session_state["reader_node"] = selected

    left, right = (st.container(), st.container()) if compact else st.columns([4, 1.4])
    with left:
        render_world_graph(world, initial, log.events, selected, compact, source)
        with st.expander("Дерево вложенности"):
            render_tree(rows, labels, selected, compact)
    with right:
        render_details(world, selected, labels[selected])

    st.subheader("Попытки · trace")
    if attempts is None:
        st.caption("В файле нет trace")
    elif not attempts:
        st.caption("Попыток пока нет")
    else:
        show_failed = st.checkbox("Показывать неудачные", value=True, key="show_failed")
        st.dataframe(
            [
                {
                    "attempt_id": attempt.id,
                    "Актор": (
                        name(world, attempt.actor_id)
                        if attempt.actor_id in world.actors
                        else f"#{attempt.actor_id}"
                    ),
                    "Действие": ACTION_LABELS.get(attempt.action, attempt.action),
                    "Исход": "Успех" if attempt.ok else "Отказ",
                    "Причина": attempt.reason or "—",
                    "event_id": (
                        str(attempt.event_id) if attempt.event_id is not None else "—"
                    ),
                }
                for attempt in attempts
                if show_failed or attempt.ok
            ],
            height=210,
            hide_index=True,
        )


def offline(settings: dict[str, Any], run_file: Path | None) -> None:
    try:
        directory = (
            settings.get("trajectories_dir") if isinstance(settings, dict) else None
        )
        if not isinstance(directory, str) or not directory:
            raise ValueError("Укажите trajectories_dir в конфиге UI")
        paths = sorted(
            path for path in (ROOT / directory).glob("*.json") if path.is_file()
        )
    except (OSError, ValueError) as error:
        st.error("Не удалось прочитать конфиг или каталог траекторий")
        st.text(str(error))
        return

    start_file = ROOT / run_file if run_file is not None else None
    if start_file is not None and start_file not in paths:
        paths = sorted([*paths, start_file], key=lambda path: (path.name, path))
    options: list[Path | str] = [*paths, "Файл JSON"]
    choice = st.selectbox(
        "Траектория",
        options,
        index=paths.index(start_file) if start_file is not None else 0,
        format_func=lambda option: option.name if isinstance(option, Path) else option,
        key="trajectory",
        width=320,
    )
    uploaded = (
        st.file_uploader("Снимок или прохождение", type="json")
        if choice == "Файл JSON"
        else None
    )
    compact = st.sidebar.checkbox("Компактный режим")

    try:
        if uploaded is not None:
            source = ("upload", uploaded.name)
            data = uploaded.getvalue()
        elif isinstance(choice, Path):
            source = ("file", str(choice))
            data = choice.read_bytes()
        else:
            st.session_state.pop("trajectory_run", None)
            st.info("Загрузите JSON-снимок или прохождение")
            return

        cached = st.session_state.get("trajectory_run")
        if cached is None or cached[:2] != (source, data):
            cached = (source, data, read_run(data))
            st.session_state["trajectory_run"] = cached
            reset_reader()
        _, log, attempts = cached[2]
    except (OSError, ValueError) as error:
        if st.session_state.pop("trajectory_run", None) is not None:
            reset_reader()
        st.error("Не удалось прочитать файл")
        st.text(str(error))
        return

    render_graph(log, attempts, compact, source[0])


def main(config: Path, run_file: Path | None, local: bool = False) -> None:
    st.set_page_config(
        page_title="Живая книга", layout="wide", initial_sidebar_state="collapsed"
    )
    st.title("Живая книга")
    settings = load_config(ROOT / config)
    if local or run_file is not None:
        offline(settings, run_file)
        return

    api = GameAPI(
        os.getenv("API_URL") or settings["api_url"],
        st.session_state.get("token", ""),
        settings["timeout"],
    )
    game = select_game(api, settings.get("world_names", {}))
    session = RunFile.model_validate(game["run"]).restore()
    end = len(session.log.events)
    if st.session_state.get("reader_source") != game["id"]:
        reset_reader()
        st.session_state.reader_source = game["id"]
        st.session_state.reader_step = end
    elif st.session_state.get("reader_step") == st.session_state.get("reader_end"):
        st.session_state.reader_step = end
    st.session_state.reader_end = end

    chat, graph, history = st.tabs(
        ["Игра", "Состояние мира - дебаг", "История LLM"], key="view", on_change="rerun"
    )
    with chat:
        render_chat(api, game, session.game.state)
    with graph:
        compact = st.sidebar.checkbox("Компактный режим")
        render_graph(session.log, session.trace, compact, game["id"])
    with history:
        render_history(api, game)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/ui.yaml"))
    parser.add_argument("--run-file", type=Path)
    parser.add_argument("--offline", action="store_true")
    options = parser.parse_args()
    main(options.config, options.run_file, options.offline)
