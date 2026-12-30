"""Текущее состояние мира и физическое размещение его обитателей и вещей"""

from collections import defaultdict, deque
from collections.abc import Iterator
from typing import Self

from pydantic import BaseModel, Field, model_validator

from .actor_models import Actor, Item, Ownership, OwnershipChange
from .location_models import Location, Placement, PlacementChange, Route

Entity = Location | Actor | Item
WorldChange = PlacementChange | OwnershipChange


class WorldError(ValueError):
    """Ожидаемый отказ при поиске сущности или изменении связей"""


class WorldState(BaseModel):
    locations: dict[int, Location] = Field(default_factory=dict)
    actors: dict[int, Actor] = Field(default_factory=dict)
    items: dict[int, Item] = Field(default_factory=dict)
    placements: dict[int, Placement] = Field(default_factory=dict)
    ownership: dict[int, Ownership] = Field(default_factory=dict)
    routes: dict[int, Route] = Field(default_factory=dict)

    @model_validator(mode="after")
    def check_links(self) -> Self:
        ids: set[int] = set()
        for group in (self.locations, self.actors, self.items):
            for key, entity in group.items():
                if key != entity.id or key in ids:
                    raise ValueError(f"Несовпадающий или повторный ID сущности {key}")
                ids.add(key)

        for key, route in self.routes.items():
            if key != route.id:
                raise ValueError(f"Неверный ключ маршрута {key}")
            self.get_location(route.source_id)
            self.get_location(route.target_id)

        for key, placement in self.placements.items():
            if key != placement.child_id:
                raise ValueError(f"Неверный ключ размещения {key}")
            self.check_placement(placement)

        for key, link in self.ownership.items():
            if key != link.item_id:
                raise ValueError(f"Неверный ключ владения {key}")
            self.check_ownership(link)
        return self

    def get_location(self, location_id: int) -> Location:
        if location_id not in self.locations:
            raise WorldError(f"Нет локации {location_id}")
        return self.locations[location_id]

    def get_actor(self, actor_id: int) -> Actor:
        if actor_id not in self.actors:
            raise WorldError(f"Нет персонажа {actor_id}")
        return self.actors[actor_id]

    def get_item(self, item_id: int) -> Item:
        if item_id not in self.items:
            raise WorldError(f"Нет предмета {item_id}")
        return self.items[item_id]

    def get_entity(self, entity_id: int) -> Entity:
        for group in (self.locations, self.actors, self.items):
            if entity_id in group:
                return group[entity_id]
        raise WorldError(f"Нет сущности {entity_id}")

    def _ancestors(self, entity_id: int) -> Iterator[Entity]:
        """От самой сущности вверх по цепочке размещений"""
        seen: set[int] = set()
        while entity_id not in seen:
            seen.add(entity_id)
            yield self.get_entity(entity_id)
            link = self.placements.get(entity_id)
            if link is None:
                return
            entity_id = link.parent_id
        raise ValueError("Циклическое размещение")

    def location_of(self, entity_id: int) -> Location | None:
        """Ближайшая локация. Для самой локации поиск заканчивается сразу"""
        for entity in self._ancestors(entity_id):
            if isinstance(entity, Location):
                return entity
        return None

    def holder_of(self, item_id: int) -> Actor | None:
        """Кто несет вещь, в том числе через вложенные контейнеры"""
        item = self.get_item(item_id)
        for entity in self._ancestors(item.id):
            if isinstance(entity, Actor):
                return entity
        return None

    def contents_of(self, entity_id: int) -> list[Entity]:
        """Только непосредственное содержимое, без обхода вложенных предметов"""
        self.get_entity(entity_id)
        return [
            self.get_entity(p.child_id)
            for p in self.placements.values()
            if p.parent_id == entity_id
        ]

    def routes_from(self, location_id: int) -> list[Route]:
        self.get_location(location_id)
        return [r for r in self.routes.values() if r.source_id == location_id]

    def path_between(self, source_id: int, target_id: int) -> tuple[int, ...]:
        """Минимум переходов по направлению Route, при равенстве по ID локаций"""
        self.get_location(source_id)
        self.get_location(target_id)
        neighbors: dict[int, list[int]] = defaultdict(list)
        for route in self.routes.values():
            neighbors[route.source_id].append(route.target_id)

        queue = deque([source_id])
        previous = {source_id: source_id}
        while queue:
            current = queue.popleft()
            if current == target_id:
                path = [current]
                while path[-1] != source_id:
                    path.append(previous[path[-1]])
                return tuple(reversed(path))

            for neighbor in sorted(neighbors[current]):
                if neighbor not in previous and neighbor in self.locations:
                    previous[neighbor] = current
                    queue.append(neighbor)
        raise WorldError("Нет пути до указанной локации")

    def allows_access(self, actor_id: int, entity_id: int) -> bool:
        """Право на сам объект без учета пути к нему"""
        if entity_id == actor_id or entity_id in self.locations:
            return True
        link = self.ownership.get(entity_id)
        return link is not None and link.owner_id in (None, actor_id)

    def can_reach(self, actor_id: int, target_id: int) -> bool:
        """Проверяем путь до цели, включая все внешние контейнеры"""
        here = self.location_of(self.get_actor(actor_id).id)
        for node in self._ancestors(target_id):
            if isinstance(node, Location):
                return node is here
            if node.id != target_id and not self.allows_access(actor_id, node.id):
                return False
        return False

    def check_ownership(self, link: Ownership) -> None:
        self.get_item(link.item_id)
        if link.owner_id is not None:
            self.get_actor(link.owner_id)

    def check_placement(self, link: Placement) -> None:
        child = self.get_entity(link.child_id)
        parent = self.get_entity(link.parent_id)
        if not isinstance(child, Item) and not isinstance(parent, Location):
            raise WorldError("Персонаж или локация могут находиться только в локации")
        if isinstance(parent, Item) and not parent.is_container:
            raise WorldError(f"{parent.name} не служит контейнером")

        if any(node.id == child.id for node in self._ancestors(parent.id)):
            raise WorldError("Циклическое размещение")

    def apply_changes(
        self, changes: tuple[WorldChange, ...], *, reverse: bool = False
    ) -> None:
        """Проверить все изменения вместе до записи первого из них"""
        placements: dict[int, Placement] = {}
        ownership: dict[int, Ownership] = {}
        for change in changes:
            if isinstance(change, PlacementChange):
                old, new = change.before, change.after
                if reverse:
                    old, new = new, old
                key = old.child_id
                if key != new.child_id or key in placements:
                    raise WorldError(f"Некорректная смена размещения {key}")
                if self.placements.get(key) != old:
                    raise WorldError(f"Изменилось размещение {key}")
                placements[key] = new
            else:
                previous, current = change.before, change.after
                if reverse:
                    previous, current = current, previous
                key = previous.item_id
                if key != current.item_id or key in ownership:
                    raise WorldError(f"Некорректная смена владельца {key}")
                if self.ownership.get(key) != previous:
                    raise WorldError(f"Изменился владелец предмета {key}")
                self.check_ownership(current)
                ownership[key] = current

        # Несколько перемещений могут образовать цикл только в совокупности
        candidate = self.model_copy(update={"placements": self.placements | placements})
        for link in placements.values():
            candidate.check_placement(link)
        self.placements.update(placements)
        self.ownership.update(ownership)

    def place(
        self, child_id: int, parent_id: int, position: str | None = None
    ) -> Placement:
        """Задать прямую связь при сборке мира или после проверки действия"""
        link = Placement(child_id=child_id, parent_id=parent_id, position=position)
        self.check_placement(link)
        self.placements[child_id] = link
        return link
