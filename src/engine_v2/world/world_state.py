"""Текущее состояние мира и физическое размещение его обитателей и вещей"""

from collections.abc import Iterator
from typing import Self

from pydantic import BaseModel, Field, model_validator

from .actor_models import Actor, Item
from .location_models import Location, Placement, Route

Entity = Location | Actor | Item


class WorldError(ValueError):
    """Ожидаемый отказ при поиске сущности или попытке её разместить"""


class WorldState(BaseModel):
    locations: dict[int, Location] = Field(default_factory=dict)
    actors: dict[int, Actor] = Field(default_factory=dict)
    items: dict[int, Item] = Field(default_factory=dict)
    placements: dict[int, Placement] = Field(default_factory=dict)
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

    def can_reach(self, actor_id: int, target_id: int) -> bool:
        """В одной локации доступны и вложенные вещи. Преград пока нет"""
        actor = self.get_actor(actor_id)
        here = self.location_of(actor.id)
        return here is not None and self.location_of(target_id) is here

    def check_placement(self, link: Placement) -> None:
        child = self.get_entity(link.child_id)
        parent = self.get_entity(link.parent_id)
        if not isinstance(child, Item) and not isinstance(parent, Location):
            raise WorldError("Персонаж или локация могут находиться только в локации")
        if isinstance(parent, Item) and not parent.is_container:
            raise WorldError(f"{parent.name} не служит контейнером")

        if any(node.id == child.id for node in self._ancestors(parent.id)):
            raise WorldError("Циклическое размещение")

    def place(
        self, child_id: int, parent_id: int, position: str | None = None
    ) -> Placement:
        """Задать прямую связь при сборке мира или после проверки действия"""
        link = Placement(child_id=child_id, parent_id=parent_id, position=position)
        self.check_placement(link)
        self.placements[child_id] = link
        return link
