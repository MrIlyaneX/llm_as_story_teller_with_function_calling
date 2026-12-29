"""Осмотр, переходы и перенос вещей в текущем мире"""

from pydantic import BaseModel

from .world.actor_models import Actor
from .world.location_models import Location, PlacementChange
from .world.world_state import WorldError, WorldState


class Inspection(BaseModel):
    id: int
    name: str
    description: str
    position: str | None
    contents: dict[int, str]
    exits: dict[int, str]


class ActionResult(BaseModel, frozen=True):
    ok: bool
    reason: str | None = None
    data: Inspection | None = None
    changes: tuple[PlacementChange, ...] = ()


class Game:
    def __init__(self, initial: WorldState) -> None:
        self.state = WorldState.model_validate(initial).model_copy(deep=True)

    def _where(self, actor_id: int) -> Location:
        actor = self.state.get_actor(actor_id)
        here = self.state.location_of(actor.id)
        if here is None:
            raise WorldError(f"{actor.name} ещё не размещён в мире")
        return here

    def inspect(self, actor_id: int, target_id: int | None = None) -> ActionResult:
        """Осмотреть своё помещение или доступную цель, не меняя мир"""
        try:
            here = self._where(actor_id)
            if target_id is None:
                target_id = here.id
            if not self.state.can_reach(actor_id, target_id):
                return ActionResult(ok=False, reason="Цель осмотра недоступна")
            target = self.state.get_entity(target_id)
        except WorldError as error:
            return ActionResult(ok=False, reason=str(error))

        link = self.state.placements.get(target_id)
        contents = {
            obj.id: obj.name
            for obj in self.state.contents_of(target_id)
            if not isinstance(obj, Location)
        }
        exits = {}
        if isinstance(target, Location):
            exits = {
                r.target_id: self.state.get_location(r.target_id).name
                for r in self.state.routes_from(target.id)
            }
        view = Inspection(
            id=target.id,
            name=target.name,
            description="" if isinstance(target, Actor) else target.description,
            position=link.position if link else None,
            contents=contents,
            exits=exits,
        )
        return ActionResult(ok=True, data=view)

    def move(self, actor_id: int, destination_id: int) -> ActionResult:
        try:
            here = self._where(actor_id)
            dest = self.state.get_location(destination_id)
            if not any(r.target_id == dest.id for r in self.state.routes_from(here.id)):
                return ActionResult(ok=False, reason="Нет прямого маршрута")
            return self._relocate(actor_id, dest.id)
        except WorldError as error:
            return ActionResult(ok=False, reason=str(error))

    def transfer(
        self,
        actor_id: int,
        item_id: int,
        destination_id: int,
        position: str | None = None,
    ) -> ActionResult:
        try:
            item = self.state.get_item(item_id)
            if not self.state.can_reach(actor_id, item_id):
                return ActionResult(ok=False, reason="Предмет недоступен")
            if not item.portable:
                return ActionResult(ok=False, reason="Предмет нельзя переносить")
            if not self.state.can_reach(actor_id, destination_id):
                return ActionResult(ok=False, reason="Место назначения недоступно")
            return self._relocate(item.id, destination_id, position)
        except WorldError as error:
            return ActionResult(ok=False, reason=str(error))

    def _relocate(
        self, child_id: int, parent_id: int, position: str | None = None
    ) -> ActionResult:
        before = self.state.placements[child_id]
        if before.parent_id == parent_id and before.position == position:
            return ActionResult(ok=False, reason="Объект уже на месте")

        after = self.state.place(child_id, parent_id, position)
        change = PlacementChange(before=before, after=after)
        return ActionResult(ok=True, changes=(change,))
