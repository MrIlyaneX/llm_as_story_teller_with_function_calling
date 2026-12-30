"""Осмотр, переходы и перенос вещей в текущем мире"""

from pydantic import BaseModel

from .world.actor_models import Actor, Item, Ownership, OwnershipChange
from .world.location_models import Location, Placement, PlacementChange
from .world.world_state import WorldChange, WorldError, WorldState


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
    changes: tuple[WorldChange, ...] = ()


class Game:
    def __init__(self, initial: WorldState) -> None:
        self.state = WorldState.model_validate(initial).model_copy(deep=True)

    def _where(self, actor_id: int) -> Location:
        actor = self.state.get_actor(actor_id)
        here = self.state.location_of(actor.id)
        if here is None:
            raise WorldError(f"{actor.name} еще не размещен в мире")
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
        contents = {}
        if self.state.allows_access(actor_id, target_id):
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
            self._check_cargo(actor_id, item)
            if not (
                self.state.can_reach(actor_id, destination_id)
                and self.state.allows_access(actor_id, destination_id)
            ):
                return ActionResult(ok=False, reason="Место назначения недоступно")

            # Бесхозная вещь становится своей только при подборе в руки или свой багаж
            carried = destination_id == actor_id
            if destination_id in self.state.items:
                holder = self.state.holder_of(destination_id)
                carried = holder is not None and holder.id == actor_id
            claim = None
            link = self.state.ownership[item.id]
            if carried and link.owner_id is None:
                claim = OwnershipChange(
                    before=link, after=Ownership(item_id=item.id, owner_id=actor_id)
                )
            return self._relocate(item.id, destination_id, position, claim)
        except WorldError as error:
            return ActionResult(ok=False, reason=str(error))

    def _check_cargo(self, actor_id: int, item: Item) -> None:
        """Чужую вещь нельзя унести и внутри другого контейнера"""
        pending = [item]
        while pending:
            current = pending.pop()
            if not self.state.allows_access(actor_id, current.id):
                raise WorldError("Нет права перемещать предмет или его содержимое")
            if current.is_container:
                pending.extend(
                    child
                    for child in self.state.contents_of(current.id)
                    if isinstance(child, Item)
                )

    def _relocate(
        self,
        child_id: int,
        parent_id: int,
        position: str | None = None,
        claim: OwnershipChange | None = None,
    ) -> ActionResult:
        before = self.state.placements[child_id]
        after = Placement(child_id=child_id, parent_id=parent_id, position=position)
        if after == before:
            return ActionResult(ok=False, reason="Объект уже на месте")

        move = PlacementChange(before=before, after=after)
        changes = (move,) if claim is None else (move, claim)
        self.state.apply_changes(changes)
        return ActionResult(ok=True, changes=changes)
