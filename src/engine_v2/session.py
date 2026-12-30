"""Связь контроллера с партией. Действующее лицо задаёт вызывающий код"""

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass

from .events import EventLog
from .game import ActionResult, Game, Movement
from .world.world_state import WorldState


@dataclass(frozen=True, slots=True)
class Attempt:
    id: int
    actor_id: int
    action: str
    ok: bool
    reason: str | None
    event_id: int | None
    arguments: dict[str, object] | None = None
    path: tuple[int, ...] | None = None


class GameSession:
    def __init__(self, initial: WorldState) -> None:
        self.game = Game(initial)
        self.log = EventLog(self.game.state)
        self.trace: list[Attempt] = []

    def execute(
        self, actor_id: int, action: str, arguments: Mapping[str, object] | None = None
    ) -> ActionResult:
        """Выполнить предложение только от имени выбранного актора"""
        origin = self.game.state.placements.get(actor_id)
        args = {} if arguments is None else arguments
        recorded_args = deepcopy(dict(args)) if isinstance(args, Mapping) else None
        result = self._dispatch(actor_id, action, args)

        event_id = None
        if result.changes:
            assert origin is not None
            event = self.log.record(action, origin.parent_id, actor_id, result.changes)
            event_id = event.id
        self.trace.append(
            Attempt(
                id=len(self.trace) + 1,
                actor_id=actor_id,
                action=action,
                ok=result.ok,
                reason=result.reason,
                event_id=event_id,
                arguments=recorded_args,
                path=result.data.path if isinstance(result.data, Movement) else None,
            )
        )
        return result

    def _dispatch(
        self, actor_id: int, action: str, args: Mapping[str, object]
    ) -> ActionResult:
        if not isinstance(args, Mapping) or type(actor_id) is not int:
            return ActionResult(ok=False, reason="Некорректный запрос")
        if action == "inspect" and args.keys() <= {"target_id"}:
            target = args.get("target_id")
            if target is None or type(target) is int:
                return self.game.inspect(actor_id, target)

        dest = args.get("destination_id")
        if action == "move" and args.keys() == {"destination_id"} and type(dest) is int:
            return self.game.move(actor_id, dest)
        if action == "talk" and args.keys() == {"target_ids", "text"}:
            targets = args["target_ids"]
            text = args["text"]
            if (
                isinstance(targets, list)
                and all(type(target) is int for target in targets)
                and isinstance(text, str)
            ):
                return self.game.talk(actor_id, targets, text)
        if action in ("use", "interact"):
            return ActionResult(ok=False, reason=f"{action} пока не реализовано")

        transfer_args = {"item_id", "destination_id", "position"}
        if action == "transfer" and args.keys() <= transfer_args:
            item = args.get("item_id")
            position = args.get("position")
            if type(item) is int and type(dest) is int:
                if position is None or isinstance(position, str):
                    return self.game.transfer(actor_id, item, dest, position)
        return ActionResult(ok=False, reason="Неизвестное действие или аргументы")
