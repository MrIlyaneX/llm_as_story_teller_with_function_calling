"""Действия в таверне и просмотр истории прохождения"""

import pytest

from src.config import ROOT
from src.engine_v2 import Game, GameSession, WorldState
from src.engine_v2.game import Inspection, Movement, Speech
from src.engine_v2.storage.run_file import RunFile
from src.engine_v2.world.actor_models import Actor, Item, Ownership, OwnershipChange
from src.engine_v2.world.location_models import (
    Location,
    Placement,
    PlacementChange,
    Route,
)
from src.ui.run_io import read_run

hall = Location(id=1, name="Зал", kind="room", description="Зал с камином")
yard = Location(id=2, name="Двор", kind="yard", description="Двор таверны")
rinn = Actor(id=3, name="Ринн")
ner = Actor(id=9, name="Нер")
lute = Item(id=4, name="Лютня", description="Семиструнная")
pack = Item(id=5, name="Рюкзак", description="Кожаный", is_container=True)
pouch = Item(id=6, name="Кошель", description="Пустой", is_container=True)
well = Item(id=7, name="Колодец", description="Каменный", portable=False)
door = Route(id=8, source_id=hall.id, target_id=yard.id)


@pytest.fixture
def world() -> WorldState:
    world = WorldState(
        locations={hall.id: hall, yard.id: yard},
        actors={rinn.id: rinn, ner.id: ner},
        items={item.id: item for item in (lute, pack, pouch, well)},
        ownership={
            lute.id: Ownership(item_id=lute.id, owner_id=None),
            pack.id: Ownership(item_id=pack.id, owner_id=rinn.id),
            pouch.id: Ownership(item_id=pouch.id, owner_id=rinn.id),
        },
        routes={door.id: door},
    )
    world.place(rinn.id, hall.id, "у окна")
    world.place(ner.id, hall.id, "у двери")
    world.place(lute.id, hall.id, "на скамье")
    world.place(pack.id, rinn.id, "на спине")
    world.place(pouch.id, pack.id)
    world.place(well.id, yard.id)
    return world


@pytest.fixture
def game(world: WorldState) -> Game:
    return Game(world)


def test_world_rejects_duplicate_ids() -> None:
    double = Actor(id=hall.id, name="Ян")
    with pytest.raises(ValueError, match="повторный ID"):
        WorldState(locations={hall.id: hall}, actors={double.id: double})


def test_route_must_lead_to_a_location() -> None:
    with pytest.raises(ValueError, match="Нет локации"):
        WorldState(locations={hall.id: hall}, routes={door.id: door})


def test_world_rejects_a_cycle_on_load() -> None:
    with pytest.raises(ValueError, match="Циклическое"):
        WorldState(
            locations={hall.id: hall, yard.id: yard},
            placements={
                hall.id: Placement(child_id=hall.id, parent_id=yard.id),
                yard.id: Placement(child_id=yard.id, parent_id=hall.id),
            },
        )


def test_take_lute_and_leave(game: Game) -> None:
    old = game.state.placements[lute.id]
    pickup = game.transfer(rinn.id, lute.id, rinn.id, "в руке")
    held = game.state.placements[lute.id]

    assert pickup.ok
    assert pickup.changes[0] == PlacementChange(before=old, after=held)
    assert game.state.ownership[lute.id].owner_id == rinn.id
    move = game.move(rinn.id, yard.id)
    assert move.ok
    (change,) = move.changes
    assert isinstance(change, PlacementChange)
    assert change.after.child_id == rinn.id
    assert game.state.location_of(pouch.id) == yard
    assert game.state.location_of(lute.id) == yard
    assert game.state.placements[lute.id] == held
    assert held.parent_id == rinn.id
    assert game.state.contents_of(hall.id) == [ner]


def test_leave_pack_behind(game: Game) -> None:
    assert game.transfer(rinn.id, lute.id, pack.id).ok
    assert game.transfer(rinn.id, pack.id, hall.id, "под столом").ok
    assert game.move(rinn.id, yard.id).ok

    assert game.state.location_of(rinn.id) == yard
    assert game.state.location_of(pouch.id) == hall
    assert game.state.location_of(lute.id) == hall
    assert game.state.placements[lute.id].parent_id == pack.id
    assert not game.state.can_reach(rinn.id, pouch.id)
    assert game.state.holder_of(lute.id) is None
    assert game.state.ownership[lute.id].owner_id == rinn.id


def test_inspect_stays_local(game: Game) -> None:
    scene = game.inspect(rinn.id)
    assert scene.ok and isinstance(scene.data, Inspection) and not scene.changes
    assert scene.data.contents[lute.id] == lute.name
    assert well.id not in scene.data.contents
    assert scene.data.exits == {yard.id: yard.name}

    item = game.inspect(rinn.id, lute.id).data
    bag = game.inspect(rinn.id, pack.id).data
    assert isinstance(item, Inspection) and item.position == "на скамье"
    assert isinstance(bag, Inspection) and bag.contents == {pouch.id: pouch.name}
    assert not game.inspect(rinn.id, well.id).ok


def test_cannot_take_remote_or_fixed_item(game: Game) -> None:
    assert game.move(rinn.id, yard.id).ok
    before = game.state.model_copy(deep=True)

    assert not game.transfer(rinn.id, lute.id, rinn.id).ok
    assert not game.transfer(rinn.id, pack.id, hall.id).ok
    assert not game.transfer(rinn.id, well.id, rinn.id).ok
    assert game.state == before


def test_invalid_placements_leave_world_intact(game: Game) -> None:
    before = game.state.model_copy(deep=True)
    with pytest.raises(ValueError):
        game.state.place(lute.id, 999)

    assert not game.transfer(rinn.id, pack.id, pouch.id).ok
    assert not game.transfer(rinn.id, pack.id, lute.id).ok
    assert not game.transfer(rinn.id, hall.id, rinn.id).ok
    assert not game.transfer(rinn.id, rinn.id, pack.id).ok
    assert game.state == before


def test_private_inventory(world: WorldState) -> None:
    session = GameSession(world)
    actor = session.execute(ner.id, "inspect", {"target_id": rinn.id})
    assert isinstance(actor.data, Inspection) and not actor.data.contents
    assert not session.execute(ner.id, "inspect", {"target_id": pouch.id}).ok

    take = {"item_id": pouch.id, "destination_id": ner.id}
    denied = session.execute(ner.id, "transfer", take)

    assert not denied.ok and not denied.changes
    assert session.game.state == world
    assert not session.log.events
    assert session.trace[-1].arguments == take
    assert session.trace[-1].event_id is None


def test_foreign_outer_container(world: WorldState) -> None:
    # Кошель Нера лежит в рюкзаке Ринна, оставленном на полу
    world.place(pack.id, hall.id)
    world.ownership[pouch.id] = Ownership(item_id=pouch.id, owner_id=ner.id)
    world.ownership[lute.id] = Ownership(item_id=lute.id, owner_id=ner.id)
    world.place(lute.id, ner.id)
    game = Game(world)

    bag = game.inspect(ner.id, pack.id)
    assert isinstance(bag.data, Inspection) and not bag.data.contents
    assert not game.inspect(ner.id, pouch.id).ok
    assert not game.transfer(ner.id, pouch.id, ner.id).ok
    assert not game.transfer(ner.id, lute.id, pack.id).ok
    assert not game.transfer(ner.id, lute.id, pouch.id).ok
    assert not game.transfer(rinn.id, pack.id, rinn.id).ok
    assert game.state == world


def test_transfer_cannot_exchange_items(world: WorldState) -> None:
    world.ownership[lute.id] = Ownership(item_id=lute.id, owner_id=ner.id)
    session = GameSession(world)
    take = {"item_id": lute.id, "destination_id": rinn.id}
    give = {"item_id": pouch.id, "destination_id": ner.id}

    assert not session.execute(rinn.id, "transfer", take).ok
    assert not session.execute(rinn.id, "transfer", give).ok
    assert session.game.state == world
    assert not session.log.events
    assert [step.event_id for step in session.trace] == [None, None]


def test_unknown_owner_is_not_unowned(world: WorldState) -> None:
    del world.ownership[lute.id]
    game = Game(world)

    assert not game.transfer(rinn.id, lute.id, rinn.id).ok
    assert game.state == world


def test_unowned_item_in_bag_on_floor(world: WorldState) -> None:
    world.place(pack.id, hall.id)
    game = Game(world)
    assert game.transfer(rinn.id, lute.id, pack.id).ok
    assert game.state.holder_of(lute.id) is None
    assert game.state.ownership[lute.id].owner_id is None


def test_move_own_item(game: Game) -> None:
    owner = game.state.ownership[pouch.id]
    assert game.state.holder_of(pouch.id) == rinn
    assert game.transfer(rinn.id, pouch.id, rinn.id).ok
    assert game.transfer(rinn.id, pouch.id, hall.id).ok
    assert game.state.holder_of(pouch.id) is None
    assert game.state.ownership[pouch.id] == owner
    assert not game.transfer(ner.id, pouch.id, ner.id).ok


def test_move_through_yard(world: WorldState) -> None:
    gate = Location(id=10, name="Ворота", kind="gate", description="У дороги")
    market = Location(id=11, name="Рынок", kind="market", description="У пристани")
    world.locations.update({gate.id: gate, market.id: market})
    world.routes[12] = Route(id=12, source_id=yard.id, target_id=gate.id)
    world.routes[13] = Route(id=13, source_id=gate.id, target_id=market.id)
    world.routes[14] = Route(id=14, source_id=gate.id, target_id=yard.id)
    world.routes[15] = Route(id=15, source_id=market.id, target_id=gate.id)
    session = GameSession(world)

    result = session.execute(rinn.id, "move", {"destination_id": market.id})

    path = (hall.id, yard.id, gate.id, market.id)
    assert result.ok and isinstance(result.data, Movement)
    assert result.data.path == path
    assert session.game.state.location_of(pouch.id) == market
    assert session.game.state.placements[pack.id] == world.placements[pack.id]
    assert session.game.state.ownership == world.ownership
    assert session.game.state.location_of(ner.id) == hall
    assert len(result.changes) == 1

    saved = RunFile.from_session(session).model_dump_json().encode()
    current, log, trace = read_run(saved)
    assert trace and trace[0].path == path
    assert current == session.game.state == log.replay(1)
    assert log.replay(0) == world

    denied = session.execute(rinn.id, "move", {"destination_id": hall.id})
    assert not denied.ok and not denied.changes
    assert session.trace[-1].path is None
    assert session.game.state == current
    assert session.log.events == log.events


def test_route_choice(world: WorldState) -> None:
    lane = Location(id=10, name="Переулок", kind="street", description="За домом")
    pier = Location(id=11, name="Причал", kind="pier", description="У реки")
    world.locations.update({lane.id: lane, pier.id: pier})
    paths = [
        Route(id=12, source_id=hall.id, target_id=lane.id),
        Route(id=13, source_id=lane.id, target_id=pier.id),
        door,
        Route(id=14, source_id=yard.id, target_id=pier.id),
    ]
    world.routes = {route.id: route for route in paths}
    assert world.path_between(hall.id, pier.id) == (hall.id, yard.id, pier.id)

    world.routes[15] = Route(id=15, source_id=hall.id, target_id=pier.id)
    assert world.path_between(hall.id, pier.id) == (hall.id, pier.id)


def test_no_move_within_room(world: WorldState) -> None:
    session = GameSession(world)
    assert not session.execute(rinn.id, "move", {"destination_id": hall.id}).ok
    assert session.game.state == world
    assert not session.log.events


def test_talk_to_one_or_more_actors(world: WorldState) -> None:
    yan = Actor(id=10, name="Ян")
    world.actors[yan.id] = yan
    world.place(yan.id, hall.id)
    session = GameSession(world)

    for listeners in ([ner.id], [ner.id, yan.id]):
        args = {"target_ids": listeners, "text": "Где переправа?"}
        result = session.execute(rinn.id, "talk", args)
        assert result.ok and not result.changes
        assert result.data == Speech(
            speaker_id=rinn.id, target_ids=tuple(listeners), text="Где переправа?"
        )
        assert session.trace[-1].arguments == args
        assert session.trace[-1].event_id is None

    assert session.game.state == world
    assert not session.log.events


def test_talk_rejects_unavailable_listener(world: WorldState) -> None:
    yan = Actor(id=10, name="Ян")
    world.actors[yan.id] = yan
    world.place(yan.id, yard.id)
    session = GameSession(world)
    args = {"target_ids": [ner.id, yan.id], "text": "Вы меня слышите?"}

    denied = session.execute(rinn.id, "talk", args)

    assert not denied.ok and denied.data is None
    assert session.trace[-1].reason == denied.reason
    assert session.game.state == world
    assert not session.log.events


def test_invalid_speech(game: Game) -> None:
    assert not game.talk(rinn.id, [lute.id], "Привет").ok
    assert not game.talk(rinn.id, [rinn.id], "Привет").ok
    assert not game.talk(rinn.id, [ner.id, ner.id], "Привет").ok
    assert not game.talk(rinn.id, [ner.id], "  ").ok


def test_unimplemented_actions(world: WorldState) -> None:
    session = GameSession(world)
    use = session.execute(rinn.id, "use", {"item_id": lute.id})
    interact = session.execute(rinn.id, "interact", {"target_id": ner.id})

    for result in (use, interact):
        assert not result.ok and result.reason and "пока" in result.reason
    assert len(session.trace) == 2
    assert session.game.state == world
    assert not session.log.events


def test_trace_and_events(world: WorldState) -> None:
    session = GameSession(world)
    scene = session.execute(ner.id, "inspect")
    assert scene.ok and isinstance(scene.data, Inspection)
    assert yard.id in scene.data.exits
    assert session.execute(ner.id, "move", {"destination_id": yard.id}).ok
    before = session.game.state.model_copy(deep=True)
    arguments = {"destination_id": hall.id}
    denied = session.execute(ner.id, "move", arguments)
    arguments["destination_id"] = yard.id

    assert not denied.ok and denied.reason and not denied.changes
    assert session.game.state == before
    assert [step.id for step in session.trace] == [1, 2, 3]
    assert [step.event_id for step in session.trace] == [None, 1, None]
    assert session.trace[-1].actor_id == ner.id
    assert session.trace[-1].reason == denied.reason
    assert [step.arguments for step in session.trace] == [
        {},
        {"destination_id": yard.id},
        {"destination_id": hall.id},
    ]
    (event,) = session.log.events
    assert event.participants == (ner.id,)
    assert event.location_id == hall.id


def test_actor_is_bound_by_session(world: WorldState) -> None:
    session = GameSession(world)
    spoof = {"actor_id": ner.id, "destination_id": yard.id}

    assert not session.execute(rinn.id, "move", spoof).ok
    assert not session.execute(rinn.id, "move", {"destination_id": "двор"}).ok
    assert session.game.state == world
    assert len(session.trace) == 2
    assert not session.log.events


def test_pickup_and_replay(world: WorldState) -> None:
    session = GameSession(world)
    pickup = {"item_id": lute.id, "destination_id": pack.id}
    result = session.execute(rinn.id, "transfer", pickup)
    assert result.ok
    assert session.game.state.holder_of(lute.id) == rinn
    assert session.execute(rinn.id, "move", {"destination_id": yard.id}).ok
    drop = {"item_id": lute.id, "destination_id": yard.id}
    assert session.execute(rinn.id, "transfer", drop).ok

    data = RunFile.from_session(session).model_dump_json().encode()
    current, log, trace = read_run(data)
    assert current == session.game.state
    assert trace == tuple(session.trace)
    assert [event.id for event in log.events] == [1, 2, 3]
    move, claim = log.events[0].changes
    assert isinstance(move, PlacementChange) and move.after.parent_id == pack.id
    assert claim == OwnershipChange(
        before=world.ownership[lute.id],
        after=Ownership(item_id=lute.id, owner_id=rinn.id),
    )
    assert current.ownership[lute.id].owner_id == rinn.id
    assert current.holder_of(lute.id) is None
    assert log.replay(1).location_of(lute.id) == hall
    assert log.replay(2).location_of(lute.id) == yard

    snapshot = log.replay()
    assert snapshot == current
    for event in reversed(log.events):
        event.apply(snapshot, reverse=True)
    assert snapshot == world == log.replay(0)


def test_stale_owner_blocks_whole_pickup(world: WorldState) -> None:
    session = GameSession(world)
    args = {"item_id": lute.id, "destination_id": rinn.id}
    assert session.execute(rinn.id, "transfer", args).ok
    snapshot = session.log.replay(0)
    snapshot.ownership[lute.id] = Ownership(item_id=lute.id, owner_id=ner.id)

    with pytest.raises(ValueError):
        session.log.events[0].apply(snapshot)
    assert snapshot.placements[lute.id] == world.placements[lute.id]
    assert snapshot.ownership[lute.id].owner_id == ner.id


def test_legacy_run(world: WorldState) -> None:
    session = GameSession(world)
    assert session.execute(rinn.id, "move", {"destination_id": yard.id}).ok
    run = RunFile.from_session(session)
    data = run.model_dump_json(exclude={"initial": {"ownership"}})
    current, log, _ = read_run(data.encode())

    assert current == log.replay()
    assert current.location_of(pouch.id) == yard
    assert not current.ownership


def test_tavern_commands_reproduce_run() -> None:
    path = ROOT / "worlds/engine_v2/trajectories/tavern.json"
    run = RunFile.model_validate_json(path.read_bytes())
    session = GameSession(run.initial)
    assert run.trace
    for step in run.trace:
        result = session.execute(step.actor_id, step.action, step.arguments)
        assert result.ok == step.ok
        assert session.trace[-1].event_id == step.event_id

    assert session.log.events == run.events


def test_replay_rejects_stale_position(world: WorldState) -> None:
    session = GameSession(world)
    assert session.execute(rinn.id, "move", {"destination_id": yard.id}).ok
    snapshot = session.log.replay(0)
    position = snapshot.place(rinn.id, hall.id, "за столом")

    with pytest.raises(ValueError):
        session.log.events[0].apply(snapshot)
    assert snapshot.placements[rinn.id] == position
