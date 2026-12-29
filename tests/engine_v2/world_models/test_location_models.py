"""Проверки локаций, вложенности и маршрутов"""

from src.config import ROOT
from src.engine_v2 import WorldState
from src.engine_v2.world.actor_models import Item, create_actor, load_stat_profiles
from src.engine_v2.world.location_models import Location, Placement, Route


def test_bard_in_tavern() -> None:
    tavern = Location(id=1, name="Якорь", kind="tavern", description="У причала")
    hall = Location(id=2, name="Общий зал", kind="room", description="Зал с камином")
    yard = Location(id=3, name="Двор", kind="yard", description="У конюшни")
    profiles = load_stat_profiles(ROOT / "configs/actor_profiles.yaml")
    bard = create_actor(4, "Ян", "human", profiles)
    lute = Item(id=5, name="Лютня", description="Семиструнная")
    door = Route(id=6, source_id=hall.id, target_id=yard.id)
    links = [
        Placement(child_id=hall.id, parent_id=tavern.id, position="первый этаж"),
        Placement(child_id=bard.id, parent_id=hall.id, position="у камина"),
        Placement(child_id=lute.id, parent_id=bard.id, position="в руках"),
    ]
    world = WorldState(
        locations={loc.id: loc for loc in (tavern, hall, yard)},
        actors={bard.id: bard},
        items={lute.id: lute},
        placements={link.child_id: link for link in links},
        routes={door.id: door},
    )

    assert world.contents_of(tavern.id) == [hall]
    assert world.contents_of(hall.id) == [bard]
    assert world.contents_of(bard.id) == [lute]
    assert world.location_of(lute.id) == hall
    assert world.routes_from(hall.id) == [door]
    assert world.routes_from(tavern.id) == []
