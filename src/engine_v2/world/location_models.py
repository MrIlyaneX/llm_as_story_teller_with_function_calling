from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel


class LocationEnclosure(StrEnum):
    OPEN = "open"
    CLOSED = "closed"
    SEMIOPEN = "semiopen"


class LocationEnvironment(BaseModel):
    light_level: int | None = None
    temperature: int | None = None
    visibility: int | None = None


class Location(BaseModel):
    id: int

    name: str
    kind: str
    description: str

    enclosure: LocationEnclosure | None = None
    terrain: str | None = None
    environment: LocationEnvironment | None = None

    # Насколько подробно уже описано место. Его можно дополнить по ходу игры
    detail_level: str | None = None


class Route(BaseModel):
    id: int
    source_id: int
    target_id: int
    distance: float | None = None


class Placement(BaseModel, frozen=True):
    child_id: int
    parent_id: int
    position: str | None = None


class PlacementChange(BaseModel, frozen=True):
    """Смена места уже размещённого объекта"""

    before: Placement
    after: Placement
