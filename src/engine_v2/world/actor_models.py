from copy import deepcopy
from pathlib import Path

from pydantic import BaseModel, Field, TypeAdapter

from src.config import load_config


class Item(BaseModel):
    id: int
    name: str
    description: str

    portable: bool = True
    is_container: bool = False
    volume: float = 0.0
    weight: float = 0.0

    condition: float = 100.0
    durability: float = 100.0
    base_value: float | int = 0


class Ownership(BaseModel, frozen=True):
    """Для бесхозной вещи owner_id равен None, для неизвестного владельца связи нет"""

    item_id: int
    owner_id: int | None


class OwnershipChange(BaseModel, frozen=True):
    before: Ownership
    after: Ownership


class InventorySlot(BaseModel):
    id: int
    name: str
    description: str

    capacity: float = 0.0
    # Чем больше коэффициент, тем сильнее скрадывается размер содержимого
    weight_coefficient: float = 1.0
    volume_coefficient: float = 1.0


class ActorStat(BaseModel):
    description: str
    value: float
    min_value: float | None = None
    max_value: float | None = None


class Actor(BaseModel):
    id: int
    name: str

    stats: dict[str, ActorStat] = Field(default_factory=dict)

    inventory_slots: list[InventorySlot] = Field(default_factory=list)


StatProfiles = dict[str, dict[str, ActorStat]]


def load_stat_profiles(path: str | Path) -> StatProfiles:
    """Загрузить и проверить все стартовые характеристики при подготовке мира"""
    profiles = TypeAdapter(StatProfiles).validate_python(load_config(path), strict=True)
    if not profiles:
        raise ValueError("В файле нет профилей акторов")
    for kind, stats in profiles.items():
        if not stats:
            raise ValueError(f"В профиле {kind} нет характеристик")
        for name, stat in stats.items():
            if (stat.min_value is not None and stat.value < stat.min_value) or (
                stat.max_value is not None and stat.value > stat.max_value
            ):
                raise ValueError(f"{kind}.{name} за пределами допустимых значений")
    return profiles


def create_stats(kind: str, profiles: StatProfiles) -> dict[str, ActorStat]:
    if kind not in profiles:
        raise ValueError(f"Неизвестный профиль актора {kind}")
    return deepcopy(profiles[kind])


def create_actor(id: int, name: str, kind: str, profiles: StatProfiles) -> Actor:
    return Actor(id=id, name=name, stats=create_stats(kind, profiles))
