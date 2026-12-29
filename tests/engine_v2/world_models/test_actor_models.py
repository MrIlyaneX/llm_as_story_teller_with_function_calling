"""Начальные характеристики и сохранённое состояние актора"""

from pathlib import Path

import pytest

from src.config import ROOT
from src.engine_v2 import GameSession, WorldState
from src.engine_v2.world.actor_models import Actor, create_actor, load_stat_profiles


def test_independent_stats() -> None:
    profiles = load_stat_profiles(ROOT / "configs/actor_profiles.yaml")
    yan = create_actor(1, "Ян", "human", profiles)
    mira = create_actor(2, "Мира", "human", profiles)

    hp = profiles["human"]["hp"].value
    yan.stats["hp"].value -= 10

    assert mira.stats["hp"].value == profiles["human"]["hp"].value == hp


def test_reload_preserves_saved_stats(tmp_path: Path) -> None:
    path = tmp_path / "profiles.yaml"
    path.write_text("human:\n  hp: {description: The Health, value: 80}\n")
    profiles = load_stat_profiles(path)
    path.write_text("human:\n  hp: {description: The Health, value: 120}\n")

    yan = create_actor(1, "Ян", "human", profiles)
    yan.stats["hp"].value -= 10
    saved = WorldState(actors={yan.id: yan}).model_dump_json()

    mira = create_actor(2, "Мира", "human", load_stat_profiles(path))
    session = GameSession(WorldState.model_validate_json(saved))

    assert mira.stats["hp"].value == 120
    assert session.log.replay().get_actor(yan.id).stats["hp"].value == 70


def test_invalid_profile(tmp_path: Path) -> None:
    path = tmp_path / "profiles.yaml"
    path.write_text("human:\n  hp: {description: HP, value: 90, max_value: 80}\n")
    with pytest.raises(ValueError, match=r"human\.hp"):
        load_stat_profiles(path)


def test_unknown_profile() -> None:
    profiles = load_stat_profiles(ROOT / "configs/actor_profiles.yaml")
    with pytest.raises(ValueError, match="unknown"):
        create_actor(1, "Ян", "unknown", profiles)


def test_default_stats() -> None:
    actor = Actor(id=1, name="Ян")
    assert isinstance(actor.stats, dict)
