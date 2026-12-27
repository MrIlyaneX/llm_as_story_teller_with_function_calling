"""Загрузка настроек проекта из выбранного YAML-файла."""

from pathlib import Path
from typing import Any, cast

from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | Path = ROOT / "configs/project.yaml") -> dict[str, Any]:
    settings = OmegaConf.load(path)
    return cast(dict[str, Any], OmegaConf.to_container(settings, resolve=True))
