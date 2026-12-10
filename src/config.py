"""Загрузка настроек проекта из выбранного YAML-файла."""

from pathlib import Path

from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | Path = ROOT / "configs/project.yaml") -> dict:
    settings = OmegaConf.load(path)
    return OmegaConf.to_container(settings, resolve=True)
