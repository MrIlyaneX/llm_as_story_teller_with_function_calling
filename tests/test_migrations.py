"""Проверка применения и отката миграций на временной базе данных."""

from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, inspect
from sqlalchemy.pool import NullPool


def test_migration_cycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    database_url = f"sqlite:///{tmp_path / 'history.db'}"
    monkeypatch.setenv("DATABASE_URL", database_url)
    config = Config(toml_file=Path(__file__).resolve().parents[1] / "pyproject.toml")
    engine = create_engine(database_url, poolclass=NullPool)

    command.upgrade(config, "head")
    assert inspect(engine).has_table("prediction_history")

    command.downgrade(config, "base")
    assert not inspect(engine).has_table("prediction_history")

    command.upgrade(config, "head")
    assert inspect(engine).has_table("prediction_history")
    command.check(config)
