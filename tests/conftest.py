from __future__ import annotations

import os
import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_tmp_data = tempfile.mkdtemp(prefix="storyteller-test-")

os.environ["JWT_SECRET"] = "test-secret-key-not-for-production"
os.environ["JWT_EXPIRE_MINUTES"] = "60"
os.environ["AUTH_USERNAME"] = "testuser"
os.environ["AUTH_PASSWORD_HASH"] = "placeholder"
os.environ["DATA_DIR"] = _tmp_data
os.environ["WORLDS_DIR"] = str(ROOT / "worlds")
os.environ["CONFIG_PATH"] = str(ROOT / "configs" / "project.yaml")
os.environ["MOCK_LLM"] = "1"
os.environ["ENABLE_INFERENCE"] = "1"


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    """Запуск API с тестовым пользователем и временной базой истории."""
    from src.api import security
    from src.api.main import app

    monkeypatch.setattr(
        security, "AUTH_PASSWORD_HASH", security.hash_password("testpassword")
    )
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'history.db'}")
    with TestClient(app) as c:
        yield c
