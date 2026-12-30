from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_tmp_data = tempfile.mkdtemp(prefix="storyteller-test-")

os.environ["JWT_SECRET"] = "test-secret-key-not-for-production"
os.environ["JWT_EXPIRE_MINUTES"] = "60"
os.environ["AUTH_USERNAME"] = "testuser"
os.environ["AUTH_PASSWORD_HASH"] = "placeholder"
os.environ["DATA_DIR"] = _tmp_data
os.environ["DATABASE_URL"] = f"sqlite:///{_tmp_data}/history.sqlite3"
os.environ["WORLDS_DIR"] = str(ROOT / "worlds")
os.environ["CONFIG_PATH"] = str(ROOT / "configs" / "project.yaml")
os.environ["MOCK_LLM"] = "1"
os.environ["ENABLE_INFERENCE"] = "1"

from src.api import security as security_module

_test_password_hash = security_module.hash_password("testpassword")
os.environ["AUTH_PASSWORD_HASH"] = _test_password_hash
security_module.AUTH_PASSWORD_HASH = _test_password_hash

import pytest
from fastapi.testclient import TestClient
from src.api.main import app

TEST_USERNAME = "testuser"
TEST_PASSWORD = "testpassword"
STORY_TELLER_SETTING = ROOT / "worlds" / "story_teller" / "setting.yaml"


@pytest.fixture()
def client():
    """TestClient с запущенным lifespan (validate_auth_config())."""
    with TestClient(app) as c:
        yield c