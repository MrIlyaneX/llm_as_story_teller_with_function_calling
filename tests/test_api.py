from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import jwt
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from src.api import security as security_module
from src.api.schemas import ForwardRequest, ForwardResponse, TechnicalCounters

ROOT = Path(__file__).resolve().parents[1]
TEST_USERNAME = os.environ.get("AUTH_USERNAME", "testuser")
TEST_PASSWORD = "testpassword"
STORY_TELLER_SETTING = ROOT / "worlds" / "story_teller" / "setting.yaml"


def test_info_returns_service_description(client: TestClient) -> None:
    response = client.get("/info")
    assert response.status_code == 200

    data = response.json()
    assert data["service"]
    assert data["version"]
    assert isinstance(data["description"], str) and data["description"]
    assert isinstance(data["capabilities"], list) and data["capabilities"]
    assert isinstance(data["endpoints"], list) and data["endpoints"]
    assert isinstance(data["models"], list) and data["models"]
    assert "/forward" in data["endpoints"]
    assert "/auth/token" in data["endpoints"]


def test_forward_returns_expected_response(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, ForwardRequest] = {}

    def fake_run_forward(req: ForwardRequest, db: Session) -> ForwardResponse:
        captured["req"] = req
        return ForwardResponse(
            turn_id="test-turn-1",
            mode=req.mode,
            stop_reason="complete",
            narration="The camp falls quiet as you look around.",
            rounds=2,
            technical=TechnicalCounters(
                format_errors=0,
                tool_errors=0,
                read_calls=1,
                commits=1,
            ),
            committed_events=[],
            initial_context={"ok": True, "world_version": 0},
            actor_context_before={"ok": True, "world_version": 0},
            narration_context=None,
            trace=None,
            latency_ms=12.5,
            world_id=req.world_id,
        )

    monkeypatch.setattr("src.api.main.run_forward", fake_run_forward)

    payload = {
        "world_id": "story_teller",
        "scene_id": "camp",
        "actor_id": "rinn",
        "player_action": "I look around the camp.",
    }
    response = client.post("/forward", json=payload)
    assert response.status_code == 200

    data = response.json()
    assert data["turn_id"] == "test-turn-1"
    assert data["mode"] == "player_turn"
    assert data["stop_reason"] == "complete"
    assert data["narration"] == "The camp falls quiet as you look around."
    assert data["world_id"] == "story_teller"
    assert data["rounds"] == 2
    assert data["technical"] == {
        "format_errors": 0,
        "tool_errors": 0,
        "read_calls": 1,
        "commits": 1,
    }
    assert data["latency_ms"] == 12.5
    assert "req" in captured
    assert captured["req"].player_action == "I look around the camp."


def test_forward_missing_fields_returns_422(client: TestClient) -> None:
    response = client.post(
        "/forward",
        json={"world_id": "story_teller", "scene_id": "camp"},
    )
    assert response.status_code == 422


def test_forward_extra_field_returns_422(client: TestClient) -> None:
    response = client.post(
        "/forward",
        json={
            "world_id": "story_teller",
            "scene_id": "camp",
            "actor_id": "rinn",
            "player_action": "I look around.",
            "unexpected": "x",
        },
    )
    assert response.status_code == 422


def test_forward_empty_player_action_returns_422(client: TestClient) -> None:
    response = client.post(
        "/forward",
        json={
            "world_id": "story_teller",
            "scene_id": "camp",
            "actor_id": "rinn",
            "player_action": "",
        },
    )
    assert response.status_code == 422


def test_token_request_validation_returns_422(client: TestClient) -> None:
    response = client.post(
        "/auth/token",
        json={"username": "", "password": ""},
    )
    assert response.status_code == 422


def test_protected_route_without_token_returns_401(client: TestClient) -> None:
    response = client.post("/worlds/story_teller/reset")
    assert response.status_code == 401
    assert response.headers.get("www-authenticate", "").lower().startswith("bearer")


def test_protected_route_with_invalid_token_returns_401(client: TestClient) -> None:
    response = client.post(
        "/worlds/story_teller/reset",
        headers={"Authorization": "Bearer not-a-real-token"},
    )
    assert response.status_code == 401


def test_protected_route_with_wrong_scheme_returns_401(client: TestClient) -> None:
    response = client.post(
        "/worlds/story_teller/reset",
        headers={"Authorization": "Basic dXNlcjpwYXNz"},
    )
    assert response.status_code == 401


def test_protected_route_with_expired_token_returns_401(client: TestClient) -> None:
    now = datetime.now(timezone.utc)
    expired = jwt.encode(
        {
            "sub": security_module.AUTH_USERNAME,
            "iat": now - timedelta(hours=2),
            "exp": now - timedelta(hours=1),
        },
        security_module.JWT_SECRET,
        algorithm=security_module.JWT_ALGORITHM,
    )
    response = client.post(
        "/worlds/story_teller/reset",
        headers={"Authorization": f"Bearer {expired}"},
    )
    assert response.status_code == 401
    assert response.json()["detail"] == "Token expired"


def test_auth_token_issues_jwt_and_protected_route_accepts_it(
    client: TestClient,
) -> None:
    bad = client.post(
        "/auth/token",
        json={"username": TEST_USERNAME, "password": "wrong-password"},
    )
    assert bad.status_code == 401

    ok = client.post(
        "/auth/token",
        json={"username": TEST_USERNAME, "password": TEST_PASSWORD},
    )
    assert ok.status_code == 200
    body = ok.json()
    assert body["token_type"] == "bearer"
    assert isinstance(body["expires_in"], int) and body["expires_in"] > 0

    decoded = jwt.decode(
        body["access_token"],
        security_module.JWT_SECRET,
        algorithms=[security_module.JWT_ALGORITHM],
    )
    assert decoded["sub"] == TEST_USERNAME
    assert "exp" in decoded

    response = client.post(
        "/worlds/story_teller/reset",
        headers={"Authorization": f"Bearer {body['access_token']}"},
    )
    assert response.status_code == 200
    assert response.json()["world_version"] == 0
    assert response.json()["events"] == []


@pytest.mark.skipif(
    not STORY_TELLER_SETTING.exists(),
    reason="worlds/story_teller/setting.yaml not found",
)
def test_reset_uses_isolated_data_dir(client: TestClient) -> None:
    """Проверяем, что reset работает с временным DATA_DIR, а не с реальным."""
    token = client.post(
        "/auth/token",
        json={"username": TEST_USERNAME, "password": TEST_PASSWORD},
    ).json()["access_token"]

    response = client.post(
        "/worlds/story_teller/reset",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 200
    state = response.json()
    assert state["world_id"] == "story_teller"
    assert state["world_version"] == 0
