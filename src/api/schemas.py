"""Pydantic v2-схемы публичного API сервиса."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    llm_loaded: bool = False
    worlds_available: int = 0


class ModelInfo(BaseModel):
    name: str
    base_model: str | None = None
    adapter: str | None = None
    lora_id: int | None = None
    tools_in_system: bool = False
    max_model_len: int | None = None
    description: str | None = None


class ServiceInfo(BaseModel):
    service: str
    version: str
    description: str
    capabilities: list[str]
    models: list[ModelInfo]
    endpoints: list[str]


class WorldDefinition(BaseModel):
    """Описание мира, найденного в worlds/*.yaml."""

    world_id: str
    pack: str
    source: Literal["setting", "scenario"]
    name: str
    description: str
    scene_id: str | None = None
    actor_id: str | None = None
    player_action: str | None = None
    entity_count: int = 0


class WorldEntitySummary(BaseModel):
    id: str
    kind: str | None = None
    description: str | None = None


class WorldState(BaseModel):
    world_id: str
    world_version: int
    entities: list[WorldEntitySummary]
    events: list[dict[str, JsonValue]]


class ForwardRequest(BaseModel):
    """Один ход мастера: действие игрока + контекст сцены."""

    model_config = ConfigDict(extra="forbid")

    world_id: str = Field(min_length=1, max_length=128)
    scene_id: str = Field(min_length=1, max_length=128,
                          pattern=r"^[A-Za-z0-9_.-]+$")
    actor_id: str = Field(min_length=1, max_length=128,
                          pattern=r"^[A-Za-z0-9_.-]+$")
    player_action: str = Field(min_length=1, max_length=4000)

    mode: Literal["player_turn", "background"] = "player_turn"
    event_trigger: str | None = Field(default=None, max_length=2000)

    world_rules: str | None = Field(default=None, max_length=20000)
    setting: str | None = Field(default=None, max_length=20000)

    turn_id: str | None = Field(default=None, min_length=1, max_length=128,
                                pattern=r"^[A-Za-z0-9_.-]+$")
    include_trace: bool = False


class TechnicalCounters(BaseModel):
    format_errors: int
    tool_errors: int
    read_calls: int
    commits: int


class CommittedEvent(BaseModel):
    model_config = ConfigDict(extra="allow")

    call_id: str
    result: JsonValue


class ForwardResponse(BaseModel):
    turn_id: str
    mode: Literal["player_turn", "background"]
    stop_reason: Literal["complete", "step_limit", "context_limit"]
    narration: str | None
    rounds: int
    technical: TechnicalCounters
    committed_events: list[CommittedEvent]
    initial_context: JsonValue
    actor_context_before: JsonValue
    narration_context: JsonValue | None = None
    trace: list[JsonValue] | None = None
    latency_ms: float
    world_id: str


class ErrorResponse(BaseModel):
    detail: str = Field(description="Причина ошибки.")


class HistoryItem(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    created_at: datetime = Field(description="Время записи в UTC.")
    model_id: str | None
    request: ForwardRequest
    response: ForwardResponse | ErrorResponse | None
    status_code: int
    response_time_ms: float


class ResponseTimeStats(BaseModel):
    mean: float
    p50: float
    p95: float
    p99: float


class StatsResponse(BaseModel):
    total_requests: int
    successful_requests: int
    failed_requests: int
    by_status: dict[int, int]
    response_time_ms: ResponseTimeStats | None


class HistoryDeleted(BaseModel):
    deleted: int


class TokenRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    username: str = Field(min_length=1, max_length=128)
    password: str = Field(min_length=1, max_length=256)


class TokenResponse(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in: int