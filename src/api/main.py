"""Игровые партии и совместимость с первым API"""

from __future__ import annotations

import asyncio
import os
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from multiprocessing import set_start_method
from typing import Any

from fastapi import Depends, FastAPI, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy.exc import SQLAlchemyError

from src.config import ROOT, load_config
from src.engine_v2.storage.run_file import RunFile
from src.harness.parsers import parse_lfm3, parse_qwen
from src.harness.server import ModelServer

from .db.session import DbSession, HistorySession, create_history_engine
from .exceptions import ApiError, InferenceDisabled, Unauthorized
from .schemas import (
    ErrorResponse,
    ForwardRequest,
    ForwardResponse,
    HealthResponse,
    HistoryDeleted,
    HistoryItem,
    ModelInfo,
    ServiceInfo,
    StatsResponse,
    TokenRequest,
    TokenResponse,
    WorldDefinition,
    WorldState,
)
from .security import (
    JWT_EXPIRE_MINUTES,
    authenticate_user,
    bootstrap_admin,
    create_access_token,
    get_admin,
)
from .service import (
    clear_history,
    list_world_definitions,
    prediction_history,
    prediction_stats,
    record_prediction,
    run_forward,
    world_state,
)
from .sessions import router as games_router

GPU_ENABLED = os.getenv("ENABLE_INFERENCE", "0") == "1" and os.getenv("MOCK_LLM") != "1"
if GPU_ENABLED:
    from src.harness.vllm_model import VLLMModel

SERVICE_VERSION = os.getenv("SERVICE_VERSION", "0.1.0")
SERVICE_NAME = "LLM Game Master API"

JWT_REQUIRED = {
    "model": ErrorResponse,
    "description": "Требуется действительный JWT.",
    "headers": {
        "WWW-Authenticate": {"schema": {"type": "string"}, "example": "Bearer"},
    },
}
WORLD_NOT_FOUND = {
    "model": ErrorResponse,
    "description": "Мир или сценарий не найден.",
}


def harness_settings() -> dict[str, Any]:
    return load_config(ROOT / os.getenv("HARNESS_CONFIG", "configs/harness.yaml"))


def create_model_server(cfg: dict[str, Any]) -> ModelServer | None:
    if not GPU_ENABLED:
        return None
    set_start_method("spawn", force=True)
    name = cfg["model"]
    parser = {"qwen": parse_qwen, "lfm3": parse_lfm3}[name]
    model = VLLMModel(cfg["models"][name], **cfg["engine"])
    return ModelServer(model, parser)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    engine = create_history_engine()
    state = app.state
    state.history_engine = engine
    state.games = {}
    state.model_server = None
    try:
        bootstrap_admin(engine)
        cfg = harness_settings()
        state.harness_config = cfg
        source = RunFile.model_validate_json((ROOT / cfg["world"]).read_bytes())
        source.initial.get_actor(cfg["actor_id"])
        state.start_run = RunFile(initial=source.initial, trace=())
        server = create_model_server(cfg)
        if server is not None:
            server.start()
            state.model_server = server
        yield
    finally:
        try:
            tasks = [
                game.task for game in state.games.values() if game.task is not None
            ]
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            if state.model_server is not None:
                await asyncio.to_thread(state.model_server.stop)
        finally:
            engine.dispose()


app = FastAPI(
    title=SERVICE_NAME,
    version=SERVICE_VERSION,
    description=(
        "Интерактивная текстовая игра с LLM-мастером. "
        "Партии через /sessions. Вход по JWT через /auth/token."
    ),
    lifespan=lifespan,
    responses={
        500: {
            "description": "Внутренняя ошибка сервиса.",
            "content": {
                "text/plain": {
                    "schema": {"type": "string"},
                    "example": "Internal Server Error",
                },
            },
        },
    },
)

app.include_router(
    games_router, responses={401: JWT_REQUIRED, 404: {"model": ErrorResponse}}
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(ApiError)
async def handle_api_error(_request: Request, error: ApiError) -> JSONResponse:
    return JSONResponse(
        status_code=error.status_code,
        content=ErrorResponse(detail=str(error)).model_dump(),
        headers=error.headers,
    )


@app.exception_handler(SQLAlchemyError)
async def database_error(_request: Request, _error: SQLAlchemyError) -> JSONResponse:
    return JSONResponse(status_code=503, content={"detail": "База данных недоступна"})


@app.get("/health", response_model=HealthResponse, tags=["system"])
def health() -> HealthResponse:
    server = getattr(app.state, "model_server", None)
    return HealthResponse(
        status="ok",
        llm_loaded=bool(server is not None and server.ready),
        worlds_available=len(list_world_definitions()),
    )


@app.get("/info", response_model=ServiceInfo, tags=["system"])
def info() -> ServiceInfo:
    return ServiceInfo(
        service=SERVICE_NAME,
        version=SERVICE_VERSION,
        description="Игровые партии через /sessions. История модели доступна в trace.",
        capabilities=[
            "GET и POST /sessions — список и создание партий",
            "POST /sessions/{game_id}/turns — начало хода",
            "GET /sessions/{game_id}/trace — шаги модели и результаты движка",
            "POST /auth/token — выдача JWT по логину и паролю",
            "GET  /worlds — список определений миров (setting + scenarios)",
            "GET  /worlds/{world_id} — состояние мира (сущности, события, версия)",
            "POST /worlds/{world_id}/reset — сброс мира (администратор)",
            "POST /forward — совместимость с первым движком",
            "GET  /stats — статистика вызовов /forward",
            "GET  /history — история первого API (администратор)",
            "DELETE /history — очистка истории первого API (администратор)",
            "GET  /models — модель для игровых партий",
            "GET  /docs — Swagger UI",
        ],
        models=models(),
        endpoints=[
            "/sessions",
            "/sessions/{game_id}",
            "/sessions/{game_id}/turns",
            "/sessions/{game_id}/trace",
            "/health",
            "/info",
            "/auth/token",
            "/models",
            "/worlds",
            "/worlds/{world_id}",
            "/worlds/{world_id}/reset",
            "/forward",
            "/stats",
            "/history",
            "/docs",
            "/openapi.json",
        ],
    )


@app.get("/models", response_model=list[ModelInfo], tags=["system"])
def models() -> list[ModelInfo]:
    cfg = getattr(app.state, "harness_config", None) or harness_settings()
    name = cfg["model"]
    return [
        ModelInfo(
            name=name,
            base_model=cfg["models"][name],
            max_model_len=cfg["engine"]["max_model_len"],
            tools_in_system=True,
        )
    ]


@app.post(
    "/auth/token",
    response_model=TokenResponse,
    tags=["auth"],
    summary="Получить JWT по логину и паролю",
    responses={401: {**JWT_REQUIRED, "description": "Неверное имя или пароль."}},
)
def login(req: TokenRequest, db: HistorySession) -> TokenResponse:
    if not authenticate_user(db, req.username, req.password):
        raise Unauthorized("Invalid username or password")
    return TokenResponse(
        access_token=create_access_token(req.username),
        expires_in=JWT_EXPIRE_MINUTES * 60,
    )


@app.get("/worlds", response_model=list[WorldDefinition], tags=["worlds"])
def worlds() -> list[WorldDefinition]:
    return list_world_definitions()


# Идентификатор сценария может содержать косую черту.
@app.get(
    "/worlds/{world_id:path}",
    response_model=WorldState,
    tags=["worlds"],
    responses={404: WORLD_NOT_FOUND},
)
def world(world_id: str, db: DbSession) -> WorldState:
    return world_state(world_id, db)


@app.post(
    "/worlds/{world_id:path}/reset",
    response_model=WorldState,
    tags=["worlds"],
    summary="Пересоздать SQLite-мир из YAML (удаляет все события)",
    responses={401: JWT_REQUIRED, 404: WORLD_NOT_FOUND},
)
def world_reset(
    world_id: str,
    db: DbSession,
    _user: str = Depends(get_admin),
) -> WorldState:
    return world_state(world_id, db, reset=True)


@app.post(
    "/forward",
    response_model=ForwardResponse,
    tags=["game"],
    summary="Один ход LLM-мастера",
    responses={
        400: {
            "model": ErrorResponse,
            "description": "Сцена или персонаж не подходят для этого хода.",
        },
        404: WORLD_NOT_FOUND,
        503: {"model": ErrorResponse, "description": "Генерация отключена."},
    },
)
def forward(
    req: ForwardRequest, db: DbSession, history_db: HistorySession, request: Request
) -> ForwardResponse:
    started = time.perf_counter()
    status_code = 500
    response: ForwardResponse | ErrorResponse | None = None
    try:
        if request.app.state.model_server is not None:
            raise InferenceDisabled("Use /sessions for the active model.")
        if os.getenv("ENABLE_INFERENCE", "0") != "1":
            raise InferenceDisabled()
        response = run_forward(req, db)
        status_code = 200
        return response
    except ApiError as error:
        status_code = error.status_code
        response = ErrorResponse(detail=str(error))
        raise
    finally:
        elapsed_ms = (time.perf_counter() - started) * 1000
        record_prediction(history_db, req, response, status_code, elapsed_ms)


@app.get(
    "/stats",
    response_model=StatsResponse,
    tags=["history"],
    summary="Получить статистику вызовов /forward",
    description=(
        "Учитываются все запросы, прошедшие валидацию, включая ответы с ошибками. "
        "Время обработки измеряется в миллисекундах до записи в историю. "
        "Если история пуста, поле response_time_ms равно null."
    ),
)
def stats(db: HistorySession) -> StatsResponse:
    return prediction_stats(db)


@app.get(
    "/history",
    response_model=list[HistoryItem],
    tags=["history"],
    summary="Получить историю запросов к модели, начиная с последних",
    responses={401: JWT_REQUIRED},
)
def get_history(
    db: HistorySession,
    _user: str = Depends(get_admin),
    world_id: str | None = Query(default=None, min_length=1, max_length=128),
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> list[HistoryItem]:
    return prediction_history(db, world_id, limit, offset)


@app.delete(
    "/history",
    response_model=HistoryDeleted,
    tags=["history"],
    summary="Очистить историю запросов и статистику для всех миров",
    description="Состояние игровых миров и их журналы событий сохраняются.",
    responses={401: JWT_REQUIRED},
)
def delete_history(
    db: HistorySession, _user: str = Depends(get_admin)
) -> HistoryDeleted:
    return clear_history(db)
