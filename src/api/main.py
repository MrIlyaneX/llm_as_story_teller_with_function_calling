"""FastAPI-приложение: публичный API поверх src.runner и src.engine.store."""

from __future__ import annotations

import os
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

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
    create_access_token,
    get_current_user,
    validate_auth_config,
)
from .service import (
    clear_history,
    get_config,
    list_world_definitions,
    llm_loaded,
    model_info,
    prediction_history,
    prediction_stats,
    record_prediction,
    run_forward,
    world_state,
)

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


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    # При сборке образа Docker модуль импортируется без секретов.
    # Поэтому проверяем их наличие при запуске приложения.
    validate_auth_config()
    engine = create_history_engine()
    app.state.history_engine = engine
    try:
        yield
    finally:
        engine.dispose()


app = FastAPI(
    title=SERVICE_NAME,
    version=SERVICE_VERSION,
    description=(
        "Интерактивная текстовая игра с LLM-мастером. Мир хранится в SQLite "
        "(src/engine/store.py), начальное состояние создаётся из YAML в worlds/. "
        "Основной сценарий — POST /forward."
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


@app.get("/health", response_model=HealthResponse, tags=["system"])
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        llm_loaded=llm_loaded(),
        worlds_available=len(list_world_definitions()),
    )


@app.get("/info", response_model=ServiceInfo, tags=["system"])
def info() -> ServiceInfo:
    cfg = get_config()
    return ServiceInfo(
        service=SERVICE_NAME,
        version=SERVICE_VERSION,
        description=(
            "Interactive text RPG with an LLM game master. Мастер читает и "
            "пишет память мира через function calling (read_world / record_event) "
            "и возвращает нарратив для игрока."
        ),
        capabilities=[
            "POST /auth/token — выдача JWT по логину и паролю",
            "GET  /worlds — список определений миров (setting + scenarios)",
            "GET  /worlds/{world_id} — состояние мира (сущности, события, версия)",
            "POST /worlds/{world_id}/reset — пересоздать мир из YAML (требует JWT)",
            "POST /forward — один ход мастера",
            "GET  /stats — статистика вызовов /forward",
            "GET  /history — история запросов и ответов (требуется JWT)",
            "DELETE /history — очистка истории запросов (требуется JWT)",
            "GET  /models — сведения о базовой модели и LoRA-адаптере",
            "GET  /docs — Swagger UI",
        ],
        models=[model_info(cfg)],
        endpoints=[
            "/health", "/info", "/auth/token", "/models",
            "/worlds", "/worlds/{world_id}", "/worlds/{world_id}/reset",
            "/forward", "/stats", "/history", "/docs", "/openapi.json",
        ],
    )


@app.get("/models", response_model=list[ModelInfo], tags=["system"])
def models() -> list[ModelInfo]:
    return [model_info(get_config())]


@app.post(
    "/auth/token",
    response_model=TokenResponse,
    tags=["auth"],
    summary="Получить JWT по логину и паролю",
    responses={401: {**JWT_REQUIRED, "description": "Неверное имя или пароль."}},
)
def login(req: TokenRequest) -> TokenResponse:
    if not authenticate_user(req.username, req.password):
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
    _user: str = Depends(get_current_user),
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
    req: ForwardRequest, db: DbSession, history_db: HistorySession
) -> ForwardResponse:
    started = time.perf_counter()
    status_code = 500
    response: ForwardResponse | ErrorResponse | None = None
    try:
        if os.getenv("ENABLE_INFERENCE", "1") == "0":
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
    _user: str = Depends(get_current_user),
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
    db: HistorySession, _user: str = Depends(get_current_user)
) -> HistoryDeleted:
    return clear_history(db)
