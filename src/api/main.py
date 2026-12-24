"""FastAPI-приложение: публичный API поверх src.runner и src.engine.store."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from .schemas import (
    ForwardRequest,
    ForwardResponse,
    HealthResponse,
    ModelInfo,
    ServiceInfo,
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
    get_config,
    get_world_definition,
    list_world_definitions,
    llm_loaded,
    model_info,
    reset_world,
    run_forward,
    world_state,
)

SERVICE_VERSION = os.getenv("SERVICE_VERSION", "0.1.0")
SERVICE_NAME = "LLM Game Master API"

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Проверяем секреты при старте контейнера/процесса,
    # но не при импорте (иначе упадёт docker build smoke-тест).
    validate_auth_config()
    yield

app = FastAPI(
    title=SERVICE_NAME,
    version=SERVICE_VERSION,
    description=(
        "Интерактивная текстовая игра с LLM-мастером. Мир хранится в SQLite "
        "(src/engine/store.py), начальное состояние создаётся из YAML в worlds/. "
        "Основной сценарий — POST /forward."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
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
            "GET  /models — сведения о базовой модели и LoRA-адаптере",
            "GET  /docs — Swagger UI",
        ],
        models=[model_info(cfg)],
        endpoints=[
            "/health", "/info", "/auth/token", "/models",
            "/worlds", "/worlds/{world_id}", "/worlds/{world_id}/reset",
            "/forward", "/docs", "/openapi.json",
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
    responses={401: {"description": "Неверные учётные данные"}},
)
def login(req: TokenRequest) -> TokenResponse:
    if not authenticate_user(req.username, req.password):
        raise HTTPException(
            status_code=401,
            detail="Invalid username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return TokenResponse(
        access_token=create_access_token(req.username),
        expires_in=JWT_EXPIRE_MINUTES * 60,
    )


@app.get("/worlds", response_model=list[WorldDefinition], tags=["worlds"])
def worlds() -> list[WorldDefinition]:
    return list_world_definitions()


# {world_id:path} нужен, чтобы id вида "story_teller/inspect_warehouse_wall"
# (пак + кейс из scenarios.yaml) матчились роутером.
@app.get("/worlds/{world_id:path}", response_model=WorldState, tags=["worlds"])
def world(world_id: str) -> WorldState:
    try:
        return world_state(world_id)
    except KeyError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@app.post(
    "/worlds/{world_id:path}/reset",
    response_model=WorldState,
    tags=["worlds"],
    summary="Пересоздать SQLite-мир из YAML (удаляет все события)",
    responses={401: {"description": "Требуется действительный JWT"}},
)
def world_reset(
    world_id: str,
    _user: str = Depends(get_current_user),
) -> WorldState:
    try:
        get_world_definition(world_id)
        reset_world(world_id)
        return world_state(world_id)
    except KeyError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@app.post(
    "/forward",
    response_model=ForwardResponse,
    tags=["game"],
    summary="Один ход LLM-мастера",
    responses={
        400: {"description": "Некорректный запрос (неизвестная сцена/актёр и т.п.)"},
        404: {"description": "Неизвестный world_id"},
        503: {"description": "Inference disabled"},
        422: {"description": "Ошибка валидации тела запроса"},
    },
)
def forward(req: ForwardRequest) -> ForwardResponse:
    if os.getenv("ENABLE_INFERENCE", "1") == "0":
        raise HTTPException(
            status_code=503,
            detail="Inference disabled. Start the API with compose.gpu.yaml.",
        )
    try:
        return run_forward(req)
    except KeyError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error