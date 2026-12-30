"""Партии одного API-процесса и сохранение завершенных ходов"""

import asyncio
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Any, Self
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import Engine, select, update
from sqlalchemy.orm import Session

from src.engine_v2.storage.run_file import RunFile
from src.harness.harness import Harness
from src.harness.tool_executor import Step

from .db.models import SavedGame
from .db.session import HistorySession
from .exceptions import InferenceDisabled
from .security import get_current_user

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/sessions", tags=["sessions"])
Owner = Annotated[str, Depends(get_current_user)]


class NewGame(BaseModel):
    model_config = ConfigDict(extra="forbid")
    world: str | None = None


class Message(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    message: str = Field(min_length=1, max_length=4000)


class GameInfo(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    world: str
    created_at: datetime


class GameListItem(GameInfo):
    first_message: str | None


class TurnInfo(BaseModel):
    id: str
    message: str
    stop: str = "running"
    report: str = Field("", description="Финальный текст модели для игрового чата")

    @classmethod
    def from_saved(cls, turn: dict[str, Any]) -> Self:
        # В старых партиях report содержал сводку движка
        text = ""
        if turn["stop"] == "text" and turn["steps"]:
            text = turn["steps"][-1]["reply"]["text"]
        return cls.model_validate({**turn, "report": text})


class TurnTrace(TurnInfo):
    steps: list[Step] = Field(default_factory=list)


class GameView(GameInfo):
    actor_id: int
    run: RunFile
    turns: list[TurnInfo]
    pending: TurnInfo | None
    error: str | None
    inference_enabled: bool


@dataclass
class Party:
    """Сохраненное состояние и не более одного хода в работе"""

    saved: SavedGame
    harness: Harness | None = None
    task: asyncio.Task[None] | None = None
    pending: TurnTrace | None = None
    error: str | None = None


def _load(engine: Engine, game_id: str, owner: str) -> SavedGame:
    with Session(engine) as db:
        saved = db.scalar(
            select(SavedGame).where(SavedGame.id == game_id, SavedGame.owner == owner)
        )
        if saved is None:
            raise HTTPException(404, "Партия не найдена")
        return saved


async def owned_game(request: Request, game_id: str, owner: Owner) -> Party:
    state = request.app.state
    games: dict[str, Party] = state.games
    if game_id not in games:
        saved = await asyncio.to_thread(_load, state.history_engine, game_id, owner)
        games.setdefault(game_id, Party(saved))
    game = games[game_id]
    if game.saved.owner != owner:
        raise HTTPException(404, "Партия не найдена")
    if game.error:
        # После обрыва связи во время commit сверяемся с БД до следующего хода
        saved = await asyncio.to_thread(_load, state.history_engine, game_id, owner)
        if game.error:
            game.saved = saved
    return game


OwnedGame = Annotated[Party, Depends(owned_game)]


@router.get("")
def list_games(db: HistorySession, owner: Owner) -> list[GameListItem]:
    rows = db.execute(
        select(
            SavedGame.id,
            SavedGame.world,
            SavedGame.created_at,
            SavedGame.turns[0]["message"].as_string().label("first_message"),
        )
        .where(SavedGame.owner == owner)
        .order_by(SavedGame.created_at.desc(), SavedGame.id)
    )
    return [GameListItem.model_validate(row) for row in rows]


@router.post("", status_code=201)
def create_game(
    request: Request, db: HistorySession, owner: Owner, body: NewGame = NewGame()
) -> GameInfo:
    state = request.app.state
    world = Path(state.harness_config["world"]).stem
    if body.world is not None and body.world != world:
        raise HTTPException(404, "Стартовый мир не найден")
    game = SavedGame(
        id=uuid4().hex,
        created_at=datetime.now(timezone.utc),
        owner=owner,
        world=world,
        actor_id=state.harness_config["actor_id"],
        run=state.start_run.model_dump(mode="json"),
        turns=[],
    )
    with db.begin():
        db.add(game)
        db.flush()
        info = GameInfo.model_validate(game)
    return info


@router.get("/{game_id}")
async def view_game(request: Request, game: OwnedGame) -> GameView:
    saved = game.saved
    return GameView(
        id=saved.id,
        world=saved.world,
        created_at=saved.created_at,
        actor_id=saved.actor_id,
        run=RunFile.model_validate(saved.run),
        turns=[TurnInfo.from_saved(turn) for turn in saved.turns],
        pending=game.pending,
        error=game.error,
        inference_enabled=request.app.state.model_server is not None,
    )


@router.get("/{game_id}/trace")
async def trace(game: OwnedGame, turn_id: str | None = None) -> list[TurnTrace]:
    turns = [
        TurnTrace.from_saved(turn)
        for turn in game.saved.turns
        if turn_id is None or turn["id"] == turn_id
    ]
    if game.pending is not None and (turn_id is None or game.pending.id == turn_id):
        turns.append(game.pending)
    return turns


def _save(
    engine: Engine, saved: SavedGame, run: dict[str, Any], turns: list[dict[str, Any]]
) -> None:
    with engine.begin() as conn:
        result = conn.execute(
            update(SavedGame)
            .where(SavedGame.id == saved.id, SavedGame.owner == saved.owner)
            .values(run=run, turns=turns)
        )
        if result.rowcount != 1:
            raise RuntimeError("Партия не найдена при сохранении")


async def _play(engine: Engine, game: Party, turn: TurnTrace) -> None:
    harness = game.harness
    assert harness is not None
    saved = game.saved
    try:
        try:
            result = await harness.handle(
                turn.message, actor_id=saved.actor_id, on_step=turn.steps.append
            )
            turn.steps = result.steps
            stop = result.stop
        except asyncio.CancelledError:
            stop = "cancelled"
        except Exception:
            logger.exception("Ошибка хода %s", turn.id)
            stop = "error"

        # До завершения транзакции клиент видит ход только как незавершенный
        finished = turn.model_copy(update={"stop": stop})
        run = RunFile.from_session(harness.session).model_dump(mode="json")
        turns = [*saved.turns, finished.model_dump(mode="json", exclude={"report"})]
        await asyncio.to_thread(_save, engine, saved, run, turns)
        saved.run, saved.turns = run, turns
    except Exception:
        logger.error("Не удалось подтвердить запись хода %s", turn.id)
        game.harness = None
        game.error = "Сохранение хода не подтверждено. Проверьте состояние партии."
    finally:
        game.pending = None
        game.task = None


@router.post(
    "/{game_id}/turns",
    status_code=202,
    responses={
        409: {"description": "Ход уже выполняется"},
        503: {"description": "Генерация отключена"},
    },
)
async def start_turn(request: Request, game: OwnedGame, body: Message) -> TurnInfo:
    state = request.app.state
    if state.model_server is None:
        raise InferenceDisabled()
    if game.task is not None:
        raise HTTPException(409, "Предыдущий ход еще выполняется")
    if game.harness is None:
        session = RunFile.model_validate(game.saved.run).restore()
        game.harness = Harness(
            session, state.model_server, **state.harness_config["turn"]
        )

    turn = TurnTrace(id=uuid4().hex, message=body.message)
    game.error = None
    game.pending = turn
    game.task = asyncio.create_task(_play(state.history_engine, game, turn))
    return turn
